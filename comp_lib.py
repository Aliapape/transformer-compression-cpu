"""Post-training weight compression of transformer models: quantization, pruning, low-rank factorization.

All methods act on the weight matrices of the linear layers inside the transformer blocks; embeddings,
layer norms, the classification head and the language-model head are left in full precision, as is usual.
No method retrains the model."""
import os, io, json, time, copy, math, urllib.request
import numpy as np, pandas as pd, torch, torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data"); os.makedirs(DATA, exist_ok=True)
torch.set_num_threads(os.cpu_count() or 2)

MODELS = {
    "BERT-base":  {"repo": "textattack/bert-base-uncased-SST-2", "task": "sst2"},
    "DistilBERT": {"repo": "distilbert/distilbert-base-uncased-finetuned-sst-2-english", "task": "sst2"},
    "GPT-2":      {"repo": "openai-community/gpt2", "task": "lm"},
    "Qwen2.5-0.5B": {"repo": "Qwen/Qwen2.5-0.5B", "task": "lm", "calib": 32},
}
LM_WINDOWS, LM_LEN, CALIB_N = 128, 512, 64

# ------------------------------------------------------------------ data
def _parquet(url):
    p = os.path.join(DATA, url.split("/datasets/")[1].replace("/", "_"))
    if not os.path.exists(p): urllib.request.urlretrieve(url, p)
    return pd.read_parquet(p)

def sst2(split):
    return _parquet(f"https://huggingface.co/api/datasets/nyu-mll/glue/parquet/sst2/{split}/0.parquet")

def wikitext(split):
    return "\n\n".join(_parquet(f"https://huggingface.co/api/datasets/Salesforce/wikitext/parquet/wikitext-2-raw-v1/{split}/0.parquet").text)

# ------------------------------------------------------------------ models
def load(name):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
    m = MODELS[name]; tok = AutoTokenizer.from_pretrained(m["repo"])
    cls = AutoModelForSequenceClassification if m["task"] == "sst2" else AutoModelForCausalLM
    model = cls.from_pretrained(m["repo"], dtype=torch.float32).eval()
    return tok, model

def target_layers(model):
    """(name, module, weight-view getter) for the linear layers inside transformer blocks."""
    from transformers.pytorch_utils import Conv1D
    out = []
    for n, mod in model.named_modules():
        if any(k in n for k in ("classifier", "pre_classifier", "lm_head", "pooler", "score")): continue
        if isinstance(mod, nn.Linear) or isinstance(mod, Conv1D):
            if not any(k in n for k in (".layer.", ".h.", ".layers.", "transformer.layer")): continue
            out.append((n, mod))
    return out

def to_linear(model):
    """Replace GPT-2 Conv1D modules (y = xW + b, W stored (in, out)) by equivalent nn.Linear modules."""
    for n, mod in list(model.named_modules()):
        if mod.__class__.__name__ == "Conv1D":
            lin = nn.Linear(mod.weight.shape[0], mod.weight.shape[1])
            lin.weight.data = mod.weight.data.t().contiguous(); lin.bias.data = mod.bias.data.clone()
            parent = model.get_submodule(n.rsplit(".", 1)[0]) if "." in n else model
            setattr(parent, n.rsplit(".", 1)[-1], lin)
    return model

def W_of(mod):
    """Weight as (out_features, in_features) tensor view; GPT-2 Conv1D stores (in, out)."""
    return mod.weight.data.t() if mod.__class__.__name__ == "Conv1D" else mod.weight.data

def set_W(mod, W):
    if mod.__class__.__name__ == "Conv1D": mod.weight.data.copy_(W.t())
    else: mod.weight.data.copy_(W)

# ------------------------------------------------------------------ compression operators (on (out, in) matrices)
def rtn(W, bits, group=None):
    """Symmetric round-to-nearest quantization, per output channel or per group of `group` inputs."""
    o, i = W.shape; q = 2 ** (bits - 1) - 1
    Wg = W.reshape(o, i // group, group) if group else W.reshape(o, 1, i)
    s = Wg.abs().amax(-1, keepdim=True).clamp(min=1e-8) / q
    return (torch.round(Wg / s).clamp(-q - 1, q) * s).reshape(o, i)

def magnitude(W, sparsity, score=None):
    """Unstructured pruning within each layer: zero the `sparsity` share of weights with the smallest score."""
    S = W.abs() if score is None else score
    k = int(W.numel() * sparsity)
    if k == 0: return W
    thr = S.flatten().kthvalue(k).values
    return W * (S > thr)

def wanda(W, xnorm, sparsity):
    """Wanda (Sun et al., 2024): score |W_ij| * ||X_j||_2, prune the lowest `sparsity` share in each output row."""
    S = W.abs() * xnorm[None, :]
    k = int(W.shape[1] * sparsity)
    idx = torch.topk(S, k, dim=1, largest=False).indices
    M = torch.ones_like(W, dtype=torch.bool); M.scatter_(1, idx, False)
    return W * M

def nm(W, n=2, m=4, score=None):
    """N:M semi-structured sparsity: in every block of m consecutive inputs keep the n largest scores."""
    o, i = W.shape; S = (W.abs() if score is None else score).reshape(o, i // m, m)
    idx = torch.topk(S, m - n, dim=-1, largest=False).indices
    M = torch.ones_like(S, dtype=torch.bool); M.scatter_(-1, idx, False)
    return W * M.reshape(o, i)

def lowrank(W, keep):
    """Truncated SVD keeping the rank that leaves `keep` of the layer's parameters: r(m+n) = keep*m*n."""
    o, i = W.shape; r = max(1, int(keep * o * i / (o + i)))
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    return (U[:, :r] * S[:r]) @ Vh[:r], r

# bits per original weight under idealized storage, for the compressed linear layers
def storage_bits(cfg):
    kind = cfg["kind"]
    if kind == "fp32": return 32.0
    if kind == "rtn": return cfg["bits"] + (16 / cfg["group"] if cfg.get("group") else 0.0)
    if kind in ("mag", "wanda"): return (1 - cfg["s"]) * 32 + 1          # values + 1-bit mask
    if kind == "nm": return 0.5 * (32 + 2)                                 # 2:4: half the values + 2-bit index each
    if kind == "svd": return 32 * cfg["keep"]
    if kind == "wanda+rtn": return 0.5 * (cfg["bits"] + 16 / cfg["group"]) + 1
    if kind == "dyn8": return 8.0
    raise ValueError(kind)

CONFIGS = [
    {"id": "FP32",          "kind": "fp32"},
    {"id": "RTN-8",         "kind": "rtn", "bits": 8},
    {"id": "RTN-4",         "kind": "rtn", "bits": 4},
    {"id": "RTN-4 g128",    "kind": "rtn", "bits": 4, "group": 128},
    {"id": "RTN-3 g128",    "kind": "rtn", "bits": 3, "group": 128},
    {"id": "Mag-30%",       "kind": "mag", "s": 0.3},
    {"id": "Mag-50%",       "kind": "mag", "s": 0.5},
    {"id": "Mag-70%",       "kind": "mag", "s": 0.7},
    {"id": "Wanda-50%",     "kind": "wanda", "s": 0.5},
    {"id": "Wanda-70%",     "kind": "wanda", "s": 0.7},
    {"id": "2:4 Mag",       "kind": "nm", "score": "mag"},
    {"id": "2:4 Wanda",     "kind": "nm", "score": "wanda"},
    {"id": "SVD-75%",       "kind": "svd", "keep": 0.75},
    {"id": "SVD-50%",       "kind": "svd", "keep": 0.5},
    {"id": "Wanda-50%+RTN-4 g128", "kind": "wanda+rtn", "s": 0.5, "bits": 4, "group": 128},
    {"id": "INT8 dynamic",  "kind": "dyn8"},
]

# ------------------------------------------------------------------ calibration (input-activation norms per layer)
@torch.no_grad()
def act_norms(model, layers, batches):
    sq = {n: None for n, _ in layers}; hooks = []
    for n, mod in layers:
        def h(m, inp, out, n=n):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            v = (x ** 2).sum(0); sq[n] = v if sq[n] is None else sq[n] + v
        hooks.append(mod.register_forward_hook(h))
    for b in batches: model(**b)
    for hk in hooks: hk.remove()
    return {n: v.sqrt() for n, v in sq.items()}

def calib_batches(name, tok):
    if MODELS[name]["task"] == "sst2":
        s = sst2("train").sentence.iloc[:CALIB_N * 2].tolist()
        return [tok(s[i:i + 16], return_tensors="pt", padding=True, truncation=True, max_length=128) for i in range(0, len(s), 16)]
    ids = tok(wikitext("train")[:2_000_000], return_tensors="pt").input_ids[0]
    rng = np.random.default_rng(0); st = rng.integers(0, len(ids) - LM_LEN, MODELS[name].get("calib", CALIB_N))
    return [{"input_ids": ids[s:s + LM_LEN][None]} for s in st]

def compress(model, cfg, xnorms=None):
    """Return a compressed deep copy of `model` and the measured share of nonzero weights in target layers."""
    if cfg["kind"] == "fp32": return model, 1.0
    if cfg["kind"] == "dyn8":
        m = to_linear(copy.deepcopy(model))
        names = {n for n, _ in target_layers(m)}            # same layers as every other method
        spec = {n: torch.ao.quantization.default_dynamic_qconfig for n in names}
        return torch.ao.quantization.quantize_dynamic(m, spec, dtype=torch.qint8), 1.0
    m = copy.deepcopy(model); nz, tot = 0, 0
    for n, mod in target_layers(m):
        W = W_of(mod).clone().float(); k = cfg["kind"]
        if k == "rtn": W2 = rtn(W, cfg["bits"], cfg.get("group"))
        elif k == "mag": W2 = magnitude(W, cfg["s"])
        elif k == "wanda": W2 = wanda(W, xnorms[n], cfg["s"])
        elif k == "nm": W2 = nm(W, score=None if cfg["score"] == "mag" else W.abs() * xnorms[n][None, :])
        elif k == "svd": W2, _ = lowrank(W, cfg["keep"])
        elif k == "wanda+rtn":
            W2 = wanda(W, xnorms[n], cfg["s"]); mask = W2 != 0
            W2 = rtn(W2, cfg["bits"], cfg["group"]) * mask
        set_W(mod, W2); nz += int((W2 != 0).sum()); tot += W2.numel()
    return m, nz / tot

# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def eval_sst2(model, tok):
    d = sst2("validation"); preds = []
    for i in range(0, len(d), 32):
        b = tok(d.sentence.iloc[i:i + 32].tolist(), return_tensors="pt", padding=True, truncation=True, max_length=128)
        preds += model(**b).logits.argmax(-1).tolist()
    pr = np.array(preds); y = d.label.values
    if getattr(model.config, "id2label", None) and str(model.config.id2label.get(1, "")).upper().startswith("NEG"): pr = 1 - pr
    return {"acc": float((pr == y).mean()), "correct": (pr == y).astype(int).tolist()}

@torch.no_grad()
def eval_lm(model, tok, windows=None):
    ids = tok(wikitext("test"), return_tensors="pt").input_ids[0]
    nll = []
    for w in range(windows or LM_WINDOWS):
        x = ids[w * LM_LEN:(w + 1) * LM_LEN][None]
        out = model(input_ids=x, labels=x); nll.append(float(out.loss))
    return {"ppl": float(np.exp(np.mean(nll))), "nll": nll}

@torch.no_grad()
def latency(model, tok, task, n=30):
    if task == "sst2":
        x = tok(["this film is a quietly moving portrait of loss and resilience that never tips into sentimentality"] * 1, return_tensors="pt")
    else:
        x = {"input_ids": tok(wikitext("test"), return_tensors="pt").input_ids[:, :LM_LEN // 4]}
    for _ in range(5): model(**x)
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); model(**x); t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))

def disk_mb(model):
    buf = io.BytesIO(); torch.save(model.state_dict(), buf); return buf.tell() / 1e6

class LowRankLinear(nn.Module):
    """y = (x V^T) U^T + b, the factorized form used to time SVD compression."""
    def __init__(self, lin, keep):
        super().__init__()
        W = W_of(lin).float(); o, i = W.shape; r = max(1, int(keep * o * i / (o + i)))
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        self.A = nn.Linear(i, r, bias=False); self.B = nn.Linear(r, o, bias=lin.bias is not None)
        self.A.weight.data = Vh[:r].clone(); self.B.weight.data = (U[:, :r] * S[:r]).clone()
        if lin.bias is not None: self.B.bias.data = lin.bias.data.clone()
    def forward(self, x): return self.B(self.A(x))

def factorize(model, keep):
    m = copy.deepcopy(model)
    for n, mod in target_layers(m):
        parent = m.get_submodule(n.rsplit(".", 1)[0]); setattr(parent, n.rsplit(".", 1)[1], LowRankLinear(mod, keep))
    return m
