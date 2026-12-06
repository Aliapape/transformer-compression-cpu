"""Resumable runner: 4 models x 16 compression configurations. One JSON per (model, configuration)."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import comp_lib as C

OUT = os.path.join(C.HERE, "runs"); os.makedirs(OUT, exist_ok=True)

def main(models):
    for name in models:
        todo = [c for c in C.CONFIGS if not os.path.exists(os.path.join(OUT, f"{name}__{c['id'].replace(' ', '_').replace(':', '-').replace('%', 'pct').replace('+', '_')}.json"))]
        if not todo: continue
        tok, base = C.load(name); task = C.MODELS[name]["task"]
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        layers = C.target_layers(base)
        xn = None
        if any(c["kind"] in ("wanda", "nm", "wanda+rtn") for c in todo):
            cp = os.path.join(C.HERE, f"calib_{name}.pt")
            if os.path.exists(cp): xn = torch.load(cp)
            else:
                xn = C.act_norms(base, layers, C.calib_batches(name, tok)); torch.save(xn, cp)
        n_params = sum(C.W_of(m).numel() for _, m in layers)
        print(f"{name}: {len(layers)} target layers, {n_params/1e6:.1f}M weights", flush=True)
        for cfg in todo:
            t0 = time.time()
            m, nz = C.compress(base, cfg, xn)
            res = C.eval_sst2(m, tok) if task == "sst2" else C.eval_lm(m, tok, C.MODELS[name].get("windows"))
            r = {"model": name, "config": cfg["id"], **{k: v for k, v in cfg.items() if k != "id"}, "nonzero": nz,
                 "storage_bits": C.storage_bits(cfg), "target_weights_M": n_params / 1e6, **res}
            if cfg["kind"] in ("fp32", "dyn8"): r["disk_MB"] = C.disk_mb(m)
            if cfg["kind"] == "svd":
                del m; import gc; gc.collect(); m = None
                f = C.factorize(base, cfg["keep"]); r["disk_MB"] = C.disk_mb(f); del f; gc.collect()
            r["secs"] = time.time() - t0
            p = os.path.join(OUT, f"{name}__{cfg['id'].replace(' ', '_').replace(':', '-').replace('%', 'pct').replace('+', '_')}.json")
            json.dump(r, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
            print(f"  {name:13s} {cfg['id']:22s} " + (f"acc={r['acc']:.4f}" if task == "sst2" else f"ppl={r['ppl']:.2f}") +
                  (f" lat={r['latency_ms']:.1f}ms disk={r['disk_MB']:.0f}MB" if "latency_ms" in r else "") + f" nz={nz:.2f} ({r['secs']:.0f}s)", flush=True)
            del m

def latencies(models, n=50):
    """Run alone, after the accuracy runs: median CPU latency of FP32, INT8-dynamic and factorized SVD models."""
    p = os.path.join(C.HERE, "latency.json"); res = json.load(open(p)) if os.path.exists(p) else {}
    for name in models:
        if name in res: continue
        tok, base = C.load(name); task = C.MODELS[name]["task"]
        if tok.pad_token is None: tok.pad_token = tok.eos_token
        import gc
        builders = {"FP32": lambda: base, "INT8 dynamic": lambda: C.compress(base, {"kind": "dyn8"})[0],
                    "SVD-75%": lambda: C.factorize(base, 0.75), "SVD-50%": lambda: C.factorize(base, 0.5)}
        res[name] = {}
        for k, build in builders.items():            # one compressed copy in memory at a time
            m = build(); res[name][k] = C.latency(m, tok, task, n)
            if m is not base: del m
            gc.collect()
        res[name]["threads"] = torch.get_num_threads()
        json.dump(res, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p); print("latency", name, res[name], flush=True)

if __name__ == "__main__":
    if sys.argv[1:2] == ["--latency"]: latencies(sys.argv[2:] or list(C.MODELS))
    else: main(sys.argv[1:] or list(C.MODELS))
    print("ALL DONE", flush=True)
