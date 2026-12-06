"""Tables and paired tests for the transformer-compression benchmark."""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import binomtest
import comp_lib as C

HERE = C.HERE; NB = 10000
ORDER = [c["id"] for c in C.CONFIGS]

def mcnemar(a, b):
    n01 = int(((a == 1) & (b == 0)).sum()); n10 = int(((a == 0) & (b == 1)).sum())
    return 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue

def main():
    R = [json.load(open(f)) for f in glob.glob(os.path.join(HERE, "runs", "*.json"))]
    rng = np.random.default_rng(0); rows = []
    for model in C.MODELS:
        rm = {r["config"]: r for r in R if r["model"] == model}
        if "FP32" not in rm: continue
        base = rm["FP32"]
        if C.MODELS[model]["task"] == "sst2":
            b = np.array(base["correct"]); n = len(b); idx = rng.integers(0, n, (NB, n))
            for cid in [c for c in ORDER if c in rm]:
                r = rm[cid]; x = np.array(r["correct"]); d = x[idx].mean(1) - b[idx].mean(1)
                rows.append({"model": model, "config": cid, "metric": "acc", "value": r["acc"], "delta": r["acc"] - base["acc"],
                             "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5), "p": mcnemar(b, x) if cid != "FP32" else np.nan,
                             "storage_bits": r["storage_bits"], "nonzero": r["nonzero"], "disk_MB": r.get("disk_MB")})
        else:
            b = np.array(base["nll"]); n = len(b); idx = rng.integers(0, n, (NB, n))
            for cid in [c for c in ORDER if c in rm]:
                r = rm[cid]; x = np.array(r["nll"]); ratio = np.exp(x[idx].mean(1) - b[idx].mean(1))
                rows.append({"model": model, "config": cid, "metric": "ppl", "value": r["ppl"], "delta": r["ppl"] / base["ppl"],
                             "lo": np.percentile(ratio, 2.5), "hi": np.percentile(ratio, 97.5), "p": np.nan,
                             "storage_bits": r["storage_bits"], "nonzero": r["nonzero"], "disk_MB": r.get("disk_MB")})
    T = pd.DataFrame(rows); T.to_csv(os.path.join(HERE, "results.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(T.round(4).to_string(index=False))
    W = T.pivot(index="config", columns="model", values="value").reindex(ORDER); print(W.round(4).to_string())
    lat = os.path.join(HERE, "latency.json")
    if os.path.exists(lat): print(json.dumps(json.load(open(lat)), indent=1))

if __name__ == "__main__":
    main()
