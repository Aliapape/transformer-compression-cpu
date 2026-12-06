# Post-Training Weight Compression of Transformers for CPU Deployment

Code and complete results for the study *"Post-Training Weight Compression of Transformer Models for CPU Deployment: An Empirical Comparison of Quantization, Pruning and Low-Rank Factorization"* (Ali Sahib Radhi, manuscript in preparation).

## What the study does

- **Models (4, Hugging Face Hub):** `textattack/bert-base-uncased-SST-2` and `distilbert/distilbert-base-uncased-finetuned-sst-2-english`, evaluated by SST-2 validation accuracy (872 sentences); `openai-community/gpt2` and `Qwen/Qwen2.5-0.5B`, evaluated by WikiText-2 test perplexity (128 windows of 512 tokens).
- **Configurations (16):** FP32; round-to-nearest quantization (8-bit and 4-bit per channel, 4-bit and 3-bit with groups of 128); PyTorch dynamic INT8; magnitude pruning at 30/50/70%; Wanda pruning at 50/70%; 2:4 magnitude and 2:4 Wanda sparsity; truncated SVD keeping 75/50% of parameters; and Wanda-50% combined with RTN-4 g128.
- All compression is post-training, with no weight update. It is applied to the linear layers inside the transformer blocks.
- **Statistics:** exact McNemar tests and bootstrap CIs (classifiers); paired bootstrap CIs of perplexity ratios (language models).
- **CPU latency:** median of 50 forward passes on two CPU threads, for FP32, INT8 dynamic and factorized SVD.

## Files

| File | Content |
|---|---|
| `comp_lib.py` | Model and data loading, compression methods, evaluation |
| `run_all.py` | Resumable runner. Writes one JSON file per (model, configuration) to `runs/`. `--latency` runs the CPU timing |
| `analyse.py` | Aggregates `runs/` into `results.csv` and computes the McNemar tests and bootstrap intervals |
| `runs/*.json` | Raw results for all 64 (model, configuration) pairs |
| `results.csv` | Accuracy / perplexity, change vs. FP32, 95% CI, p-value, storage bits, non-zero share, file size |
| `latency.json` | Median CPU latency (ms) |
| `cmp_results.png` | Figure 1 of the manuscript |
| `run_log_*.txt` | Console logs of the original runs |

## Reproducing

```bash
pip install -r requirements.txt
python run_all.py                 # all models; or e.g. python run_all.py GPT-2
python run_all.py --latency       # CPU latency
python analyse.py
```

## Licence

MIT. See `LICENSE`.
