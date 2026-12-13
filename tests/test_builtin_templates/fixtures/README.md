# Test fixtures

Reference data the built-in templates are checked against. The data is not
tracked in git: run the script in each folder to write it. Tests whose data is
missing are skipped.

| Folder | What it is | Source and licence |
|---|---|---|
| `deepseek_v4/` | Input/output pairs of the official DeepSeek-V4 encoder (`encoding/tests`, cases 1 to 3), copied unmodified; `fetch.py` downloads them. | `deepseek-ai/DeepSeek-V4-Pro` on Hugging Face, MIT. |
| `kimi_k2/golden_<model>.json` | Outputs of the official Kimi K2-Instruct, K2-Instruct-0905, K2-Thinking, K2.5, K2.6 and K2.7-Code chat templates for the cases in `generate_golden.py`, rendered by each model's own tokenizer (`trust_remote_code`), which sorts the tools and from K2.5 on writes them in TypeScript style. | Rendered with `moonshotai/Kimi-K2-*`, Modified MIT. |
| `k2_horizon/golden.json` | Outputs of the official K2-Horizon chat template for the cases in `generate_golden.py`. | Rendered from `IFM/K2-Horizon-375B-A23B`, Apache-2.0. |
| `qwen3/golden.json` | Outputs of the official Qwen3 chat template for the cases in `generate_golden.py`. | Rendered from `Qwen/Qwen3-8B`, Apache-2.0. |
| `qwen3_5/golden_<model>.json` | Outputs of the official Qwen3.5, Qwen3.6 and Qwen3.8 chat templates for the cases in `generate_golden.py` (3.8 is not a builtin yet). | Rendered from `Qwen/Qwen3.5-9B`, `Qwen/Qwen3.6-27B`, `Qwen/Qwen3.8-27B`, Apache-2.0. |

Each golden record keeps its inputs next to the output, so once a file is written
the tests need neither the model files nor network access.
