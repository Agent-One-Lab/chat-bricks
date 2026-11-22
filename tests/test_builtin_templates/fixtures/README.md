# Test fixtures

Reference data the built-in templates are checked against. The data is not
tracked in git: run the script in each folder to write it. Tests whose data is
missing are skipped.

| Folder | What it is | Source and licence |
|---|---|---|
| `deepseek_v4/` | Input/output pairs of the official DeepSeek-V4 encoder (`encoding/tests`, cases 1 to 3), copied unmodified; `fetch.py` downloads them. | `deepseek-ai/DeepSeek-V4-Pro` on Hugging Face, MIT. |
| `k2_horizon/golden.json` | Outputs of the official K2-Horizon chat template for the cases in `generate_golden.py`. | Rendered from `IFM/K2-Horizon-375B-A23B`, Apache-2.0. |
| `qwen3/golden.json` | Outputs of the official Qwen3 chat template for the cases in `generate_golden.py`. | Rendered from `Qwen/Qwen3-8B`, Apache-2.0. |

Each golden record keeps its inputs next to the output, so once a file is written
the tests need neither the model files nor network access.
