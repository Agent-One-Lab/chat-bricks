"""Download the DeepSeek-V4.1 reference encoder's test pairs into this folder.

  python fetch.py

They are the input/output pairs in ``encoding/tests`` of
``deepseek-ai/DeepSeek-V4.1-Flash`` (MIT), used unmodified by
``test_deepseek_v4_1.py``. They are data, so they are not tracked.
"""

import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

HERE = Path(__file__).parent

for case in (1, 2, 3, 4, 5):
    for name in (f"test_input_{case}.json", f"test_output_{case}.txt"):
        shutil.copy(hf_hub_download("deepseek-ai/DeepSeek-V4.1-Flash", f"encoding/tests/{name}"), HERE / name)
        print("wrote", HERE / name)
