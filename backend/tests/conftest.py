import sys
from pathlib import Path

# 让 `pytest` 在任意工作目录都能定位到 src 包。
BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
