import sys
from pathlib import Path

# Les modules de src/ s'importent par leur nom, comme dans les scripts.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
