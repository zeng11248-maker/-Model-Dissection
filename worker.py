"""Each experiment has a clean module registry and its own model runtime."""
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',YOLO_AUTOINSTALL='false',
                  YOLO_CONFIG_DIR=str(ROOT/'cache/ultralytics'),MPLCONFIGDIR=str(ROOT/'cache/matplotlib'))
if __name__=='__main__':
    request=Path(sys.argv[1])
    body=json.loads(request.read_text(encoding='utf-8'))
    from server import run_experiment
    run_experiment(request.parent.name,body)
