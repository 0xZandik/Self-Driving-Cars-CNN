"""Auto-detect backend by model file/format and run in CARLA.

Examples:
  run_auto_model.py --no-sync --model model.h5
  run_auto_model.py --no-sync --model my_model.onnx
  run_auto_model.py --dry-run --model model.h5
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
GENERIC = os.path.join(HERE, "run_model_carla_generic.py")
model = os.path.join(HERE, "model.h5")
args = sys.argv[1:]
if "--model" not in args:
    args = ["--model", model] + args
cmd = [sys.executable, GENERIC, "--backend", "auto"] + args
print("Launching:", " ".join(cmd))
raise SystemExit(subprocess.call(cmd))
