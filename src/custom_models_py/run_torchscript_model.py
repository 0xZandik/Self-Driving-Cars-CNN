"""Run a TorchScript (.pt/.ts) driving model in CARLA (requires torch installed).

Tip: export PyTorch model with torch.jit.script/trace first.
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
GENERIC = os.path.join(HERE, "run_model_carla_generic.py")
args = sys.argv[1:]
if "--model" not in args:
    print("ERROR: pass --model path/to/model.pt")
    sys.exit(2)
cmd = [sys.executable, GENERIC, "--backend", "torchscript"] + args
print("Launching:", " ".join(cmd))
raise SystemExit(subprocess.call(cmd))
