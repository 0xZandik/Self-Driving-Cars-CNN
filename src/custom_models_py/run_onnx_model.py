"""Run an ONNX driving model in CARLA (requires onnxruntime installed).

Export PyTorch/TF models to ONNX for a portable format.
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
GENERIC = os.path.join(HERE, "run_model_carla_generic.py")
args = sys.argv[1:]
if "--model" not in args:
    print("ERROR: pass --model path/to/model.onnx")
    sys.exit(2)
cmd = [sys.executable, GENERIC, "--backend", "onnx"] + args
print("Launching:", " ".join(cmd))
raise SystemExit(subprocess.call(cmd))
