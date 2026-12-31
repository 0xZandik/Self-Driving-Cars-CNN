"""Run a Keras/TensorFlow .h5 model in CARLA (requires keras/tensorflow installed).

Use this for other .h5 architectures (ResNet, custom CNNs, etc.) that the NumPy
backend cannot execute. Install deps first (see README).
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
GENERIC = os.path.join(HERE, "run_model_carla_generic.py")
model = os.path.join(HERE, "model.h5")
args = sys.argv[1:]
if "--model" not in args:
    args = ["--model", model] + args
cmd = [sys.executable, GENERIC, "--backend", "keras"] + args
print("Launching:", " ".join(cmd))
raise SystemExit(subprocess.call(cmd))
