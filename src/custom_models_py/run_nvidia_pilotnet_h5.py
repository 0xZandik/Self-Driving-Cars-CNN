"""Run an Nvidia/PilotNet-style Keras .h5 steering model in CARLA (works on this PC now).

Uses the built-in NumPy+h5py backend (no TensorFlow needed).
Default model: ./model.h5
"""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
GENERIC = os.path.join(HERE, "run_model_carla_generic.py")
model = os.path.join(HERE, "model.h5")
args = sys.argv[1:]
# allow overriding model by passing --model ...
if "--model" not in args:
    args = ["--model", model] + args
cmd = [sys.executable, GENERIC, "--backend", "numpy-h5-sequential"] + args
print("Launching:", " ".join(cmd))
raise SystemExit(subprocess.call(cmd))
