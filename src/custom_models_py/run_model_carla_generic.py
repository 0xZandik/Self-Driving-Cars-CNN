"""Generic CARLA model runner (best-effort "many architectures" bridge).

Runs a driving model in CARLA 0.9.8 and shows a chase-camera view (like manual_control)
while the model reads a front camera frame.

Supported now on this PC (no TensorFlow/PyTorch required):
- Keras .h5 Nvidia/PilotNet-style sequential CNN models (conv2d/flatten/dense, 1 steering output)
  via built-in NumPy+h5py backend. Auto-detects old/new Keras layer names and input size.
- Configurable preprocessing + output mapping so similar end-to-end steering models can be reused.

Optional backends (used automatically if installed): keras/tf.keras, onnxruntime, torch/torchscript.

Examples (CARLA server must be running):
  # Run default model.h5 in this folder (chase view, safe with NPC traffic)
  & "$env:LOCALAPPDATA\\Programs\\Python\\Python37\\python.exe" "C:\\Users\\YourUserName\\Desktop\\CARLA 0.9.8\\PY_MY_MODEL\\run_model_carla_generic.py" --no-sync

  # Use a different model file
  & "$env:LOCALAPPDATA\\Programs\\Python\\Python37\\python.exe" "C:\\Users\\YourUserName\\Desktop\\CARLA 0.9.8\\PY_MY_MODEL\\run_model_carla_generic.py" --no-sync --model "D:\\path\\other_model.h5"

  # Inspect model only (no CARLA connection needed)
  & "$env:LOCALAPPDATA\\Programs\\Python\\Python37\\python.exe" "C:\\Users\\YourUserName\\Desktop\\CARLA 0.9.8\\PY_MY_MODEL\\run_model_carla_generic.py" --model model.h5 --dry-run
"""
import argparse
import json
import math
import os
import random
import sys
import time

# --- Make CARLA .egg importable (local CARLA 0.9.8 install) ---
WN = r"D:\bachelor final year\capstone\CARLA_0.9.8\WindowsNoEditor"
CARLA_EGG = os.path.join(WN, "PythonAPI", "carla", "dist", "carla-0.9.8-py3.7-win-amd64.egg")
AGENTS_PATH = os.path.join(WN, "PythonAPI", "carla")
for p in (CARLA_EGG, AGENTS_PATH):
    if p not in sys.path:
        sys.path.append(p)

import numpy as np
import pygame
import carla


# --------------------------- preprocessing ---------------------------

def resize_rgb(image_rgb, width, height):
    """Nearest-neighbor resize using numpy only (no cv2/PIL)."""
    src_h, src_w = image_rgb.shape[:2]
    if src_h == height and src_w == width:
        return image_rgb
    ys = ((np.arange(height) + 0.5) * (src_h / float(height)) - 0.5).astype(np.int32)
    xs = ((np.arange(width) + 0.5) * (src_w / float(width)) - 0.5).astype(np.int32)
    ys = np.clip(ys, 0, src_h - 1)
    xs = np.clip(xs, 0, src_w - 1)
    return image_rgb[ys[:, None], xs[None, :], :]


def rgb2yuv(image_rgb):
    x = image_rgb.astype(np.float32)
    r, g, b = x[:, :, 0], x[:, :, 1], x[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.14714119 * r - 0.28886916 * g + 0.43601035 * b + 128.0
    v = 0.61497538 * r - 0.51496512 * g - 0.10001026 * b + 128.0
    return np.stack([y, u, v], axis=2).astype(np.float32)


def to_gray(image_rgb):
    x = image_rgb.astype(np.float32)
    g = 0.299 * x[:, :, 0] + 0.587 * x[:, :, 1] + 0.114 * x[:, :, 2]
    return g[:, :, None]


def parse_crop(crop_str):
    # format: "top:bottom" using Udacity-style pixels after resize-to-source (e.g. 60:25 means [60:-25])
    if not crop_str or crop_str.lower() == "none":
        return None
    parts = crop_str.split(":")
    if len(parts) != 2:
        raise ValueError("--crop must look like top:bottom (example: 60:25)")
    return int(parts[0]), int(parts[1])


def preprocess_frame(image_rgb, args, model_input_shape):
    """image_rgb uint8 HxWx3 -> float32 model input HxWxC."""
    img = image_rgb

    # Source size for crop: Udacity pipeline assumes 160x320 then crop 60:-25.
    src_h = args.source_height
    src_w = args.source_width
    if src_h and src_w and (img.shape[0] != src_h or img.shape[1] != src_w):
        img = resize_rgb(img, src_w, src_h)

    crop = parse_crop(args.crop)
    if crop is not None:
        top, bottom = crop
        img = img[top:(img.shape[0] - bottom), :, :]

    # Model input size (H,W,C)
    in_h = int(model_input_shape[0]) if model_input_shape and model_input_shape[0] else args.input_height
    in_w = int(model_input_shape[1]) if model_input_shape and model_input_shape[1] else args.input_width
    in_c = int(model_input_shape[2]) if model_input_shape and len(model_input_shape) > 2 and model_input_shape[2] else args.input_channels

    if img.shape[0] != in_h or img.shape[1] != in_w:
        img = resize_rgb(img, in_w, in_h)

    if args.color == "yuv":
        img = rgb2yuv(img)
    elif args.color == "rgb":
        img = img.astype(np.float32)
    elif args.color == "bgr":
        img = img[:, :, ::-1].astype(np.float32)
    elif args.color == "gray":
        img = to_gray(img)
    else:
        raise ValueError("Unsupported --color: %s" % args.color)

    if in_c == 1 and img.shape[2] == 3:
        img = to_gray(img)
    elif in_c == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)

    img = img.astype(np.float32)

    norm = args.normalize
    if norm == "udacity":      # x/127.5 - 1.0
        img = img / 127.5 - 1.0
    elif norm == "zero_one":
        img = img / 255.0
    elif norm == "minus1_1":
        img = img / 127.5 - 1.0
    elif norm == "none":
        pass
    else:
        raise ValueError("Unsupported --normalize: %s" % norm)

    return img.astype(np.float32)


# --------------------------- model backends ---------------------------

def _get_h5_model_config(h5_path):
    try:
        import h5py
        with h5py.File(h5_path, "r") as f:
            raw = f.attrs.get("model_config")
            if raw is None:
                return None
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="ignore")
            return json.loads(raw)
    except Exception:
        return None


def _infer_input_shape_from_h5(h5_path):
    cfg = _get_h5_model_config(h5_path)
    if not cfg:
        return None
    layers = cfg.get("config")
    if isinstance(layers, dict) and "layers" in layers:  # newer keras format
        layers = layers["layers"]
    if not isinstance(layers, list) or not layers:
        return None
    first = layers[0].get("config", {})
    shape = first.get("batch_input_shape") or first.get("batch_shape")
    if not shape or len(shape) < 4:
        return None
    return tuple(shape[1:4])  # (H,W,C)


def _infer_layer_order_from_h5(h5_path):
    cfg = _get_h5_model_config(h5_path)
    names = []
    if cfg:
        layers = cfg.get("config")
        if isinstance(layers, dict) and "layers" in layers:
            layers = layers["layers"]
        if isinstance(layers, list):
            for l in layers:
                c = l.get("config", {})
                n = c.get("name") or l.get("name")
                if n:
                    names.append((l.get("class_name", ""), n))
    return names


def elu(x, alpha=1.0):
    return np.where(x >= 0.0, x, alpha * (np.exp(x) - 1.0))


def relu(x):
    return np.maximum(x, 0.0)


def conv2d_nhwc(x, kernel, bias, strides=(1, 1), padding="valid"):
    if x.ndim == 3:
        x = x[None, ...]
    _, h, w, cin = x.shape
    kh, kw, kcin, cout = kernel.shape
    if kcin != cin:
        raise ValueError("Conv input channels mismatch: kernel expects %d got %d" % (kcin, cin))
    sh, sw = strides
    if padding == "valid":
        out_h = (h - kh) // sh + 1
        out_w = (w - kw) // sw + 1
        xpad = x
    elif padding == "same":
        out_h = int(math.ceil(h / float(sh)))
        out_w = int(math.ceil(w / float(sw)))
        pad_h = max((out_h - 1) * sh + kh - h, 0)
        pad_w = max((out_w - 1) * sw + kw - w, 0)
        pt, pl = pad_h // 2, pad_w // 2
        xpad = np.pad(x, ((0, 0), (pt, pad_h - pt), (pl, pad_w - pl), (0, 0)), mode="constant")
    else:
        raise ValueError("Unsupported padding: %s" % padding)
    out = np.zeros((1, out_h, out_w, cout), dtype=np.float32)
    for oy in range(out_h):
        iy = oy * sh
        for ox in range(out_w):
            ix = ox * sw
            patch = xpad[0, iy:iy + kh, ix:ix + kw, :]
            out[0, oy, ox, :] = np.tensordot(patch, kernel, axes=([0, 1, 2], [0, 1, 2])) + bias
    return out


def dense(x, kernel, bias):
    x = np.asarray(x, dtype=np.float32).reshape(1, -1)
    return x.dot(kernel.astype(np.float32)) + bias.astype(np.float32)


class NumpyH5SequentialModel(object):
    """Built-in loader for common Keras sequential steering CNNs saved as .h5.

    Supports: Conv2D/Convolution2D, Flatten, Dense, Dropout, Lambda (normalization
    handled in preprocess), basic activations. Works with old Keras1.x weight names.
    """

    def __init__(self, h5_path):
        import h5py
        self.h5_path = h5_path
        self.layers = []
        self.input_shape = _infer_input_shape_from_h5(h5_path)  # (H,W,C) or None
        order = _infer_layer_order_from_h5(h5_path)

        with h5py.File(h5_path, "r") as f:
            def find_group(layer_name):
                candidates = ["model_weights/%s" % layer_name, layer_name]
                for base in candidates:
                    if base in f:
                        return f[base]
                hits = []
                def walk(g, path=""):
                    for k, v in g.items():
                        p = path + "/" + k if path else k
                        if isinstance(v, h5py.Group) and (p.endswith("/" + layer_name) or p == layer_name or k == layer_name):
                            hits.append(v)
                        if isinstance(v, h5py.Group):
                            walk(v, p)
                walk(f)
                return hits[0] if hits else None

            def collect_datasets(group):
                out = {}
                if group is None:
                    return out
                def walk(g):
                    for k, v in g.items():
                        if isinstance(v, h5py.Dataset):
                            out[k] = np.array(v)
                        elif isinstance(v, h5py.Group):
                            walk(v)
                if isinstance(group, h5py.Dataset):
                    out[group.name.split("/")[-1]] = np.array(group)
                else:
                    walk(group)
                return out

            def get_wb(ds, layer_name):
                kernel = bias = None
                for k, v in ds.items():
                    lk = k.lower()
                    if kernel is None and ("kernel" in lk or lk.endswith("_w:0") or lk.endswith("_w") or "weight" in lk):
                        kernel = np.array(v, dtype=np.float32)
                    if bias is None and ("bias" in lk or lk.endswith("_b:0") or lk.endswith("_b")):
                        bias = np.array(v, dtype=np.float32)
                if kernel is None or bias is None:
                    raise ValueError("Missing kernel/bias for %s (keys=%s)" % (layer_name, list(ds.keys())))
                return kernel, bias

            if not order:
                order = [
                    ("Convolution2D", "convolution2d_1"), ("Convolution2D", "convolution2d_2"),
                    ("Convolution2D", "convolution2d_3"), ("Convolution2D", "convolution2d_4"),
                    ("Convolution2D", "convolution2d_5"), ("Dropout", "dropout_1"),
                    ("Flatten", "flatten_1"), ("Dense", "dense_1"), ("Dense", "dense_2"),
                    ("Dense", "dense_3"), ("Dense", "dense_4")
                ]

            for class_name, name in order:
                cname = (class_name or "").lower()
                lname = name.lower()
                if "conv" in cname or lname.startswith("conv"):
                    ds = collect_datasets(find_group(name))
                    k, b = get_wb(ds, name)
                    strides, padding, activation = (1, 1), "valid", "elu"
                    cfg = _get_h5_model_config(h5_path)
                    if cfg:
                        layers = cfg.get("config")
                        if isinstance(layers, dict) and "layers" in layers:
                            layers = layers["layers"]
                        if isinstance(layers, list):
                            for l in layers:
                                c = l.get("config", {})
                                if c.get("name") == name:
                                    subs = c.get("subsample") or c.get("strides") or [1, 1]
                                    strides = tuple(int(x) for x in subs)
                                    padding = c.get("border_mode") or c.get("padding") or "valid"
                                    activation = c.get("activation") or activation
                                    break
                    if name.lower() in ("convolution2d_1", "convolution2d_2", "convolution2d_3", "conv2d_1", "conv2d_2", "conv2d_3"):
                        strides = (2, 2)
                    self.layers.append(("conv", {"name": name, "k": k, "b": b, "strides": strides, "padding": padding, "activation": activation}))
                elif "dense" in cname or lname.startswith("dense"):
                    ds = collect_datasets(find_group(name))
                    k, b = get_wb(ds, name)
                    activation = "elu"
                    cfg = _get_h5_model_config(h5_path)
                    if cfg:
                        layers = cfg.get("config")
                        if isinstance(layers, dict) and "layers" in layers:
                            layers = layers["layers"]
                        if isinstance(layers, list):
                            for l in layers:
                                c = l.get("config", {})
                                if c.get("name") == name:
                                    activation = c.get("activation") or activation
                                    break
                    self.layers.append(("dense", {"name": name, "k": k, "b": b, "activation": activation}))
                elif "flatten" in cname or lname.startswith("flatten"):
                    self.layers.append(("flatten", {"name": name}))
                elif "dropout" in cname or "lambda" in cname or "activation" in cname or "inputlayer" in cname:
                    self.layers.append(("noop", {"name": name, "class": class_name}))
                else:
                    g = find_group(name)
                    if g is not None and collect_datasets(g):
                        raise ValueError("Unsupported layer with weights: %s (%s)" % (name, class_name))
                    self.layers.append(("noop", {"name": name, "class": class_name}))

            if not any(k == "dense" for k, _ in self.layers):
                raise ValueError("No dense layers found; model architecture not supported by numpy backend.")
            for i in range(len(self.layers) - 1, -1, -1):
                if self.layers[i][0] == "dense":
                    p = self.layers[i][1]
                    if p.get("activation") == "elu" and p["b"].shape[0] == 1:
                        p["activation"] = "linear"
                    break

    def predict(self, model_input):
        x = np.asarray(model_input, dtype=np.float32)
        if x.ndim == 3:
            x = x[None, ...]
        for kind, p in self.layers:
            if kind == "conv":
                x = conv2d_nhwc(x, p["k"], p["b"], strides=p["strides"], padding=p["padding"])
                act = (p.get("activation") or "linear").lower()
                if act == "elu":
                    x = elu(x)
                elif act == "relu":
                    x = relu(x)
                elif act in ("linear", "none"):
                    pass
                else:
                    x = elu(x)
            elif kind == "flatten":
                x = x.reshape(1, -1)
            elif kind == "dense":
                x = dense(x, p["k"], p["b"])
                act = (p.get("activation") or "linear").lower()
                if act == "elu":
                    x = elu(x)
                elif act == "relu":
                    x = relu(x)
                elif act in ("linear", "none"):
                    pass
                elif act == "tanh":
                    x = np.tanh(x)
                elif act == "sigmoid":
                    x = 1.0 / (1.0 + np.exp(-x))
            elif kind == "noop":
                pass
            else:
                raise ValueError("Unknown layer kind %s" % kind)
        return np.asarray(x).reshape(-1)


class KerasBackendModel(object):
    def __init__(self, path):
        try:
            from keras.models import load_model  # type: ignore
        except Exception:
            from tensorflow.keras.models import load_model  # type: ignore
        self.model = load_model(path, compile=False)
        self.input_shape = None
        try:
            shp = self.model.inputs[0].shape
            vals = []
            for d in list(shp)[1:4]:
                vals.append(None if d is None else int(d))
            if len(vals) == 3:
                self.input_shape = tuple(vals)
        except Exception:
            pass

    def predict(self, model_input):
        x = np.asarray(model_input, dtype=np.float32)[None, ...]
        y = self.model.predict(x, batch_size=1, verbose=0)
        return np.asarray(y).reshape(-1)


def load_any_model(model_path, backend="auto", layout="nhwc"):
    errors = []
    backend = (backend or "auto").lower()
    layout = (layout or "nhwc").lower()
    ext = os.path.splitext(model_path)[1].lower()

    def try_numpy():
        m = NumpyH5SequentialModel(model_path)
        ish = m.input_shape or (66, 200, 3)
        dummy = np.zeros((int(ish[0]), int(ish[1]), int(ish[2])), dtype=np.float32)
        out = m.predict(dummy)
        return m, "numpy-h5-sequential", ish, out

    def try_keras():
        m = KerasBackendModel(model_path)
        ish = m.input_shape or (66, 200, 3)
        dummy = np.zeros((int(ish[0]), int(ish[1]), int(ish[2])), dtype=np.float32)
        out = m.predict(dummy)
        return m, "keras", ish, out

    if backend in ("auto", "numpy", "numpy-h5-sequential"):
        if ext in (".h5", ".hdf5"):
            try:
                return try_numpy()
            except Exception as e:
                errors.append("numpy-h5-sequential: %s" % e)
        elif backend != "auto":
            errors.append("numpy-h5-sequential backend supports .h5/.hdf5 only")

    if backend in ("auto", "keras", "tf", "tensorflow"):
        if ext in (".h5", ".hdf5", ".keras", "") or os.path.isdir(model_path):
            try:
                return try_keras()
            except Exception as e:
                errors.append("keras: %s" % e)
        elif backend != "auto":
            errors.append("keras backend supports .h5/.keras/SavedModel dirs")

    if backend in ("onnx",) or (backend == "auto" and ext == ".onnx"):
        try:
            import onnxruntime as ort  # type: ignore
            sess = ort.InferenceSession(model_path)
            inp = sess.get_inputs()[0]
            dims = tuple([d if isinstance(d, int) else None for d in inp.shape])
            ish = (dims[2], dims[3], dims[1]) if layout == "nchw" else dims[1:4]
            class ORTModel:
                input_shape = ish
                def predict(self, x):
                    arr = np.asarray(x, dtype=np.float32)
                    if layout == "nchw":
                        arr = np.transpose(arr, (2, 0, 1))
                    x = arr[None, ...]
                    return np.asarray(sess.run(None, {inp.name: x})[0]).reshape(-1)
            m = ORTModel()
            dummy = np.zeros((int(ish[0] or 66), int(ish[1] or 200), int(ish[2] or 3)), dtype=np.float32)
            return m, "onnxruntime", ish, m.predict(dummy)
        except Exception as e:
            errors.append("onnxruntime: %s" % e)

    if backend in ("torchscript", "torch") or (backend == "auto" and ext in (".pt", ".pth", ".ts")):
        try:
            import torch  # type: ignore
            tm = torch.jit.load(model_path, map_location="cpu")
            tm.eval()
            class TorchModel:
                input_shape = None
                def predict(self, x):
                    arr = np.asarray(x, dtype=np.float32)
                    if layout == "nchw":
                        arr = np.transpose(arr, (2, 0, 1))
                    t = torch.from_numpy(arr[None, ...])
                    with torch.no_grad():
                        y = tm(t)
                    if isinstance(y, (list, tuple)):
                        y = y[0]
                    return y.detach().cpu().numpy().reshape(-1)
            m = TorchModel()
            dummy = np.zeros((66, 200, 3), dtype=np.float32)
            return m, "torchscript", None, m.predict(dummy)
        except Exception as e:
            errors.append("torchscript: %s" % e)

    msg = "Could not load model '%s' (backend=%s).\n" % (model_path, backend)
    msg += "Tried:\n- " + "\n- ".join(errors) if errors else "No compatible backend tried."
    msg += "\n\nTips:\n"
    msg += "- For your current Nvidia/Keras .h5, use --backend auto (numpy-h5-sequential).\n"
    msg += "- For other architectures, install the matching runtime (tensorflow/keras, onnxruntime, or torch)\n"
    msg += "  in a compatible Python env, or export the model to ONNX/TorchScript.\n"
    msg += "- Use --dry-run to test loading without starting CARLA.\n"
    raise RuntimeError(msg)


# --------------------------- CARLA helpers ---------------------------

def find_spawn_point(world, index):
    spawns = world.get_map().get_spawn_points()
    if not spawns:
        raise RuntimeError("No spawn points found on this map.")
    if index < 0 or index >= len(spawns):
        index = random.randrange(len(spawns))
    return spawns[index], index, len(spawns)


def configure_sync(world, fixed_delta):
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = float(fixed_delta)
    settings.substepping = True
    settings.max_substep_delta_time = min(0.01, float(fixed_delta))
    settings.max_substeps = max(10, int(math.ceil(float(fixed_delta) / settings.max_substep_delta_time)))
    world.apply_settings(settings)


def restore_async(world):
    try:
        s = world.get_settings()
        s.synchronous_mode = False
        s.fixed_delta_seconds = None
        world.apply_settings(s)
    except Exception:
        pass


# --------------------------- control mapping ---------------------------

def pick_steering(prediction, args):
    arr = np.asarray(prediction).reshape(-1)
    idx = args.output_index
    if idx < 0 or idx >= len(arr):
        idx = 0
    steer = float(arr[idx]) * float(args.steer_scale)
    if args.output_tanh_clip:
        steer = float(math.tanh(steer))
    return float(np.clip(steer, -1.0, 1.0)), arr


def main():
    ap = argparse.ArgumentParser(description="Generic CARLA model runner")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.h5"))
    ap.add_argument("--config", default=None, help="Optional JSON config (auto-loads carla_cnn_config.json from model folder if present)")
    ap.add_argument("--backend", default="auto", choices=["auto", "numpy-h5-sequential", "keras", "onnx", "torchscript"])
    ap.add_argument("--layout", choices=["nhwc", "nchw"], default=None, help="Model input channel layout (nhwc default, nchw for PyTorch exports)")
    ap.add_argument("--dry-run", action="store_true", help="Load model + run dummy inference only; no CARLA")

    ap.add_argument("--spawn-index", type=int, default=50)
    ap.add_argument("--max-speed", type=float, default=30.0)
    ap.add_argument("--min-speed", type=float, default=10.0)
    ap.add_argument("--throttle-gain", type=float, default=1.0)
    ap.add_argument("--steer-scale", type=float, default=None, help="Multiply model steering output")
    ap.add_argument("--output-index", type=int, default=None, help="Which output element is steering")
    ap.add_argument("--output-tanh-clip", action="store_true", help="Apply tanh before clipping to [-1,1]")
    ap.add_argument("--fixed-delta", type=float, default=0.05)
    ap.add_argument("--no-sync", action="store_true")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--view", choices=["chase", "hood", "dashboard"], default="chase")
    ap.add_argument("--model-camera-width", type=int, default=None, help="Model camera sensor resolution width (default 320)")
    ap.add_argument("--model-camera-height", type=int, default=None, help="Model camera sensor resolution height (default 160)")
    ap.add_argument("--fov", type=float, default=None, help="Model camera field of view in degrees (default 100)")

    ap.add_argument("--source-width", type=int, default=None, help="Resize CARLA frame to this width before crop (default 320)")
    ap.add_argument("--source-height", type=int, default=None, help="Resize CARLA frame to this height before crop (default 160)")
    ap.add_argument("--crop", default=None, help="Crop top:bottom pixels AFTER source resize (default 60:25; 'none' disables)")
    ap.add_argument("--input-width", type=int, default=None)
    ap.add_argument("--input-height", type=int, default=None)
    ap.add_argument("--input-channels", type=int, default=None)
    ap.add_argument("--color", choices=["yuv", "rgb", "bgr", "gray"], default=None)
    ap.add_argument("--normalize", choices=["udacity", "zero_one", "minus1_1", "none"], default=None)
    args = ap.parse_args()

    model_path = os.path.abspath(args.model)
    if not os.path.exists(model_path):
        print("ERROR: Model not found:", model_path)
        return 2

    # Resolve config JSON (auto-detect from model folder when present)
    cfg_path = args.config
    if cfg_path is None:
        mdir = os.path.dirname(model_path)
        for cand in (os.path.join(mdir, "carla_cnn_config.json"), os.path.join(mdir, os.path.splitext(os.path.basename(model_path))[0] + "_config.json")):
            if os.path.exists(cand):
                cfg_path = cand
                break
    cfg = {}
    if cfg_path:
        if not os.path.exists(cfg_path):
            print("ERROR: Config file not found:", cfg_path)
            return 2
        with open(cfg_path, "r", encoding="utf-8") as cf:
            cfg = json.load(cf)
        print("Loaded config JSON:", cfg_path)

    # Apply config values only where user did NOT explicitly pass a CLI flag
    flag_map = {
        "steer_scale": ("--steer-scale", 1.0),
        "output_index": ("--output-index", 0),
        "source_width": ("--source-width", 320),
        "source_height": ("--source-height", 160),
        "crop": ("--crop", "60:25"),
        "color": ("--color", "yuv"),
        "normalize": ("--normalize", "udacity"),
        "layout": ("--layout", "nhwc"),
        "model_camera_width": ("--model-camera-width", None),
        "model_camera_height": ("--model-camera-height", None),
        "fov": ("--fov", 100.0),
    }
    for attr, (flag, fallback) in flag_map.items():
        if getattr(args, attr, None) is None:
            if flag not in sys.argv and attr in cfg:
                setattr(args, attr, cfg[attr])
            else:
                setattr(args, attr, fallback)
    if args.model_camera_width is None:
        args.model_camera_width = args.source_width
    if args.model_camera_height is None:
        args.model_camera_height = args.source_height

    print("=" * 72)
    print("Generic CARLA model runner")
    print("Model:", model_path)
    model, backend_name, model_input_shape, test_out = load_any_model(model_path, args.backend, layout=args.layout)
    if model_input_shape is None:
        model_input_shape = (args.input_height or 66, args.input_width or 200, args.input_channels or 3)
    else:
        h = model_input_shape[0] or args.input_height or 66
        w = model_input_shape[1] or args.input_width or 200
        c = model_input_shape[2] if len(model_input_shape) > 2 and model_input_shape[2] else (args.input_channels or 3)
        model_input_shape = (int(h), int(w), int(c))
    if args.input_height: model_input_shape = (args.input_height, model_input_shape[1], model_input_shape[2])
    if args.input_width:  model_input_shape = (model_input_shape[0], args.input_width, model_input_shape[2])
    if args.input_channels: model_input_shape = (model_input_shape[0], model_input_shape[1], args.input_channels)
    elif model_input_shape[2] is None: model_input_shape = (model_input_shape[0], model_input_shape[1], args.input_channels or cfg.get("input_channels", 3))

    print("Backend:", backend_name)
    print("Model input shape (H,W,C):", model_input_shape)
    print("Test output shape:", np.asarray(test_out).shape, " sample:", np.asarray(test_out).reshape(-1)[:6])

    if args.dry_run:
        dummy = np.zeros((args.height, args.width, 3), dtype=np.uint8)
        inp = preprocess_frame(dummy, args, model_input_shape)
        pred = model.predict(inp)
        steer, arr = pick_steering(pred, args)
        print("Dry-run preprocess output:", inp.shape, inp.dtype, "min/max", float(inp.min()), float(inp.max()))
        print("Dry-run prediction:", arr, " -> steering:", steer)
        print("DRY RUN OK")
        return 0

    random.seed(42)
    pygame.init(); pygame.font.init()
    display = pygame.display.set_mode((args.width, args.height), pygame.HWSURFACE | pygame.DOUBLEBUF)
    pygame.display.set_caption("CARLA - Generic Model Runner")
    font = pygame.font.Font(pygame.font.get_default_font(), 20)
    clock = pygame.time.Clock()

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.get_world()
    original_settings = world.get_settings()
    if not args.no_sync:
        configure_sync(world, args.fixed_delta)
        print("Synchronous mode ON (fixed_delta=%s)" % args.fixed_delta)
    else:
        print("Synchronous mode OFF (--no-sync)")

    blueprint_library = world.get_blueprint_library()
    vehicle_bp = blueprint_library.filter("vehicle.tesla.model3")[0]
    vehicle_bp.set_attribute("role_name", "hero")
    spawn_point, spawn_index, spawn_count = find_spawn_point(world, args.spawn_index)
    print("Spawning vehicle at spawn index %d/%d" % (spawn_index, spawn_count))

    vehicle = None; model_camera = None; view_camera = None
    model_latest = {"rgb": None}; view_latest = {"rgb": None}
    try:
        vehicle = world.spawn_actor(vehicle_bp, spawn_point)
        print("Vehicle spawned. Driving with model.")

        model_cam_bp = blueprint_library.find("sensor.camera.rgb")
        model_cam_bp.set_attribute("image_size_x", str(args.model_camera_width))
        model_cam_bp.set_attribute("image_size_y", str(args.model_camera_height))
        model_cam_bp.set_attribute("fov", str(args.fov))
        model_camera = world.spawn_actor(model_cam_bp, carla.Transform(carla.Location(x=1.6, z=1.7)), attach_to=vehicle)
        model_camera.listen(lambda image: model_latest.__setitem__("rgb", np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))[:, :, :3][:, :, ::-1].copy()))

        view_cam_bp = blueprint_library.find("sensor.camera.rgb")
        view_cam_bp.set_attribute("image_size_x", str(args.width))
        view_cam_bp.set_attribute("image_size_y", str(args.height))
        view_cam_bp.set_attribute("fov", "90")
        if args.view == "chase":
            view_transform = carla.Transform(carla.Location(x=-5.5, z=2.8), carla.Rotation(pitch=-15.0))
            attachment = carla.AttachmentType.SpringArm
        else:
            view_transform = carla.Transform(carla.Location(x=1.6, z=1.7)); attachment = carla.AttachmentType.Rigid
        view_camera = world.spawn_actor(view_cam_bp, view_transform, attach_to=vehicle, attachment_type=attachment)
        view_camera.listen(lambda image: view_latest.__setitem__("rgb", np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))[:, :, :3][:, :, ::-1].copy()))

        for _ in range(10):
            world.wait_for_tick() if args.no_sync else world.tick()

        speed_limit = float(args.max_speed); steer_smoothed = 0.0; frame_count = 0; t0 = time.time()
        print("Running. ESC / close window to quit.")
        running = True
        while running:
            world.wait_for_tick() if args.no_sync else world.tick()
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYUP and event.key == pygame.K_ESCAPE):
                    running = False
            view_rgb = view_latest["rgb"]; model_rgb = model_latest["rgb"]
            if view_rgb is None or model_rgb is None:
                clock.tick(30); continue

            surface = pygame.surfarray.make_surface(view_rgb.swapaxes(0, 1)); display.blit(surface, (0, 0))
            v = vehicle.get_velocity(); speed_kmh = 3.6 * math.sqrt(v.x*v.x + v.y*v.y + v.z*v.z)
            inp = preprocess_frame(model_rgb, args, model_input_shape)
            pred = model.predict(inp)
            raw_steer, arr = pick_steering(pred, args)
            steer_smoothed = 0.7 * steer_smoothed + 0.3 * raw_steer
            if speed_kmh > speed_limit: speed_limit = float(args.min_speed)
            else: speed_limit = float(args.max_speed)
            throttle = 1.0 - (steer_smoothed ** 2) - (speed_kmh / max(speed_limit, 1.0)) ** 2
            throttle = float(np.clip(throttle * args.throttle_gain, 0.0, 1.0)); brake = 0.0
            if throttle < 0.05 and speed_kmh > speed_limit:
                brake = float(np.clip((speed_kmh - speed_limit) / max(speed_limit, 1.0), 0.0, 0.5)); throttle = 0.0
            vehicle.apply_control(carla.VehicleControl(throttle=throttle, steer=steer_smoothed, brake=brake))

            frame_count += 1; fps = frame_count / max(time.time() - t0, 1e-3)
            lines = [
                "Backend: %s | view: %s | in: %s" % (backend_name, args.view, model_input_shape),
                "Steer: %+0.3f  throttle: %.2f  brake: %.2f  speed: %.1f km/h" % (steer_smoothed, throttle, brake, speed_kmh),
                "Model out[0:4]: %s" % (np.array2string(arr[:4], precision=3),),
                "ESC / close window to quit",
            ]
            y = 10
            for line in lines:
                surf = font.render(line, True, (255, 255, 255), (0, 0, 0)); display.blit(surf, (10, y)); y += 24
            pygame.display.flip(); clock.tick(30)
    finally:
        print("\nCleaning up actors...")
        for cam in (model_camera, view_camera):
            try:
                if cam is not None: cam.stop()
            except Exception: pass
        for cam in (model_camera, view_camera):
            try:
                if cam is not None: cam.destroy()
            except Exception: pass
        try:
            if vehicle is not None: vehicle.destroy()
        except Exception: pass
        if not args.no_sync:
            try:
                world.apply_settings(original_settings); restore_async(world)
            except Exception: pass
        try:
            world.wait_for_tick(3.0)
        except Exception:
            pass
        try:
            time.sleep(0.4)
        except Exception:
            pass
        pygame.quit()
        print("Done. Actors removed, CARLA settings restored.")
    return 0


if __name__ == "__main__":
    _rc = 0
    try:
        _rc = main() or 0
    except KeyboardInterrupt:
        _rc = 130
    except SystemExit as _se:
        _rc = int(_se.code or 0) if isinstance(_se.code, int) else (0 if _se.code is None else 1)
    except Exception:
        import traceback
        traceback.print_exc()
        _rc = 1
    import sys as _sys
    _sys.stdout.flush()
    _sys.stderr.flush()
    if _sys.platform == "win32":
        # Skip libcarla/Boost.Asio DllMain detach IOCP deadlock and PyEval_SaveThread finalization crash.
        import ctypes as _ct, time as _tm
        _ct.windll.kernel32.TerminateProcess(_ct.windll.kernel32.GetCurrentProcess(), int(_rc) & 0xFFFFFFFF)
        while True:
            _tm.sleep(3600)
    else:
        import os as _os
        _os._exit(_rc)
