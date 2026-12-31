"""Drive a CARLA car using YOUR trained Nvidia-style model (model.h5).

This is the CARLA bridge for your Udacity-style behavioral cloning model:
  CARLA RGB camera -> same preprocess as training (crop/resize/YUV/normalize) -> model -> steering
Then it applies throttle/brake in CARLA (simple speed controller).

No TensorFlow/Keras required if h5py is installed (this script can run the model
with NumPy for this exact Nvidia architecture). If Keras is installed, it will
use Keras load_model() automatically.

Usage (PowerShell) - run AFTER CARLA server is started:
  & "$env:LOCALAPPDATA\\Programs\\Python\\Python37\\python.exe" "C:\\Users\\YourUserName\\Desktop\\CARLA 0.9.8\\PY_MY_MODEL\\run_my_model_carla.py"

Common options:
  --model model.h5        Model file (default: model.h5 next to this script)
  --spawn-index 50        Which CARLA spawn point to use
  --town Town03           (info only; switch maps with start_carla.py/config.py)
  --max-speed 30          Target max speed in km/h (default: 30)
  --min-speed 10          Min speed when slowing for turns (default: 10)
  --fixed-delta 0.05      Run CARLA in sync mode at this step (recommended for stable inference)
  --no-sync               Use normal async mode instead
  --autopilot-fallback    If model can't be loaded, drive with CARLA autopilot (sanity check)

Controls:
  ESC / close window = quit (cleans up spawned car + camera)
"""
import argparse
import math
import os
import random
import sys
import time

# --- Make CARLA .egg importable (same local install used by the rest of this setup) ---
WN = r"D:\bachelor final year\capstone\CARLA_0.9.8\WindowsNoEditor"
CARLA_EGG = os.path.join(
    WN, "PythonAPI", "carla", "dist", "carla-0.9.8-py3.7-win-amd64.egg"
)
AGENTS_PATH = os.path.join(WN, "PythonAPI", "carla")
for p in (CARLA_EGG, AGENTS_PATH):
    if p not in sys.path:
        sys.path.append(p)

import numpy as np
import pygame
import carla

# Must match training (utils.py / model.py)
# Udacity training images were 160 (H) x 320 (W) x 3.
UDACITY_HEIGHT = 160
UDACITY_WIDTH = 320
IMAGE_HEIGHT = 66
IMAGE_WIDTH = 200
IMAGE_CHANNELS = 3
INPUT_SHAPE = (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS)


# --------------------------- image preprocessing ---------------------------
# Matches your utils.py preprocess(): crop -> resize(200x66) -> RGB2YUV
# No OpenCV required.
#
# IMPORTANT: utils.py crop() uses fixed pixel rows (60:-25) which assumes
# 160x320 Udacity frames. CARLA camera frames are a different size, so we
# first resize the CARLA frame to 320x160, then apply the exact same pipeline.

def crop(image_rgb):
    # utils.py: image[60:-25, :, :]  (removes sky top and car hood bottom)
    return image_rgb[60:-25, :, :]


def resize_rgb(image_rgb, width=IMAGE_WIDTH, height=IMAGE_HEIGHT):
    """Nearest-neighbor resize using numpy only (no cv2/PIL needed)."""
    src_h, src_w = image_rgb.shape[:2]
    if src_h == height and src_w == width:
        return image_rgb
    # Map destination pixel centers to source pixel indices
    ys = ((np.arange(height) + 0.5) * (src_h / float(height)) - 0.5).astype(np.int32)
    xs = ((np.arange(width) + 0.5) * (src_w / float(width)) - 0.5).astype(np.int32)
    ys = np.clip(ys, 0, src_h - 1)
    xs = np.clip(xs, 0, src_w - 1)
    return image_rgb[ys[:, None], xs[None, :], :]


def rgb2yuv(image_rgb):
    """Convert RGB uint8/float image to YUV (same color space as OpenCV COLOR_RGB2YUV)."""
    # OpenCV's RGB->YUV (BT.601) formula.
    x = image_rgb.astype(np.float32)
    r, g, b = x[:, :, 0], x[:, :, 1], x[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = -0.14714119 * r - 0.28886916 * g + 0.43601035 * b + 128.0
    v = 0.61497538 * r - 0.51496512 * g - 0.10001026 * b + 128.0
    return np.stack([y, u, v], axis=2).astype(np.float32)


def preprocess(image_rgb):
    """Full preprocessing pipeline matching utils.py (expects Udacity-sized frame)."""
    # Ensure Udacity input size before fixed-pixel crop.
    if image_rgb.shape[0] != UDACITY_HEIGHT or image_rgb.shape[1] != UDACITY_WIDTH:
        image_rgb = resize_rgb(image_rgb, UDACITY_WIDTH, UDACITY_HEIGHT)
    image = crop(image_rgb)
    image = resize_rgb(image, IMAGE_WIDTH, IMAGE_HEIGHT)
    image = rgb2yuv(image)
    return image.astype(np.float32)


# --------------------------- numpy model inference ---------------------------
# Lightweight forward pass for the exact Nvidia model from your model.py:
# Lambda(x/127.5-1) -> Conv24(5x5,s2,elu) -> Conv36(5x5,s2,elu) -> Conv48(5x5,s2,elu)
# -> Conv64(3x3,elu) -> Conv64(3x3,elu) -> Dropout(no-op) -> Flatten -> Dense100(elu)
# -> Dense50(elu) -> Dense10(elu) -> Dense1(linear)

def elu(x, alpha=1.0):
    return np.where(x >= 0.0, x, alpha * (np.exp(x) - 1.0))


def conv2d_nhwc(x, kernel, bias, strides=(1, 1), padding="valid"):
    """x: (1,H,W,Cin) or (H,W,Cin); kernel: (kh,kw,Cin,Cout); returns (1,Hout,Wout,Cout)."""
    if x.ndim == 3:
        x = x[None, ...]
    _, h, w, cin = x.shape
    kh, kw, kcin, cout = kernel.shape
    assert kcin == cin
    sh, sw = strides
    if padding == "valid":
        out_h = (h - kh) // sh + 1
        out_w = (w - kw) // sw + 1
        pad_top = pad_left = 0
    elif padding == "same":
        out_h = int(math.ceil(h / float(sh)))
        out_w = int(math.ceil(w / float(sw)))
        pad_h = max((out_h - 1) * sh + kh - h, 0)
        pad_w = max((out_w - 1) * sw + kw - w, 0)
        pad_top = pad_h // 2
        pad_left = pad_w // 2
        x = np.pad(x, ((0, 0), (pad_top, pad_h - pad_top), (pad_left, pad_w - pad_left), (0, 0)), mode="constant")
    else:
        raise ValueError("Unsupported padding: %r" % (padding,))

    out = np.zeros((1, out_h, out_w, cout), dtype=np.float32)
    # Small model: simple loop is clear and fast enough for this size on CPU.
    for oy in range(out_h):
        iy = oy * sh
        for ox in range(out_w):
            ix = ox * sw
            patch = x[0, iy:iy + kh, ix:ix + kw, :]  # (kh,kw,cin)
            # (kh,kw,cin) * (kh,kw,cin,cout) -> sum over kh,kw,cin
            out[0, oy, ox, :] = np.tensordot(patch, kernel, axes=([0, 1, 2], [0, 1, 2])) + bias
    return out


def dense(x, kernel, bias):
    # x: (1,N) or (N,), kernel: (N,M), bias: (M,)
    x = np.asarray(x, dtype=np.float32).reshape(1, -1)
    return x.dot(kernel.astype(np.float32)) + bias.astype(np.float32)


class NumpyNvidiaModel(object):
    """Loads weights from an .h5 file and runs the exact architecture from model.py."""

    def __init__(self, h5_path):
        import h5py  # small local dependency

        self.layers = []  # list of ('conv'|'dense'|'flatten'|'lambda'|'dropout', params)
        with h5py.File(h5_path, "r") as f:
            # Keras saves weights under /model_weights/<layer_name>/<layer_name>/...
            # but structure varies by Keras version. We search robustly by layer name.
            def find_weights(layer_name):
                # Common Keras 2.x HDF5 layouts
                candidates = [
                    "model_weights/%s/%s" % (layer_name, layer_name),
                    "%s/%s" % (layer_name, layer_name),
                    "model_weights/" + layer_name,
                    layer_name,
                ]
                for base in candidates:
                    if base in f:
                        g = f[base]
                        # Descend until we find datasets
                        while isinstance(g, h5py.Group):
                            keys = list(g.keys())
                            if not keys:
                                break
                            # Prefer groups/datasets that look like weight containers
                            # If datasets exist here (kernel/bias), stop.
                            if any(isinstance(g[k], h5py.Dataset) for k in keys):
                                break
                            # If single child, go down
                            if len(keys) == 1:
                                g = g[keys[0]]
                                continue
                            # Try to pick child whose name matches layer
                            pick = None
                            for k in keys:
                                if layer_name in k:
                                    pick = k
                                    break
                            g = g[pick if pick is not None else keys[0]]
                        if isinstance(g, h5py.Group):
                            ds = {k: np.array(g[k]) for k in g.keys() if isinstance(g[k], h5py.Dataset)}
                            if ds:
                                return ds
                # Fallback: deep search for a group containing kernel/bias for this layer
                found = {}

                def walk(group, path=""):
                    for k, v in group.items():
                        p = path + "/" + k if path else k
                        if isinstance(v, h5py.Dataset) and layer_name in p:
                            found.setdefault(os.path.dirname(p), {})[k] = np.array(v)
                        elif isinstance(v, h5py.Group):
                            walk(v, p)

                walk(f)
                # Choose the dict that has kernel
                for _p, ds in found.items():
                    names = {n.lower() for n in ds.keys()}
                    if any("kernel" in n or "weight" in n for n in names):
                        return ds
                return None

            def get_kernel_bias(ds, layer_name):
                if ds is None:
                    raise RuntimeError("Could not find weights for layer %r in %s" % (layer_name, h5_path))
                # normalize key names
                kernel = None
                bias = None
                for k, v in ds.items():
                    lk = k.lower()
                    if "kernel" in lk or lk.endswith("_w:0") or lk.endswith("_w") or "weight" in lk:
                        kernel = np.array(v, dtype=np.float32)
                    elif "bias" in lk or lk.endswith("_b:0") or lk.endswith("_b"):
                        bias = np.array(v, dtype=np.float32)
                if kernel is None or bias is None:
                    raise RuntimeError("Layer %r weights missing kernel/bias. Keys: %s" % (layer_name, list(ds.keys())))
                return kernel, bias

            # Architecture fixed to your model.py
            # Support both modern Keras names (conv2d_1/kernel:0) and older Keras names
            # (convolution2d_1/convolution2d_1_W:0) as seen in this model.h5.
            conv_specs = [
                (["conv2d_1", "convolution2d_1"], (2, 2), "valid"),
                (["conv2d_2", "convolution2d_2"], (2, 2), "valid"),
                (["conv2d_3", "convolution2d_3"], (2, 2), "valid"),
                (["conv2d_4", "convolution2d_4"], (1, 1), "valid"),
                (["conv2d_5", "convolution2d_5"], (1, 1), "valid"),
            ]
            dense_specs = [["dense_1"], ["dense_2"], ["dense_3"], ["dense_4"]]

            def first_found(name_options):
                for name in name_options:
                    ds = find_weights(name)
                    if ds is not None:
                        return name, ds
                return name_options[0], None

            for name_options, strides, padding in conv_specs:
                name, ds = first_found(name_options)
                k, b = get_kernel_bias(ds, name)
                # Keras conv kernel: (kh, kw, in_c, out_c)
                if k.ndim != 4:
                    raise RuntimeError("Unexpected kernel shape for %s: %s" % (name, k.shape))
                self.layers.append(("conv", {"name": name, "k": k, "b": b, "strides": strides, "padding": padding}))

            self.layers.append(("flatten", {}))

            for name_options in dense_specs:
                name, ds = first_found(name_options)
                k, b = get_kernel_bias(ds, name)
                if k.ndim != 2:
                    raise RuntimeError("Unexpected dense kernel shape for %s: %s" % (name, k.shape))
                self.layers.append(("dense", {"name": name, "k": k, "b": b}))

        # Sanity check: final dense should output 1 value
        last = self.layers[-1]
        assert last[0] == "dense" and last[1]["b"].shape[0] == 1

    def predict_steering(self, image_rgb):
        """image_rgb: HxWx3 uint8 RGB. Returns float steering angle."""
        x = preprocess(image_rgb)
        # Lambda: x / 127.5 - 1.0
        x = x / 127.5 - 1.0
        x = x.astype(np.float32)[None, ...]  # (1,H,W,C)

        dense_index = 0
        for kind, p in self.layers:
            if kind == "conv":
                x = conv2d_nhwc(x, p["k"], p["b"], strides=p["strides"], padding=p["padding"])
                x = elu(x)
            elif kind == "flatten":
                x = x.reshape(1, -1)
            elif kind == "dense":
                x = dense(x, p["k"], p["b"])
                dense_index += 1
                # last dense is linear output
                if dense_index < 4:
                    x = elu(x)
            else:
                raise RuntimeError("Unknown layer kind: %s" % kind)

        return float(x.reshape(-1)[0])


class KerasNvidiaModel(object):
    """Fallback: use Keras load_model if available."""

    def __init__(self, h5_path):
        from keras.models import load_model  # type: ignore

        self.model = load_model(h5_path, compile=False)

    def predict_steering(self, image_rgb):
        x = preprocess(image_rgb).astype(np.float32)[None, ...]
        x = x / 127.5 - 1.0  # model.py has Lambda, but be safe if Lambda was saved differently
        # If model already contains Lambda, double-normalizing would hurt; detect by trying raw first.
        try:
            # First try: pass preprocessed (not normalized) if model includes Lambda.
            x_raw = preprocess(image_rgb).astype(np.float32)[None, ...]
            y = self.model.predict(x_raw, batch_size=1, verbose=0)
            # Heuristic: if output is absurd, try normalized input (for models saved without Lambda)
            val = float(y.reshape(-1)[0])
            if abs(val) < 10.0:
                return val
        except Exception:
            pass
        y = self.model.predict(x, batch_size=1, verbose=0)
        return float(y.reshape(-1)[0])


def load_steering_model(model_path):
    errors = []
    # Prefer Keras if present (matches training stack exactly), else pure numpy+h5py.
    try:
        m = KerasNvidiaModel(model_path)
        return m, "keras"
    except Exception as e:
        errors.append("Keras load failed: %s" % e)

    try:
        m = NumpyNvidiaModel(model_path)
        # quick self-test
        dummy = np.zeros((160, 320, 3), dtype=np.uint8)
        _ = m.predict_steering(dummy)
        return m, "numpy+h5py"
    except Exception as e:
        errors.append("NumPy+h5py load failed: %s" % e)

    raise RuntimeError("Could not load model.\\n" + "\\n".join(errors))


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
        settings = world.get_settings()
        settings.synchronous_mode = False
        settings.fixed_delta_seconds = None
        world.apply_settings(settings)
    except Exception:
        pass


# --------------------------- main loop ---------------------------

def main():
    parser = argparse.ArgumentParser(description="Drive CARLA with your trained model.h5")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--model", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.h5"))
    parser.add_argument("--spawn-index", type=int, default=50, help="Spawn point index (default: 50, or random if out of range)")
    parser.add_argument("--town", default=None, help="Optional town to load before driving (e.g. Town03)")
    parser.add_argument("--max-speed", type=float, default=30.0, help="Target speed cap in km/h")
    parser.add_argument("--min-speed", type=float, default=10.0, help="Minimum speed when turning/slowing in km/h")
    parser.add_argument("--throttle-gain", type=float, default=1.0)
    parser.add_argument("--steer-gain", type=float, default=1.0, help="Multiply model steering output")
    parser.add_argument("--fixed-delta", type=float, default=0.05, help="Sync fixed delta seconds")
    parser.add_argument("--no-sync", action="store_true", help="Do not switch CARLA to synchronous mode")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--view", choices=["chase", "hood", "dashboard"], default="chase",
                        help="What to SHOW in the window (default: chase = third-person like manual_control). "
                             "The model always reads from the front camera regardless of view.")
    parser.add_argument("--autopilot-fallback", action="store_true", help="Use CARLA autopilot if model cannot load")
    args = parser.parse_args()

    model_path = os.path.abspath(args.model)
    if not os.path.isfile(model_path):
        print("ERROR: Model file not found:", model_path)
        print("Put your model.h5 in this folder or pass --model <path>.")
        return 2

    print("=" * 72)
    print("CARLA + YOUR MODEL (Nvidia behavioral cloning)")
    print("Model:", model_path)
    print("Connecting to CARLA at %s:%d ..." % (args.host, args.port))

    model = None
    backend = None
    try:
        model, backend = load_steering_model(model_path)
        print("Model loaded successfully using backend:", backend)
    except Exception as e:
        print("")
        print(str(e))
        print("")
        if args.autopilot_fallback:
            print("Falling back to CARLA autopilot because --autopilot-fallback was set.")
        else:
            print("Install a small dependency and rerun (recommended, ~2.6 MB):")
            print("  %s -m pip install h5py==2.10.0" % sys.executable)
            print("Or run with --autopilot-fallback to verify the CARLA side first.")
            return 1

    random.seed(42)
    pygame.init()
    pygame.font.init()
    display = pygame.display.set_mode((args.width, args.height), pygame.HWSURFACE | pygame.DOUBLEBUF)
    pygame.display.set_caption("CARLA - My model.h5 drive")
    font = pygame.font.Font(pygame.font.get_default_font(), 20)
    clock = pygame.time.Clock()

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)
    world = client.get_world()
    if args.town:
        cur = world.get_map().name
        wanted = args.town
        if not (cur.lower() == wanted.lower() or cur.lower().endswith("/" + wanted.lower())):
            print("Loading town %s..." % wanted)
            world = client.load_world(wanted)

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

    vehicle = None
    model_camera = None      # front camera used ONLY for model input
    view_camera = None       # camera shown in the pygame window
    model_latest = {"frame": None, "rgb": None}
    view_latest = {"frame": None, "rgb": None}

    try:
        vehicle = world.spawn_actor(vehicle_bp, spawn_point)
        if model is None:
            vehicle.set_autopilot(True)
            print("Vehicle spawned with CARLA AUTOPILOT (fallback mode).")
        else:
            print("Vehicle spawned. Driving with YOUR model.")

        # --- Model input camera (always front/hood view, feeds the neural net) ---
        model_cam_bp = blueprint_library.find("sensor.camera.rgb")
        model_cam_bp.set_attribute("image_size_x", str(args.width))
        model_cam_bp.set_attribute("image_size_y", str(args.height))
        model_cam_bp.set_attribute("fov", "100")
        model_cam_transform = carla.Transform(carla.Location(x=1.6, z=1.7))
        model_camera = world.spawn_actor(model_cam_bp, model_cam_transform, attach_to=vehicle)

        def on_model_image(image):
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = array.reshape((image.height, image.width, 4))
            rgb = array[:, :, :3][:, :, ::-1].copy()
            model_latest["frame"] = image.frame
            model_latest["rgb"] = rgb

        model_camera.listen(on_model_image)

        # --- Display camera (what YOU see) ---
        view_cam_bp = blueprint_library.find("sensor.camera.rgb")
        view_cam_bp.set_attribute("image_size_x", str(args.width))
        view_cam_bp.set_attribute("image_size_y", str(args.height))
        view_cam_bp.set_attribute("fov", "90")
        if args.view == "chase":
            # Third-person chase cam (same feel as manual_control.py)
            view_transform = carla.Transform(carla.Location(x=-5.5, z=2.8), carla.Rotation(pitch=-15.0))
            attachment = carla.AttachmentType.SpringArm
        elif args.view == "dashboard":
            view_transform = carla.Transform(carla.Location(x=1.6, z=1.7))
            attachment = carla.AttachmentType.Rigid
        else:  # hood
            view_transform = carla.Transform(carla.Location(x=1.6, z=1.7))
            attachment = carla.AttachmentType.Rigid

        view_camera = world.spawn_actor(view_cam_bp, view_transform, attach_to=vehicle, attachment_type=attachment)

        def on_view_image(image):
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            array = array.reshape((image.height, image.width, 4))
            rgb = array[:, :, :3][:, :, ::-1].copy()
            view_latest["frame"] = image.frame
            view_latest["rgb"] = rgb

        view_camera.listen(on_view_image)

        # Warm up a few ticks so camera/physics settle
        for _ in range(10):
            if args.no_sync:
                world.wait_for_tick()
            else:
                world.tick()

        speed_limit = float(args.max_speed)
        frame_count = 0
        steer_smoothed = 0.0
        t0 = time.time()

        print("")
        print("Running. Press ESC or close the window to quit.")
        print("Tip: if the car drifts off-road, your model was trained on Udacity data, not CARLA visuals.")
        print("")

        running = True
        while running:
            if args.no_sync:
                world.wait_for_tick()
            else:
                world.tick()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYUP and event.key == pygame.K_ESCAPE:
                    running = False

            view_rgb = view_latest["rgb"]
            model_rgb = model_latest["rgb"]
            if view_rgb is None or model_rgb is None:
                clock.tick(30)
                continue

            # Draw chase/selected camera view
            surface = pygame.surfarray.make_surface(view_rgb.swapaxes(0, 1))
            display.blit(surface, (0, 0))

            # Speed in km/h
            v = vehicle.get_velocity()
            speed_kmh = 3.6 * math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)

            if model is not None:
                # IMPORTANT: steering comes from the model's FRONT camera, not the chase view
                raw_steer = model.predict_steering(model_rgb)
                raw_steer = float(np.clip(raw_steer * args.steer_gain, -1.0, 1.0))
                # Small smoothing to reduce twitchiness
                steer_smoothed = 0.7 * steer_smoothed + 0.3 * raw_steer

                # Same throttle logic as your drive.py, adapted to km/h
                if speed_kmh > speed_limit:
                    speed_limit = float(args.min_speed)
                else:
                    speed_limit = float(args.max_speed)
                throttle = 1.0 - (steer_smoothed ** 2) - (speed_kmh / max(speed_limit, 1.0)) ** 2
                throttle = float(np.clip(throttle * args.throttle_gain, 0.0, 1.0))
                brake = 0.0
                if throttle < 0.05 and speed_kmh > speed_limit:
                    brake = float(np.clip((speed_kmh - speed_limit) / max(speed_limit, 1.0), 0.0, 0.5))
                    throttle = 0.0

                control = carla.VehicleControl(throttle=throttle, steer=steer_smoothed, brake=brake)
                vehicle.apply_control(control)
            else:
                raw_steer = 0.0
                throttle = 0.0
                brake = 0.0
                control = vehicle.get_control()
                steer_smoothed = control.steer

            frame_count += 1
            fps = frame_count / max(time.time() - t0, 1e-3)
            mode = "YOUR MODEL (%s)" % backend if model is not None else "CARLA AUTOPILOT (fallback)"
            lines = [
                "Mode: %s  |  View: %s" % (mode, args.view),
                "Steer: %+0.3f   Throttle: %0.3f   Brake: %0.3f" % (steer_smoothed, throttle, brake),
                "Speed: %5.1f km/h   Speed limit: %4.1f   FPS: %4.1f" % (speed_kmh, speed_limit, fps),
                "Model uses front camera input; window shows chase view.  ESC to quit",
            ]
            y = 10
            for line in lines:
                surf = font.render(line, True, (255, 255, 255), (0, 0, 0))
                display.blit(surf, (10, y))
                y += 24

            pygame.display.flip()
            clock.tick(30)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        print("\nCleaning up actors...")
        for cam in (model_camera, view_camera):
            try:
                if cam is not None:
                    cam.stop()
            except Exception:
                pass
        for cam in (model_camera, view_camera):
            try:
                if cam is not None:
                    cam.destroy()
            except Exception:
                pass
        try:
            if vehicle is not None:
                vehicle.destroy()
        except Exception:
            pass
        if not args.no_sync:
            try:
                world.apply_settings(original_settings)
                restore_async(world)
            except Exception:
                pass
        pygame.quit()
        print("Done. Actors removed, CARLA settings restored.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
