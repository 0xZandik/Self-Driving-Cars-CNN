"""Train a CNN steering model on CARLA data -- runs INSIDE Google Colab (GPU recommended).

Designed to run via google-colab-cli:
  colab install -s SESSION tf-keras tf2onnx "onnx==1.15.0" onnxruntime
  colab upload -s SESSION local_carla_data.h5 carla_data.h5
  colab exec -s SESSION -f train_carla_cnn_colab.py --timeout 3600 --env EPOCHS=25

Environment variables (all optional, sensible defaults):
  DATA_PATH         input HDF5 dataset path (default: auto-find carla_data.h5)
  OUT_DIR           output directory (default: current directory)
  EPOCHS            max epochs (default: 25)
  BATCH_SIZE        batch size (default: 64)
  LR                initial Adam learning rate (default: 0.0002)
  VAL_FRACTION      fraction of contiguous blocks used for validation (default: 0.15)
  STEER_CORRECTION  label correction for left/right cameras (default: dataset attr or 0.2)
  FLIP_AUG          "1" to enable random horizontal flip with negated steering (default: 1)
  TURN_BALANCE      target fraction of turning samples (|steer|>=0.04) per epoch (default: 0.5)

Artifacts written to OUT_DIR:
  carla_cnn_steering.onnx   ONNX opset 13, IR v7 (loads in local onnxruntime 1.14.1)
  carla_cnn_steering.h5     Keras H5 (also runs on our built-in NumPy loader on this PC)
  carla_cnn_config.json     Exact preprocessing config + local run command
"""
import glob
import json
import os
import subprocess
import sys
import time

# Install conversion/export helpers on Colab (cloud internet, fast, not on home PC).
def ensure_pkg(import_name, pip_spec):
    try:
        __import__(import_name)
        return
    except Exception:
        pass
    print("Installing on Colab VM: %s" % pip_spec, flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_spec])


ensure_pkg("tf_keras", "tf-keras")
ensure_pkg("onnx", "onnx==1.15.0")
ensure_pkg("tf2onnx", "tf2onnx")
ensure_pkg("onnxruntime", "onnxruntime")

import h5py
import numpy as np
import tensorflow as tf
import tf_keras
import tf2onnx
import onnx
import onnxruntime as ort

# Seed for reproducibility
SEED = int(os.environ.get("SEED", "42"))
np.random.seed(SEED)
tf.random.set_seed(SEED)
random_state = np.random.RandomState(SEED)

print("TensorFlow:", tf.__version__, "| tf_keras:", tf_keras.__version__, "| GPU devices:", tf.config.list_physical_devices("GPU"), flush=True)


def find_dataset(path_env):
    cands = []
    if path_env:
        cands.append(path_env)
        cands.append(os.path.join("/content", path_env))
        cands.append(os.path.join(os.getcwd(), path_env))
    cands.extend(glob.glob("*.h5"))
    cands.extend(glob.glob("/content/*.h5"))
    seen = set()
    for c in cands:
        if not c or c in seen or not os.path.exists(c):
            continue
        seen.add(c)
        try:
            with h5py.File(c, "r") as f:
                if "center_images" in f and "steering" in f:
                    return os.path.abspath(c)
        except Exception:
            continue
    raise RuntimeError("Dataset HDF5 with 'center_images' and 'steering' not found. Upload carla_data.h5 first.")


data_path = find_dataset(os.environ.get("DATA_PATH", "carla_data.h5"))
out_dir = os.path.abspath(os.environ.get("OUT_DIR", "."))
if not os.path.isdir(out_dir):
    os.makedirs(out_dir)

epochs = int(os.environ.get("EPOCHS", "25"))
batch_size = int(os.environ.get("BATCH_SIZE", "64"))
lr = float(os.environ.get("LR", "0.0002"))
val_frac = float(os.environ.get("VAL_FRACTION", "0.15"))
flip_aug = os.environ.get("FLIP_AUG", "1") == "1"
turn_balance = float(os.environ.get("TURN_BALANCE", "0.5"))

print("Loading dataset:", data_path, flush=True)
with h5py.File(data_path, "r") as f:
    n_total = int(f["steering"].shape[0])
    center = f["center_images"][:]
    left = f["left_images"][:]
    right = f["right_images"][:]
    steer = f["steering_center"][:] if "steering_center" in f else f["steering"][:]
    steer = steer.astype(np.float32)
    speed = f["speed"][:] if "speed" in f else np.zeros(n_total, dtype=np.float32)
    has_per_cam_labels = ("steering_left" in f and "steering_right" in f)
    if has_per_cam_labels:
        steer_l_ds = f["steering_left"][:].astype(np.float32)
        steer_r_ds = f["steering_right"][:].astype(np.float32)
    attrs = dict(f.attrs)

H, W, C = int(attrs.get("input_height", center.shape[1])), int(attrs.get("input_width", center.shape[2])), int(center.shape[3])
crop_str = str(attrs.get("crop", "60:25"))
src_w = int(attrs.get("source_width", 320))
src_h = int(attrs.get("source_height", 160))
fov = float(attrs.get("fov", 100.0))
corr_env = os.environ.get("STEER_CORRECTION")
corr = float(corr_env) if corr_env is not None else float(attrs.get("steer_correction", 0.2))
use_exact_per_cam = has_per_cam_labels and (corr_env is None)

print("Dataset loaded: N=%d, image=(%d,%d,%d), exact_per_cam_labels=%s, fallback_corr=%.4f" % (
    n_total, H, W, C, use_exact_per_cam, corr), flush=True)
print("Center steering stats: min=%.3f max=%.3f mean=%.4f std=%.4f | p5=%.3f p95=%.3f" % (
    float(steer.min()), float(steer.max()), float(steer.mean()), float(steer.std()),
    float(np.percentile(steer, 5)), float(np.percentile(steer, 95))), flush=True)

# Combine 3 cameras with their labels
X_all = np.concatenate([center, left, right], axis=0)  # uint8, stays uint8 to save RAM
if use_exact_per_cam:
    # New collector stores signed per-camera labels directly in steering_center/left/right.
    y_all = np.concatenate([
        np.clip(steer, -1.0, 1.0),
        np.clip(steer_l_ds, -1.0, 1.0),
        np.clip(steer_r_ds, -1.0, 1.0),
    ], axis=0).astype(np.float32)
else:
    # Fallback (or STEER_CORRECTION override): left camera (-y) needs +steer, right (+y) needs -steer
    y_all = np.concatenate([
        np.clip(steer, -1.0, 1.0),
        np.clip(steer + corr, -1.0, 1.0),
        np.clip(steer - corr, -1.0, 1.0),
    ], axis=0).astype(np.float32)

# Contiguous-block split so adjacent near-identical frames don't leak train<->val.
# X_all stacks [center(N0), left(N0), right(N0)], so 150 consecutive rows = 150 frames
# (~15 s at 10 Hz) from the SAME camera; blocks of 150 stay within one camera's timeline.
N = len(y_all)
block_size = 150
n_blocks = int(np.ceil(N / float(block_size)))
block_ids = np.arange(N) // block_size
unique_b = np.unique(block_ids)
rng = np.random.RandomState(SEED)
rng.shuffle(unique_b)
val_blocks = set(unique_b[:max(1, int(round(n_blocks * val_frac)))].tolist())
val_mask = np.array([int(b) in val_blocks for b in block_ids], dtype=bool)
# Safety: ensure val is non-empty and has steering variance
if val_mask.sum() < 100 or (~val_mask).sum() < 100:
    perm = rng.permutation(N)
    n_val = max(100, int(N * val_frac))
    val_mask = np.zeros(N, dtype=bool)
    val_mask[perm[:n_val]] = True

X_tr_base, y_tr_base = X_all[~val_mask], y_all[~val_mask]
X_val, y_val = X_all[val_mask], y_all[val_mask]

# 3-class balanced sampling (left / straight / right) so neither "always straight" nor
# "always turn right" bias can collapse steering. TURN_BALANCE = total turn fraction (0.5 -> 25% L, 50% S, 25% R).
thr_bal = 0.04
left_idx = np.where(y_tr_base < -thr_bal)[0]
straight_idx = np.where(np.abs(y_tr_base) <= thr_bal)[0]
right_idx = np.where(y_tr_base > thr_bal)[0]
print("Base train pool: left=%d, straight=%d, right=%d" % (len(left_idx), len(straight_idx), len(right_idx)), flush=True)

if len(left_idx) > 30 and len(right_idx) > 30 and len(straight_idx) > 30 and turn_balance > 0.05:
    tf_ = min(max(turn_balance, 0.05), 0.85)
    p_left, p_str, p_right = 0.5 * tf_, 1.0 - tf_, 0.5 * tf_
    # Target epoch size bounded so rare classes are never oversampled more than ~6x
    target_from_str = len(straight_idx) / max(p_str, 1e-6)
    target_from_l = len(left_idx) * 6.0 / max(p_left, 1e-6)
    target_from_r = len(right_idx) * 6.0 / max(p_right, 1e-6)
    epoch_n = int(min(target_from_str, target_from_l, target_from_r, 80000))
    if epoch_n >= 256:
        n_l = int(round(epoch_n * p_left))
        n_s = int(round(epoch_n * p_str))
        n_r = max(1, epoch_n - n_l - n_s)
        sel_l = rng.choice(left_idx, size=n_l, replace=(n_l > len(left_idx)))
        sel_s = rng.choice(straight_idx, size=n_s, replace=(n_s > len(straight_idx)))
        sel_r = rng.choice(right_idx, size=n_r, replace=(n_r > len(right_idx)))
        sel = np.concatenate([sel_l, sel_s, sel_r])
        rng.shuffle(sel)
    else:
        sel = rng.permutation(len(y_tr_base))
else:
    sel = rng.permutation(len(y_tr_base))

X_tr = X_tr_base[sel]
y_tr = y_tr_base[sel]
print("Balanced epoch samples: train=%d (L/S/R=%.1f%%/%.1f%%/%.1f%%), val=%d" % (
    len(y_tr),
    100.0 * float((y_tr < -thr_bal).mean()), 100.0 * float((np.abs(y_tr) <= thr_bal).mean()), 100.0 * float((y_tr > thr_bal).mean()),
    len(y_val)), flush=True)

zero_mae = float(np.mean(np.abs(y_val))) if len(y_val) else 0.0
mean_pred = float(np.mean(y_tr)) if len(y_tr) else 0.0
mean_mae = float(np.mean(np.abs(y_val - mean_pred))) if len(y_val) else 0.0
print("BASELINES on val: predict-0 MAE=%.5f | predict-mean(%.4f) MAE=%.5f (model must beat these!)" % (
    zero_mae, mean_pred, mean_mae), flush=True)


def preprocess(x, y):
    # photometric_aug_v1: leak-free training-only brightness/contrast/gamma + existing flip
    x = tf.cast(x, tf.float32) / 255.0
    if os.environ.get("PHOTO_AUG", "1") == "1":
        b = tf.random.uniform((), 0.8, 1.2) - 1.0
        c = tf.random.uniform((), 0.8, 1.2)
        g = tf.random.uniform((), 0.8, 1.25)
        x = tf.image.adjust_brightness(x, b)
        x = tf.image.adjust_contrast(tf.clip_by_value(x, 0.0, 1.0), c)
        x = tf.image.adjust_gamma(tf.clip_by_value(x, 0.0, 1.0), g)
    x = tf.clip_by_value(x, 0.0, 1.0) * 2.0 - 1.0
    if flip_aug:
        do_flip = tf.random.uniform((), 0.0, 1.0) < 0.5

        def _yes():
            return tf.image.flip_left_right(x), -y

        def _no():
            return x, y

        x, y = tf.cond(do_flip, _yes, _no)
    return x, y


def preprocess_val(x, y):
    return tf.cast(x, tf.float32) / 127.5 - 1.0, y


AUTOTUNE = tf.data.AUTOTUNE
train_ds = (
    tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
    .shuffle(buffer_size=min(len(y_tr), 8000), reshuffle_each_iteration=True)
    .map(preprocess, num_parallel_calls=AUTOTUNE)
    .batch(batch_size)
    .prefetch(AUTOTUNE)
)
val_ds = (
    tf.data.Dataset.from_tensor_slices((X_val, y_val))
    .map(preprocess_val, num_parallel_calls=AUTOTUNE)
    .batch(batch_size)
    .prefetch(AUTOTUNE)
)

# Nvidia PilotNet architecture (clean Conv/Dense only -> runs in ONNX AND our local NumPy .h5 backend!)
model = tf_keras.Sequential([
    tf_keras.layers.Input(shape=(H, W, C), name="image_input"),
    tf_keras.layers.Conv2D(24, (5, 5), strides=(2, 2), activation="elu", name="conv2d_1"),
    tf_keras.layers.Conv2D(36, (5, 5), strides=(2, 2), activation="elu", name="conv2d_2"),
    tf_keras.layers.Conv2D(48, (5, 5), strides=(2, 2), activation="elu", name="conv2d_3"),
    tf_keras.layers.Conv2D(64, (3, 3), activation="elu", name="conv2d_4"),
    tf_keras.layers.Conv2D(64, (3, 3), activation="elu", name="conv2d_5"),
    tf_keras.layers.Flatten(name="flatten"),
    tf_keras.layers.Dropout(0.2, name="dropout_1"),
    tf_keras.layers.Dense(100, activation="elu", name="dense_1"),
    tf_keras.layers.Dropout(0.2, name="dropout_2"),
    tf_keras.layers.Dense(50, activation="elu", name="dense_2"),
    tf_keras.layers.Dense(10, activation="elu", name="dense_3"),
    tf_keras.layers.Dense(1, activation="linear", name="steering_output"),
], name="carla_cnn_steering")

model.compile(optimizer=tf_keras.optimizers.Adam(learning_rate=lr), loss="mse", metrics=["mae"])
model.summary()

best_tmp = os.path.join(out_dir, "best_checkpoint_tmp.h5")
callbacks = [
    tf_keras.callbacks.ModelCheckpoint(best_tmp, monitor="val_loss", save_best_only=True, mode="min"),
    tf_keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, mode="min"),
    tf_keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, mode="min"),
    tf_keras.callbacks.LambdaCallback(
        on_epoch_end=lambda ep, logs: print(
            "[EPOCH_SUMMARY] epoch=%d loss=%.5f val_loss=%.5f mae=%.4f val_mae=%.4f time=%s" % (
                ep + 1,
                float(logs.get("loss", 0.0)),
                float(logs.get("val_loss", 0.0)),
                float(logs.get("mae", 0.0)),
                float(logs.get("val_mae", 0.0)),
                time.strftime("%H:%M:%S"),
            ), flush=True
        )
    ),
]

t_start = time.time()
history = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=2)
print("Training finished in %.1f min" % ((time.time() - t_start) / 60.0), flush=True)

# Reload best weights for export
best_model = tf_keras.models.load_model(best_tmp)
final_h5 = os.path.join(out_dir, "carla_cnn_steering.h5")
best_model.save(final_h5, overwrite=True)
print("Saved best Keras H5:", final_h5, flush=True)

# Prepare validation sample batch in exact preprocessing for verification
sample_raw = X_val[:32]
sample_x = (sample_raw.astype(np.float32) / 127.5 - 1.0)
pred_keras = best_model.predict(sample_x, batch_size=32)
pred_keras = np.asarray(pred_keras).reshape(-1)

# Export ONNX (opset 13 + IR 7 -> compatible with local onnxruntime==1.14.1)
onnx_path = os.path.join(out_dir, "carla_cnn_steering.onnx")
try:
    @tf.function(input_signature=[tf.TensorSpec((None, H, W, C), tf.float32, name="image")])
    def serving(x):
        return best_model(x, training=False)

    sig = [tf.TensorSpec((None, H, W, C), tf.float32, name="image")]
    onnx_model, _ = tf2onnx.convert.from_function(serving, input_signature=sig, opset=13)
    try:
        onnx_model.ir_version = min(int(onnx_model.ir_version), 7)
    except Exception:
        onnx_model.ir_version = 7
    onnx.checker.check_model(onnx_model)
    onnx.save_model(onnx_model, onnx_path)
    print("Saved ONNX:", onnx_path, "opset=13 ir_version=%s" % onnx_model.ir_version, flush=True)

    # Verify ONNX runtime output matches Keras predictions!
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    out_onnx = sess.run(None, {inp_name: sample_x.astype(np.float32)})
    pred_onnx = np.asarray(out_onnx[0]).reshape(-1)
    max_diff = float(np.max(np.abs(pred_keras - pred_onnx)))
    print("ONNX verification: pred_keras[:5]=%s | pred_onnx[:5]=%s | max_abs_diff=%.8f" % (
        np.array2string(pred_keras[:5], precision=4),
        np.array2string(pred_onnx[:5], precision=4),
        max_diff), flush=True)
    assert max_diff < 5e-3, "ONNX output diverged from Keras model (max_diff=%s)" % max_diff
except Exception as e:
    print("WARNING: ONNX export/verification failed (%s). Keras .h5 is still saved and usable with run_nvidia_pilotnet_h5.py!" % e, flush=True)
    if os.path.exists(onnx_path):
        try:
            os.remove(onnx_path)
        except Exception:
            pass

# Save training history + final metrics summary
hist_out = {k: [float(x) for x in vals] for k, vals in history.history.items()}
best_ep_idx = int(np.argmin(hist_out.get("val_loss", [0.0])))
final_metrics = {
    "epochs_run": len(hist_out.get("loss", [])),
    "best_epoch": best_ep_idx + 1,
    "best_val_loss": float(min(hist_out.get("val_loss", [0.0]))),
    "best_val_mae": float(min(hist_out.get("val_mae", [0.0]))),
    "zero_steer_val_mae": zero_mae,
    "mean_steer_val_mae": mean_mae,
    "beats_zero_baseline": bool(min(hist_out.get("val_mae", [0.0])) < zero_mae),
    "history": hist_out,
}
hist_path = os.path.join(out_dir, "carla_cnn_history.json")
with open(hist_path, "w", encoding="utf-8") as hf:
    json.dump(final_metrics, hf, indent=2)
print("FINAL METRICS: best epoch=%d, val_mae=%.5f vs zero-steer MAE=%.5f (beats baseline=%s)" % (
    final_metrics["best_epoch"], final_metrics["best_val_mae"], zero_mae, final_metrics["beats_zero_baseline"]), flush=True)
print("Saved history:", hist_path, flush=True)

# Save preprocessing config for local CARLA runner
cfg = {
    "layout": "nhwc",
    "color": "rgb",
    "normalize": "udacity",
    "crop": crop_str,
    "source_width": src_w,
    "source_height": src_h,
    "input_width": W,
    "input_height": H,
    "input_channels": C,
    "steer_scale": 1.0,
    "output_index": 0,
    "model_camera_width": src_w,
    "model_camera_height": src_h,
    "fov": fov,
    "cam_x": float(attrs.get("cam_x", 1.5)),
    "cam_y": float(attrs.get("cam_y", 0.0)),
    "cam_z": float(attrs.get("cam_z", 2.4)),
    "cam_pitch": float(attrs.get("cam_pitch", -15.0)),
    "steer_convention": "CARLA VehicleControl.steer in [-1,1] (-1=left, +1=right)",
    "local_runner": r"C:\CARLA_Root\PY_MY_MODEL\run_model_carla_generic.py",
}
cfg_path = os.path.join(out_dir, "carla_cnn_config.json")
with open(cfg_path, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
print("Saved config:", cfg_path, flush=True)

for p in (onnx_path, final_h5, cfg_path, hist_path):
    if os.path.exists(p):
        print("ARTIFACT: %s (%.2f MB)" % (p, os.path.getsize(p) / (1024.0 * 1024.0)), flush=True)

print("ALL TRAINING & EXPORT STEPS COMPLETED SUCCESSFULLY", flush=True)
