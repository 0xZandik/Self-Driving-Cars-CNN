# Run YOUR model in CARLA (steering by YOUR model, NOT CARLA autopilot)

## NEW: Train your own CNN on CARLA data using Google Colab GPU (from this PC)

Everything heavy (dataset download/decode/H5 build, TensorFlow, `tf-keras`, `tf2onnx`, `onnx` export, GPU training) runs **on a Google Colab VM** driven by pasting cells into your own browser (no `google-colab-cli` needed for Phase A–C). This PC only runs the tiny exported `.onnx` model in `run_my_model.py` with `onnxruntime==1.14.1` (already installed on Python 3.7) plus a ~3.5 MB model bundle download.

### Files in this pipeline

| File / Folder | Purpose |
|---|---|
| `collect_carla_data.py` | Collects 3-camera training data from **local CARLA 0.9.8** using a **Pure Pursuit** teacher on turn-rich `GlobalRoutePlanner` routes + smooth speed controller (never zeroes steering while braking). Spawns its own NPC traffic, uses a **green-wave** traffic-light policy by default (only ego's approaching lane lights held green and restored right after passing), balances left/straight/right labels, teleports on collisions or getting stuck, and restores CARLA settings & deletes all spawned actors on exit. |
| `train_carla_cnn_colab.py` | Runs **inside Google Colab**. Trains a PilotNet CNN on `carla_data.h5` using exact 3-camera labels (`steering_center`/`left`/`right`), 3-class (left/straight/right) balanced sampling + horizontal-flip augmentation, saves best checkpoint, exports `.onnx` (opset 13, IR ≤ 7), verifies ONNX vs Keras outputs (`max_abs_diff < 5e-3`), and writes `carla_cnn_config.json`. |
| `run_colab_training.py` | Windows orchestrator (run with `C:\Users\YourUserName\.colab-cli-venv\Scripts\python.exe`). Handles login check, VM creation/stop, package install on Colab, chunked parallel dataset upload (16 MiB parts to stay under HTTP body limits), training execution, artifact download, and local `--dry-run` verification. |
| `colab_step3_online_dataset.py` | Standalone Step 3 Colab cell: downloads training data **directly onto the Colab VM** (`DATA_SOURCE = "udacity"` from public S3 or `"mini_carla"` from HuggingFace) and writes `/content/carla_data.h5`, so you need zero PC download/upload. Paste into a code cell in any open notebook. |
| `colab_inspect_online_shard.py` | Standalone pilot-inspection Colab cell: downloads just **1 parquet shard (~480 MB)** of `immanuelpeter/carla-autopilot-images` directly onto the Colab VM (CPU only, 0 MB on PC), reports schema/camera/FOV/steer-distribution/steer-sign stats plus 3 inline preview panels (`/content/pilot_1..3.jpg`), then deletes the shard. Never touches `carla_data.h5` or Step 2 settings. |
| `capstone.ipynb` | Self-contained Colab web notebook (Steps 1–7) with online dataset fetching built into Step 3 (`DATA_SOURCE` in Step 2), plus an optional standalone **Pilot Check** cell appended at the bottom (cells 15–16) for inspecting an online dataset shard before training. |
| `dataset\` | Default output folder for `carla_data.h5`, `carla_data_meta.json`, and `carla_data_preview_center.png`. |
| `models\` | Default folder for downloaded `carla_cnn_steering.onnx`, `carla_cnn_steering.h5`, `carla_cnn_config.json`, `carla_cnn_history.json`, and `HOW_TO_RUN_TRAINED_MODEL.txt`. |

### Easy double-click workflow (`BAT\` folder)

For local Windows batch file execution (`1_Start_CARLA.bat`, `11_Run_Trained_CNN_Model.bat`, etc.), see the dedicated **[BAT/README.md](../BAT/README.md)** runbook.

### Copy-paste PowerShell commands

```powershell
# 0. Start CARLA server (if not running)
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY\start_carla.py"

# 1. One-time Google login (tick ALL permission checkboxes on Google's page, then paste code from Google page)
& "C:\Users\YourUserName\.colab-cli-venv\Scripts\colab.exe" logout
& "C:\Users\YourUserName\.colab-cli-venv\Scripts\colab.exe" sessions

# 2. Collect CARLA data (default 20,000 timestamps; use --overwrite for a fresh file, or omit to append)
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\collect_carla_data.py" --frames 20000 --npc 10 --overwrite

# 3. Train on Colab GPU and download + verify locally
& "C:\Users\YourUserName\.colab-cli-venv\Scripts\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_colab_training.py" --epochs 25 --gpu T4

# 4. Run the trained model in CARLA (ONNX, model steering — not autopilot)
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_model_carla_generic.py" --model "C:\CARLA_Root\PY_MY_MODEL\models\carla_cnn_steering.onnx" --backend onnx --no-sync
```

### Watch `run_my_model.py` (live visual demo of your trained CNN)

`run_my_model.py` drives `models\carla_cnn_steering.onnx` (autopilot OFF) using `carla_cnn_config.json` preprocessing (`RGB`, crop `68:19`, `320x192` sensor, FOV `90`) and shows:
- **CARLA server window:** spectator camera automatically follows behind your car.
- **Viewer window (`CARLA - run_my_model.py`):** third-person chase view + top-right inset of the exact CNN camera image + live HUD (speed, steer/throttle/brake, steering bar, lane offset, collisions, auto-reset reason).
- Defaults come from local Town03 tests of the `mini_carla` model: `--steer-scale 3.0` (raw model steering is very gentle; `1.0` barely turns) and `--spawn-index 12` (spawn `50` hits a wall quickly). Auto-reset after crash/off-road/stuck is ON so the demo keeps driving; it resets automatically to tested good spawns.

**Keys (click the viewer window first):** `ESC` quit & clean up · `R` next spawn now · `SPACE` toggle auto-reset · `+` / `-` change `steer_scale` by `0.25` · `Up` / `Down` change target speed by `±3 km/h`. Closing the console window also cleans up the car and restores CARLA weather/settings.

```powershell
# 0. Start visible CARLA window on Town03 (if not already running; Low quality saves RAM)
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY\start_carla.py" --map Town03 --quality Low

# 1. Run with recommended demo defaults (steer-scale 3.0, spawn 12, auto-reset on)
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" -B "C:\CARLA_Root\PY_MY_MODEL\run_my_model.py"

# Raw model output without steering boost (scale 1.0, straight-line strength visible, turns weak)
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" -B "C:\CARLA_Root\PY_MY_MODEL\run_my_model.py" --steer-scale 1.0

# Exact 11_Run_Trained_CNN_Model.bat controller (async, 10-30 km/h hysteresis + 0.7/0.3 smoothing)
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" -B "C:\CARLA_Root\PY_MY_MODEL\run_my_model.py" --control bat11 --steer-scale 1.0 --spawn-index 50

# No auto-reset (see raw unassisted survival from a chosen spawn)
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" -B "C:\CARLA_Root\PY_MY_MODEL\run_my_model.py" --no-auto-reset --spawn-index 75
```

### Collector details (`collect_carla_data.py`)

- **Teacher:** Pure Pursuit steering geometry (`delta = atan(wheelbase * 2*y_local / L^2)`, normalized by vehicle's real `max_steer_angle` and `wheelbase` from physics control) on `GlobalRoutePlanner` routes (2.0 m hop resolution). Tracks lane center with ~2 cm median lateral error.
- **Speed control:** Targets `--target-speed` (default 25 km/h), slows smoothly for lead vehicles ahead (`desired_gap = 4 + 0.8 * speed_ms`) and brakes to stop at red lights; never forces steering to zero.
- **Traffic lights (`--traffic-lights`):** Default **`wave`** turns only ego's upcoming lane lights (+ adjacent same-direction lanes within 6 m, same yaw ±25°) green while ego approaches, and restores their original timers/state as soon as ego passes them (or after a short timeout). Cross-traffic keeps normal cycles, so junctions don't get 4-way-green crashes and ego doesn't sit 40+ s at CARLA 0.9.8 red phases. Use `--traffic-lights normal` (or `--no-green-lights`) for untouched light cycles (red-stop ticks are skipped from recording anyway), or `--traffic-lights all` (or `--green-lights`) to hold all lights green (restored on exit).
- **3-camera labels:** Saves `steering_center`, `steering_left` (`center + corr`), `steering_right` (`center - corr`) explicitly in the HDF5 so the trainer uses exact per-camera labels (plus `steering` = center alias for compatibility).
- **Recording rate & balance:** Records at `--record-hz` (default 10 Hz sim time) and skips frames slower than `--min-record-speed` (default 3 km/h) and most straight frames (`--straight-keep-prob`, default `0.2`). Validated 120 s run produced **35.9% left / 35.7% straight / 28.4% right** labels. On Colab, `TURN_BALANCE` (default 0.5) further balances each epoch to 25% left / 50% straight / 25% right.
- **Anti-stuck / diversity:** Prefers turn-dense routes (scores turn density across 10 candidate destinations) and re-plans every `--route-max-seconds` (default 90 s). Teleports to a fresh spawn (≥40 m away and ≥6 m clear of every NPC) if stuck for `--stuck-seconds` (default 12 s; intentional red-light stops reset the stuck timer), off-road, after a collision (collision sensor with 3 s cooldown), or after `--teleport-interval` (default 300 s). Settling frames after teleport are discarded so no post-teleport jumps pollute labels.
- **Disk size & exit:** Measured ~58.5 KB per timestamp (all 3 cameras, gzip-4) → 20,000 timestamps ≈ **1.12 GB** on disk. Scripts exit via Windows `TerminateProcess` after cleanup + stdout flush so libcarla's `DllMain` detach handler can never hang the console.
- **Data format:** `center_images`/`left_images`/`right_images` = uint8 `(N, H, W, 3)` **already cropped & resized to 200x66 RGB** with gzip level-4 compression. Ready for fast Colab loading (`f['center_images'][:]`) with zero image decoding needed.

### Self-contained Colab web notebook (`capstone.ipynb`)

`PY_MY_MODEL\capstone.ipynb` is a ready-to-run Colab notebook for people who prefer running cells in the browser at `https://colab.research.google.com/` instead of `10_Train_Model_On_Colab.bat` (does **not** require `colab` CLI OAuth login). It installs packages on the Colab VM, obtains `carla_data.h5` via `DATA_SOURCE` (`'udacity'` or `'mini_carla'` download **directly to the Colab VM** using zero PC internet/upload; `'upload'` from Windows PC; `'drive'` from Google Drive), writes and runs the exact `train_carla_cnn_colab.py` code in a clean subprocess, plots loss/MAE curves and ONNX sample predictions, and downloads `carla_cnn_model_bundle.zip` (`.onnx` + `.h5` + `carla_cnn_config.json` + `carla_cnn_history.json` + `README_LOCAL_RUN.txt`) to extract into `PY_MY_MODEL\models\`.

`PY_MY_MODEL\colab_step3_online_dataset.py` is the standalone Step 3 cell body — paste it into any single Colab code cell (for example in an already-open notebook whose Step 3 is stuck at file upload) to fetch the online dataset directly onto the Colab VM. Set `DATA_SOURCE` at the top of that pasted cell (`"udacity"` = 317.7 MB Udacity 3-cam S3 zip; `"mini_carla"` = CARLA `vehicle_town*` from HuggingFace `kamwoh/mini-carla-192x320`, configured by `MINI_CARLA_TOWNS`). Large downloads use `curl --http1.1` with HTTP `Range` resume (`-C -`) and up to 15 automatic retries: if HuggingFace's CDN drops a connection mid-file, partial `.part` bytes are **kept and resumed** (never restarted from zero), and exact byte size + `.npy`/`.npz` headers are verified before `carla_data.h5` is written. `capstone.ipynb` Step 5 also checks `dataset_source` so it refuses to train on a stale `carla_data.h5` left over from a different source.

### Preprocessing & label contract (must match everywhere — and it does!)
| Stage | Exact operation |
|---|---|
| Sensor | RGB camera `fov=100` at `x=1.6, y=0, z=1.7` (sides at `y=±0.8`), native sensor size `320x160` |
| Pre-crop | Already `320x160` from sensor (runner/crop code handles resizing if sensor is larger) |
| Crop | Rows `[60 : 160-25]` = `[60:135]` (removes sky and hood) |
| Model input | Resize to `200x66`, 3 channels RGB |
| Stored in H5 | `uint8` values `0..255`, RGB |
| Trainer input norm | `x / 127.5 - 1.0` (in `tf.data` pipeline, outside the saved model) |
| Runner norm | `"color": "rgb"`, `"normalize": "udacity"` (`x/127.5 - 1.0`), auto-read from `carla_cnn_config.json` |
| Labels | CARLA `VehicleControl.steer` in `[-1, 1]` (`-1` = left, `+1` = right); `steer_scale = 1.0` |
| Model layers | Only `Input`, `Conv2D`, `Flatten`, `Dropout`, `Dense` (ELU / linear) — so it runs in **ONNX** and in our pure **NumPy `.h5` backend** without TensorFlow! |

`run_colab_training.py` also passes `--config <models>\carla_cnn_config.json` when running local `--dry-run` checks after download.

---

## Running existing models (original bridge & generic runners)

This folder also contains your pre-existing Udacity-trained models and bridges:
- `model.h5` — your trained Nvidia-style behavioral cloning model (copied from `D:\bachelor final year\capstone\Capstone_project\carml\carml\model.h5`)
- `run_my_model_carla.py` — CARLA bridge script that drives using **your model's steering predictions**

## What this does
`run_my_model_carla.py`:
1. Connects to a running CARLA 0.9.8 server (`127.0.0.1:2000`)
2. Spawns a Tesla Model 3 + two RGB cameras in CARLA
3. **Front camera (hidden input):** feeds frames to your model using the **same preprocessing as training** (`utils.py`: resize to 320x160 -> crop sky/hood -> resize 200x66 -> RGB2YUV -> normalize `x/127.5 - 1.0`)
4. Runs `model.h5` to predict **steering**
5. Computes throttle/brake (same idea as your Udacity `drive.py`) and applies control to the CARLA vehicle
6. **Chase camera (window view):** shows the car driving through the world in third-person (like `manual_control.py`), with a HUD (steer/throttle/brake/speed/FPS). Press **ESC** or close window to quit (cleans up actors).

This is **your model** driving. It does **not** use CARLA `BasicAgent`/`RoamingAgent` and does **not** use `vehicle.set_autopilot(True)`.

## Important note (domain gap)
Your model was trained on **Udacity simulator** images, not CARLA images. The bridge/preprocessing is correct, but CARLA roads/textures/lighting look different, so the car may drift or leave the lane. That is expected for a direct transfer. You can tune `--steer-gain` / `--max-speed` / spawn point, but best results come from training/fine-tuning on CARLA data.

## Run (PowerShell)

### 0. Start CARLA first (if not already running)
If CARLA is not running yet, start it and wait until Town03 is ready:

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY\start_carla.py"
```

### 1. Run your model in CARLA (recommended command)
CARLA is already running on your PC in many cases — this is the command to paste (shows a **third-person chase view** like `manual_control.py`, while your model still drives from the front camera):

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_my_model_carla.py"
```

**If NPC traffic is already running** (for example you started it with `2_Spawn_Traffic.bat` / `start_everything_one_click.py`), add `--no-sync` so this script does NOT switch the shared world into synchronous mode (sync mode would freeze NPC traffic):

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_my_model_carla.py" --no-sync
```

Want the old front-camera dashboard view instead of chase view? Add `--view dashboard` (or `--view hood`):

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_my_model_carla.py" --no-sync --view dashboard
```

## Useful options
```powershell
# slower / more stable
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_my_model_carla.py" --no-sync --max-speed 20

# stronger/weaker steering response
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_my_model_carla.py" --no-sync --steer-gain 1.5

# different spawn point
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_my_model_carla.py" --no-sync --spawn-index 100

# change camera view (chase = third-person default, dashboard/hood = front camera view)
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_my_model_carla.py" --no-sync --view chase

# use CARLA autopilot only as a fallback sanity check (NOT your model)
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_my_model_carla.py" --no-sync --autopilot-fallback
```

## Generic runner (for different models/architectures)

I also added `run_model_carla_generic.py` — a more flexible runner so you can swap models without editing code.

**What it supports now (on this PC, no TensorFlow/PyTorch install needed):**
- Keras `.h5` sequential steering CNNs (Nvidia/PilotNet-style: Conv2D/Convolution2D + Flatten + Dense, 1 steering output) via built-in `numpy+h5py` backend.
- Auto-detects input size from `.h5` `model_config` when available.
- Auto-loads preprocessing config JSON: if `--config` is not given, it looks next to the model for `carla_cnn_config.json` or `<model_stem>_config.json`. Values in that JSON apply unless overridden by an explicit CLI flag.
- Configurable preprocessing (`--crop`, `--color`, `--normalize`, `--source-width/height`, `--input-*`), model camera resolution (`--model-camera-width/height`), `--fov`, channel layout (`--layout nhwc|nchw`), and output selection (`--output-index`, `--steer-scale`).
- Optional backends (auto-used if installed): `keras`/TensorFlow, `onnxruntime` (**installed** on Python 3.7), `torchscript`.
- `--dry-run` to test model loading/inference without connecting to CARLA.

**Honest limitation:** there is no single Python script that can execute *literally every* architecture/format without the matching runtime. This script is "generic" in interface/configuration; for unsupported formats/architectures, install the matching runtime (or export to ONNX/TorchScript) and use `--backend`.

Run (with NPC traffic already running, use `--no-sync`):
```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_model_carla_generic.py" --no-sync --model "C:\CARLA_Root\PY_MY_MODEL\model.h5"
```

Test a model without CARLA (dry run):
```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_model_carla_generic.py" --dry-run --model "C:\CARLA_Root\PY_MY_MODEL\model.h5"
```

Example for a different preprocessing/output setup:
```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_model_carla_generic.py" --no-sync --model "D:\path\other_model.h5" --color rgb --normalize zero_one --crop none --steer-scale 1.0
```

## Per-model scripts (easy to use)

In `PY_MY_MODEL\`:
- `run_nvidia_pilotnet_h5.py` — Nvidia/PilotNet-style `.h5` (works now, NumPy+h5py backend).
- `run_keras_h5_model.py` — any `.h5` that needs Keras/TensorFlow runtime.
- `run_onnx_model.py` — `.onnx` model (needs `onnxruntime`).
- `run_torchscript_model.py` — TorchScript `.pt/.ts` model (needs `torch`).
- `run_auto_model.py` — auto-picks backend.
- `run_model_carla_generic.py` — the underlying configurable runner.

Examples:
```powershell
# Nvidia .h5 (your current models)
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_nvidia_pilotnet_h5.py" --no-sync --model "C:\CARLA_Root\PY_MY_MODEL\models\nvidia_self_model.h5"

# Auto-detect
& "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_auto_model.py" --dry-run --model "C:\CARLA_Root\PY_MY_MODEL\models\nvidia_carml_model.h5"
```

## What I installed (small/local-friendly)
- `onnxruntime==1.14.1` (installed in Python 3.7) — enables ONNX models.
- `h5py` was already installed earlier.

## What is NOT installed (and why)
- **TensorFlow / PyTorch** are very large downloads (hundreds of MB to GB) and Python 3.7 wheel availability is limited/fragile on modern Windows setups.
- On this PC you already have local venvs with ML packages at:
  - `D:\bachelor final year\capstone\Capstone_project\Deep\Deep\deepenv` (has `tensorflow-2.7.0`, `torch-1.10.0`, `keras-2.7.0`, but it expects Python 3.8 at `C:\Users\lazypuppet\...` so it cannot run on this machine as-is)
  - `D:\bachelor final year\capstone\self\self\self` (tensorflow present, also Python 3.8-bound)
- Practical options for “run any architecture” without huge downloads:
  1. Install **Python 3.8 (64-bit)** (small installer) so those existing local envs can be used, OR
  2. Export models to **ONNX** / **TorchScript** and run via `run_onnx_model.py` / `run_torchscript_model.py` (ONNX runtime is already installed).

## Dependency note
- Uses Python 3.7 + `numpy` + `pygame` + `carla` (already set up).
- Loads `.h5` models using `h5py`. If missing: `python -m pip install h5py==2.10.0`
- No TensorFlow/Keras required for supported Nvidia-style `.h5` models (NumPy forward pass). If Keras/TensorFlow is installed, `--backend keras`/auto can use it.
- No OpenCV required (resize/crop/color conversion implemented with NumPy).
---

## Multi-source CARLA H5 + Photometric Augmentation pipeline (CPU Colab build -> T4 train -> CARLA 0.9.8)

This workflow builds **one combined `/content/carla_data.h5` (~18,000 training images = 6,000 per camera array)** from **three real CARLA datasets** (1/3 each), with exact camera-view alignment, verified steering signs and training-only photometric augmentation. **All dataset downloads, video/JPEG/HDF5 decoding, alignment and verification happen on the Google Colab VM** — your PC downloads nothing except the small final model bundle (`carla_cnn_model_bundle.zip`).

### Files

| File | Purpose |
|---|---|
| `colab_build_seg_carla_h5.py` | Builder v2.2 module (`MARKER = "multi_source_carla_builder_v2_2"`). Builds, verifies and copies `carla_data.h5` + `carla_data_build_info.json` to `/content/drive/MyDrive/`. Pure ASCII, tested on Python 3.7.9 (offline HTTP Range + exact-slab tile-assembly integration tests with exact pixel equality against disk + full 18,000-image mock build). |
| `phaseA_build_cell.py` | Paste-ready Phase A single cell = full builder v2.2 source with explicit `_phaseA_preflight()` (prints Python/h5py versions and `get_chunk_info_by_coord` availability, checks strict + relaxed short-route `pack_route_chunks` tick guard / `pos` disjointness and exact-slab byte-merge / tile assembly, and **mounts Google Drive immediately at the start** on Colab so the Google sign-in prompt appears in the first minute rather than after a build) + `main_colab()` in `try/except`. Pure ASCII, tested on Python 3.7.9. Paste into ONE **new** Colab code cell at the very bottom (leave cells 16–19 untouched) on a **CPU** runtime and run. |
| `colab_enable_photometric_aug.py` | Run on the **T4** runtime **after Step 4** (which writes `/content/train_carla_cnn_colab.py`) and **before Step 5**. Idempotently adds brightness/contrast/gamma training augmentation (`photometric_aug_v1`) and `cam_x/cam_y/cam_z/cam_pitch` into `cfg` (so `carla_cnn_config.json` exports the camera pose). Already patched into local `train_carla_cnn_colab.py` and `capstone.ipynb` cell 8, so this cell is a safe no-op if they match. |
| `capstone.ipynb` (Steps 2–7) | Train with `DATA_SOURCE = "drive"`, `DRIVE_H5_PATH = "/content/drive/MyDrive/carla_data.h5"`, `STEER_CORRECTION = None`. |
| `run_my_model.py` | Local live CARLA 0.9.8 driver (autopilot OFF). Auto-loads `cam_x/cam_y/cam_z/cam_pitch` from `models/carla_cnn_config.json` (trained pose `x=1.5, y=0.0, z=2.4, pitch=-15`, `fov=90`, `crop="35:20"`, `color="rgb"`). |

### The three sources (initial weights `[0.35, 0.325, 0.325]` -> default quotas `[42, 39, 39]` chunks = `[6300, 5850, 5850]` images; v2.1 caps each source at ~80% of its verified candidate pool so pixel verification keeps backups, and redistributes in multiples of 3 summing to 120 chunks = 18,000 images)

1. **Source 1 — `nightmare-nectarine/segmentation-carla-driving`** (CARLA 0.9.14, Town01/02)
   - 20 Hz (`tick_dt = 0.05 s`), `288x200` true RGB, HFOV `90°`, camera pitch `-15°` (canonical view -> byte-identical `to_model_input_batch`, no warp).
   - Labels: `controls[:,1]` = true steer (`-1` left, `+1` right), `measurements[:,0]` = speed km/h. Chunker bridges 10–20 tick unrecorded noise windows by tick id without merging teleports. `hlc` sign check is advisory-only.
   - **Exact-slab HTTP Range reader (v2.2)**: for each 89-row HDF5 slab touched by the requested rows, `ds.id.get_chunk_info_by_coord` (main thread only, h5py 3.x) gives the exact byte offset/size of every uncompressed `(89,25,36,1)` tile; those intervals are merged only across gaps `<= 8 KiB` and split into `<= 2 MiB` pieces fetched by 16 parallel `http_range_get` workers (never touching h5py's global `phil` lock), then assembled directly in numpy. A 12-slab per-adapter RAM cache is reused across chunks of the same episode (0 bytes re-fetched for cached slabs), and tight `row_span` candidates are preferred at selection time to minimize slab count. This replaces v2.1's `ParallelRangeFile` 1 MiB block rounding + 2 MiB gap merging, cutting Source 1 traffic from ~72–110 MiB/sequence to ~30–60 MB per 150-frame chunk (0 MB on slab hits) and eliminating slow h5py on-HTTP demand reads. Metadata for up to 64 episodes is fetched by 8 parallel workers (`ParallelRangeFile` with 8 MiB header warm), then multi-pass overlap-safe chunk selection runs pass 1 at `target_dt_s = 0.10` and relax passes 1-4 at native `target_dt_s = 0.05` over remaining unused row positions (`orig_idx` remap -> `pos` always indexes original episode rows), targeting `>= max(210, quota*4)` candidates. If exact-slab reads fail (e.g. old h5py or HTTP errors), the reader falls back to the legacy cached-block / local parallel `curl` path.
2. **Source 2 — `kamwoh/mini-carla-192x320-v3`** (`train/vehicle_town03` ONLY — never pedestrian/freecam)
   - CARLA 0.9.16, Town03, `fixed_delta_seconds = 0.05`, `320x192` MP4, `fov = 90°`, camera pitch read from `pose[:,3]`.
   - Labels from `vehicle.get_control()` (`actions[:,1]` = steer) and ego velocity (`hypot(vx,vy)*3.6` km/h).
   - **Metadata-first selection:** chunking runs on the 13.5 MB `.npz` only (prefers `ClearNoon`/`CloudyNoon`/`WetNoon`, non-night fallback); MP4s (~4.6 MB each) are downloaded on Colab **only for chosen sequences**, decoded via `ffmpeg` pipe, warped to canonical view, and brightness-gated.
3. **Source 3 — `autonomousvision/PDM_Lite_Carla_LB2`** (`Town03/data/*.zip` expert)
   - 4 Hz saved frames (`carla_fps=20`, `data_save_freq=5` -> `tick_dt = 0.25 s`), `1024x512` RGB, `fov = 110°`, camera pitch `0°`.
   - Uses `rgb/XXXX.jpg` **only** (never `rgb_augmented/`, which has unlabelled random camera shifts). `measurements/XXXX.json.gz` `steer` + `speed` (`m/s * 3.6` -> km/h, cross-checked against `pos_global` displacement over real `dt`).
   - Pure-Python HTTP Range ZIP64 reader (`RemoteZip`) with `Content-Range`/`206` checks, ZIP64 EOCD + `0x0001` extra-field member offsets, parallel central-directory fetch, `PK\x03\x04` header checks, uncompressed-size and CRC32 verification. `read_members` isolates failed HTTP spans and retries unfetchable members individually (up to 3 attempts), omitting only permanently failed members so one CDN hiccup never aborts a batch or falsely marks routes dark. Route brightness checks run in batches of 32 routes; routes whose sample bytes all failed to download keep `sample_brightness = None` and are retried on a later pass. Warps with exact pinhole rotation homography to canonical view (`fov=110, pitch=0` -> `fov=90, pitch=-15`: rows `10:46` 100% valid; only ~12 bottom rows filled with neutral `127`).
   - **v2.1 short-route-aware multi-pass chunk packing (`pack_route_chunks`)**: PDM-Lite routes average ~113 saved frames (many ~150-200 rows) and contain red-light stops — v2 required `>=150` rows with `speed >= min_speed` and found `0` candidates on 290 Town03 routes. v2.1:
     - Pre-filters routes to `n_common >= CHUNK_LEN` (`150` measurement+rgb stem pairs) **before** downloading JSONs, shuffles then packs **longest routes first**, and parses each JSON frame fault-tolerantly (`steer` finite and `|steer|<=1`, `speed` finite, GPS/m/s unit cross-check).
     - Pass 1 uses strict `min_moving_frac=0.70` window gates (`mean_spd >= min_mean_speed_kmh`, `moving_frac >= min_moving_frac`, `good_step_frac = mean(diff(tick)<=3)`, `dt_eff <= max_mean_dt_s`) and also tries `rstride=2` (2-frame stride -> `j-i` gives `dt ~ 0.5 s` flow pairs) when `len(allowed) >= 299`. Relaxed passes (`min_moving_frac = 0.55, 0.45, 0.30`) do **not** drop slow rows before slicing windows, so red-light stops stay inside 150-position windows without breaking tick spacing.
     - Every chunk has `CHUNK_LEN=150` strictly ascending unique `pos` positions indexing `stems`. Cross-pass separation enforces **both** tick guard (`forbidden = ticks_guard_forbidden(prev_ticks, guard_ticks)`) **and** explicit row-position disjointness (`chosen_pos` -> `forbidden_pos`, never mutated inputs). Candidate abort floor lowered `< 45` -> `< 18` (`compute_source_quotas` gives `<18` pool quota `0` and redistributes surplus to Sources 1 and 2).
     - Scans Town03 primary zips first (up to `MAX_SRC3_ROUTES_SCAN = 4500` long routes, `MAX_SRC3_SCAN_SECONDS = 2400 s` deadline). If pool `< max(quota_target+6, 45)`, opens `SRC3_FALLBACK_ZIPS` (20 zips in `Town05` `NoScenario`, `Town12` `InterurbanAdvancedActorFlow`/`InterurbanActorFlow`/`HighwayExit`/`HighwayCutIn`, `Town04`/`Town05`/`Town13` `VehicleTurningRoute`, etc. — all from the **same PDM-Lite repo** and verified on Hugging Face; up to `SRC3_MAX_ROUTES_PER_FALLBACK_ZIP = 300` longest routes/zip, labels `pdm_lite_multi_town` when fallback used).

### Canonical view, alignment & anti-leak guarantees

- **Canonical target:** `288x200`, `fov = 90°` (`f = 144`, `cx = 144`, `cy = 100`), pitch `-15°` (horizon at row `61.42`) -> `crop = "35:20"` -> `66x200` RGB (`to_model_input_batch` exact indices).
- Non-canonical cameras are aligned with the exact pinhole rotation homography `H = K_t @ R(p_s - p_t) @ K_s^-1` and bilinear sampling. Pixels outside a wider-FOV source's field of view are filled with neutral `127` (~`0.0` after `/127.5 - 1`). Rows `10:46` are 100% covered by all three sources and are used for the optical-flow steering-sign check.
- **Hard per-source flow gate:** each source separately must pass `corr(steer, dx) < -0.10` with `>= 20` pairs (left steer `< 0` moves scene right `dx > 0`, via subpixel FFT phase correlation). Pair separation uses real per-chunk timestamps `chunk_times_s` (`target_sep_s = 0.5 s`, picks the frame closest to `0.5 s` within `[0.35, 1.8]*target_sep_s`) so red-light stops and non-uniform frame spacing do not bias optical flow. Build aborts rather than writing a 2-source or mis-signed H5.
- **Leak-free splitting:** chunks are 150 rows (`chunk_len = 150` = trainer `block_size = 150`); positions are strictly disjoint per sequence; buckets hold independent true `(image, steer)` labels (`steering_center/left/right` with `STEER_CORRECTION = None` -> `use_exact_per_cam = True`); each block prefers its own sequence and **adjacent blocks never share a sequence**, giving near-zero train/val overlap.
- **Photometric augmentation (`# photometric_aug_v1`)** (train `preprocess` only; `preprocess_val` unchanged):
  - `x` mapped to `[0,1]`, brightness `b in [-0.2, +0.2]`, contrast `c in [0.8, 1.2]`, gamma `g in [0.8, 1.25]` applied and clipped inside `[0,1]`, then mapped back to `[-1,1]` (`x*2 - 1`, matching `x/127.5 - 1` for uint8).
  - Existing horizontal flip (with `y -> -y`) unchanged. Enabled by default (`PHOTO_AUG=1` env; set `PHOTO_AUG=0` to disable).
  - Model has no preprocessing layers -> exported ONNX/H5 are unchanged in structure.

### Step-by-step run instructions (browser + PowerShell)

#### Phase A — Build `carla_data.h5` on a CPU Colab runtime (~30–50 min on v2.2, depending on HF CDN / fallback zips)

All downloads, decoding, homography warping, flow checks and H5 writing happen on the **Colab VM** (0 dataset MB downloaded on your PC).

1. Open your online `capstone.ipynb`.
2. Menu **Runtime -> Change runtime type -> CPU -> Save**, then **Runtime -> Connect** (reconnect if needed).
3. Add a **new empty code cell** at the very bottom of the notebook (below cell index 19 — it becomes index 20). **Never overwrite cells 16, 17, 18 or 19** (cell 18 is the failed v2 run and cell 19 is the interrupted v2.1 run, both kept for reference).
4. In Windows PowerShell, copy the paste-ready Phase A cell (`phaseA_build_cell.py`) to your clipboard:

   ```powershell
   Get-Content -Raw "C:\CARLA_Root\PY_MY_MODEL\phaseA_build_cell.py" | Set-Clipboard
   ```

5. Click inside the new empty Colab cell, paste (`Ctrl+V`), then press **Ctrl+Enter** to run and **Ctrl+S immediately** (then **Ctrl+S every ~5 min** so saved checkpoints keep the cell output). The cell is pure ASCII; `_phaseA_preflight()` runs in `< 3 s` plus the one-time Google Drive sign-in popup (prints `h5py` version, `get_chunk_info_by_coord` availability, strict + short-route relaxed packing checks and mounts Drive so no auth prompt blocks the end of the build), then `main_colab()` runs inside `try/except` (prints full traceback and re-raises on failure).
6. What runs (watch the first lines to confirm `MARKER = multi_source_carla_builder_v2_2` and `[pre-flight] v2.2 exact HDF5 slab merge + tile assembly OK`):
   - `detect_source_mode()` runs a live smoke test on Source 1 `episode_0.hdf5`: parallel metadata read + chunk-index prefetch, then 20 rows of `rgb` (`(20, 200, 288, 3)` `uint8`, must finish `< 60 s` and have mean RGB `5..250`), printing effective MiB/s. If HTTP Range is too slow/fails it automatically switches to local parallel `curl` mode on `/content` — let it choose, do not interrupt.
   - Source 1 metadata scan (up to 64 episodes, 8 parallel workers, head warm + `get_chunk_info_by_coord` chunk prefetch) -> Source 2 `vehicle_town03` NPZ metadata scan -> Source 3 `RemoteZip` scan over Town03 zips (and `SRC3_FALLBACK_ZIPS` towns only if Town03 pool `< target`).
   - Per-source verification (`window=24` candidates fetched, brightness/speed/stability gates, then `visual_steer_sign_check` with `chunk_times_s` on 400 pairs in rows `10:46`). If any source fails its quota or `corr_steer_vs_dx < -0.10` flow gate, the build aborts with diagnostics and **does not** write a bad H5.
   - Assembles `center/left/right_images` of shape `(6000, 66, 200, 3)` (`steering*` datasets of length `6000`, 120 blocks of 150 rows, initial quotas `[42, 39, 39]` adjusted by the 80%-pool-cap redistribution rule), runs `verify_written_h5` (train/val block-hash overlap `= 0`, adjacent blocks never share a sequence) and writes gzipped HDF5 atomically (`/content/carla_data.h5`).
   - Copies to Google Drive (`/content/drive/MyDrive/carla_data.h5` via `.part` + atomic rename, byte-size equality check and HDF5 reopen check) plus `/content/drive/MyDrive/carla_data_build_info.json`. Drive was already mounted and signed in during `_phaseA_preflight()` at the very start (and `COPY_TO_DRIVE` uses it again at the end).
7. Wait for `================ BUILD COMPLETE (X.X min) ================`, then press **Ctrl+S** one final time. Keep the H5 on Google Drive — Phase B reads it straight from Drive (`DRIVE_H5_PATH = "/content/drive/MyDrive/carla_data.h5"`).

#### Phase B — Train on a T4 GPU runtime

1. **Runtime -> Change runtime type -> T4 GPU -> Save**, then **Runtime -> Connect** (reconnect if needed).
2. In **Step 2** cell set (or paste this tiny override cell and run it right before Step 3, then use original Step 3 onward — recommended is editing Step 2 directly):

   ```python
   DATA_SOURCE = "drive"
   DRIVE_H5_PATH = "/content/drive/MyDrive/carla_data.h5"
   FORCE_REUPLOAD = False
   STEER_CORRECTION = None
   EPOCHS = 25
   SAVE_MODELS_TO_DRIVE = True   # optional: also backs up models to MyDrive/carla_models
   ```

   (`USE_GOOGLE_DRIVE` legacy flag does not override `DATA_SOURCE`.)
3. Run **Step 1 -> Step 2 -> Step 3 -> Step 4** in order. Step 3 (cell 6) mounts Drive (complete Google sign-in if asked on the new T4 runtime), copies `Drive/carla_data.h5` to `/content/carla_data.h5` and checks schema (`steering.shape[0] = N = 6000`, `center/left/right_images` all `(6000, 66, 200, 3)`; prints `Timestamps (N) : 6000 -> 18000 training images (3 camera datasets)`). With `STEER_CORRECTION = None`, trainer uses exact per-camera labels (`steering_center/left/right`, `use_exact_per_cam=True`); internally `X_all` has `18,000` rows split into `120` leak-free blocks of `150` (`SEED=42`, `VAL_FRACTION=0.15` -> `18` val blocks).
4. In a **new code cell between Step 4 and Step 5**, paste and run the photometric patcher (guarantees `photometric_aug_v1` + `cam_*` even if you run an older online Step 4):

   ```powershell
   Get-Content -Raw "C:\CARLA_Root\PY_MY_MODEL\colab_enable_photometric_aug.py" | Set-Clipboard
   ```

   Or if your online Step 4 already wrote the updated trainer, this prints `already patched (no-op)` — safe either way.
5. Run **Step 5 -> Step 6 -> Step 7** (`EPOCHS = 25`). Check in Step 6 that `val_MAE` beats both `Predict-0` and `Predict-mean` baselines. Step 7 downloads `carla_cnn_model_bundle.zip` to your PC `Downloads` folder (small file — a few MB).

#### Phase C — Install & run locally in CARLA 0.9.8 (PowerShell one-liners)

1. Back up current `models\carla_cnn_*` (mini_carla model) before overwriting:

   ```powershell
   $m = "C:\CARLA_Root\PY_MY_MODEL\models"; $b = Join-Path $m "backup_multi_source"; New-Item -ItemType Directory -Force -Path $b | Out-Null; Copy-Item "$m\carla_cnn_*" $b -Force
   ```

2. Extract new bundle into `models\` (assuming zip downloaded to `Downloads`):

   ```powershell
   Expand-Archive -Path "$env:USERPROFILE\Downloads\carla_cnn_model_bundle.zip" -DestinationPath "C:\CARLA_Root\PY_MY_MODEL\models" -Force
   ```

3. Verify exported camera pose and steer labels in `models\carla_cnn_config.json` (expect `cam_x: 1.5`, `cam_y: 0.0`, `cam_z: 2.4`, `cam_pitch: -15.0`, `fov: 90.0`, `crop: "35:20"`, `color: "rgb"`):

   ```powershell
   Get-Content -Raw "C:\CARLA_Root\PY_MY_MODEL\models\carla_cnn_config.json"
   ```

4. Dry-run inference (no CARLA needed; checks ONNX backend and input shape `66x200`):

   ```powershell
   & "C:\Users\YourUserName\AppData\Local\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_my_model.py" --dry-run
   ```

5. Start CARLA 0.9.8 (`autopilot` is never enabled by `run_my_model.py`):

   ```powershell
   & "C:\CARLA_Root\BAT\1_Start_CARLA.bat"
   ```

   (Or directly: `& "D:\bachelor final year\capstone\CARLA_0.9.8\WindowsNoEditor\CarlaUE4.exe"`.)

6. Live drive with `run_my_model.py` (camera pose auto-loads from config JSON; steering gain `--steer-scale` defaults to `3.0`, adjust live with `+` / `-`):

   ```powershell
   & "C:\Users\YourUserName\AppData\Local\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_my_model.py" --weather ClearNoon --target-speed 25 --steer-scale 3.0
   ```

   - Synchronous mode option (if no `2_Spawn_Traffic.bat` running):

     ```powershell
     & "C:\Users\YourUserName\AppData\Local\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_my_model.py" --sync --weather ClearNoon --target-speed 25 --steer-scale 3.0
     ```

   - Live keys: `+` / `=` increase steering gain by `0.25`, `-` decreases by `0.25`, `ESC` closes cleanly and destroys actors.

### Expected domain-gap notes (CARLA 0.9.14 / 0.9.16 / LB2 -> CARLA 0.9.8)

- Training images come from CARLA 0.9.14 (Source 1), 0.9.16 (Source 2) and LB2 / newer CARLA (Source 3), tested in **CARLA 0.9.8**. Visual appearance, road textures and vehicle dynamics differ slightly across versions -> expect a modest domain gap. Mixing three towns/sim versions plus photometric augmentation + flip is intended to improve robustness over a single-source model.
- Camera intrinsics/extrinsics for live testing are matched exactly through `carla_cnn_config.json` (`cam_x=1.5, cam_y=0, cam_z=2.4, cam_pitch=-15, fov=90, crop=35:20`). `run_my_model.py` reads these automatically unless overridden by `--cam-x/--cam-y/--cam-z/--cam-pitch/--fov/--crop`.
- PDM-Lite (`fov=110`, `pitch=0`) leaves a small neutral-127 gray band (~12 bottom rows, `54:66`) near the bottom of the `66` crop rows after warping to the narrower canonical FOV (overall valid fraction ~0.818); Source 2 after warp covers ~96.5% of rows `10:46`. All three sources share the 100%-covered rows `10:46` used by the steering-sign optical-flow check, and photometric augmentation + flip help bridge the cross-version domain gap.


## 📊 Results & Visualizations

Here is a visual overview of the multi-source dataset fusion and live CARLA closed-loop driving simulation:

### 1. CARLA Live Simulation Demo
![CARLA Simulation Demo](docs/screenshots/carla_simulation_demo.png)

### 2. Dataset Sample Frame & Camera Preprocessing
![Dataset Sample](docs/screenshots/dataset_sample.png)
