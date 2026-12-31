# Paste this entire file into ONE Colab code cell (for example as a new Step 3 cell).
# It fetches the dataset DIRECTLY onto the Colab VM -> 0 MB downloaded on your PC, 0 MB uploaded from your PC!
#
# Choose DATA_SOURCE below (defaults to "udacity" if Step 2 did not set DATA_SOURCE):
#   "udacity"    -> NVIDIA/Udacity 3-camera dataset (317.7 MB download on Colab, ~10-20 s).
#                   8,036 timestamps x 3 cameras (center/left/right, 320x160 JPEG) + real steering labels.
#                   Exact NVIDIA PilotNet crop 60:25 -> 200x66 RGB. Same steer sign as CARLA (-1=left, +1=right).
#                   Note: images come from Udacity's simulator, not CARLA (domain shift when driving in CARLA).
#   "mini_carla" -> Real CARLA simulator frames from HuggingFace kamwoh/mini-carla-192x320 (2.11 GiB per town on Colab).
#                   Driven by CARLA Traffic Manager; labels are actual VehicleControl.steer (-1=left, +1=right).
#                   Town01-07 / Town10HD exist; FOV 90, 320x192 -> crop 68:19 -> 200x66 RGB.
#                   Camera FOV/crop/height are saved into HDF5 attrs so carla_cnn_config.json matches locally.
#                   Single front camera: left/right datasets mirror center with identical labels.
#   "upload"     -> Classic file-picker upload of carla_data.h5 from your Windows PC (same as original Step 3).
#   "drive"      -> Read carla_data.h5 from your mounted Google Drive (DRIVE_H5_PATH from Step 2).

DATA_SOURCE = globals().get("DATA_SOURCE", "udacity")  # "udacity" | "mini_carla" | "upload" | "drive"

# Online-source settings (safe defaults if this cell is run standalone without Step 2)
UDACITY_ZIP_URL = "https://d17h27t6h515a5.cloudfront.net/topher/2016/December/584f6edd_data/data.zip"
UDACITY_SIDE_CORR = float(globals().get("UDACITY_SIDE_CORR", 0.2))  # side-cam steering offset for Udacity cameras

MINI_CARLA_TOWNS = globals().get("MINI_CARLA_TOWNS", ["town01", "town03"])  # towns to download on Colab
MINI_CARLA_BASE_URL = "https://huggingface.co/datasets/kamwoh/mini-carla-192x320/resolve/main"
MINI_CARLA_MIN_SPEED_KMH = float(globals().get("MINI_CARLA_MIN_SPEED_KMH", 5.0))  # skip stopped-at-light frames
MINI_CARLA_STRIDE = int(globals().get("MINI_CARLA_STRIDE", 2))  # 20 Hz source -> stride 2 = 10 Hz

import os, csv, glob, shutil, time, zipfile, subprocess, urllib.request, http.client
import numpy as np
import h5py

WORK_DIR = globals().get("ONLINE_WORK_DIR", "/content")
os.makedirs(WORK_DIR, exist_ok=True)
DATA_PATH = globals().get("DATA_PATH", os.path.join(WORK_DIR, "carla_data.h5"))
FORCE_REUPLOAD = bool(globals().get("FORCE_REUPLOAD", False))
DRIVE_H5_PATH = globals().get("DRIVE_H5_PATH", "/content/drive/MyDrive/carla_data.h5")


def _py_resume_download(url, tmp, expected_size=None):
    """Resumable urllib fallback (used only if curl binary is missing). Appends via HTTP Range."""
    have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
    if expected_size and have > expected_size:
        os.remove(tmp)
        have = 0
    headers = {"User-Agent": "Mozilla/5.0"}
    if have > 0:
        headers["Range"] = "bytes=%d-" % have
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
        code = getattr(resp, "status", resp.getcode())
        mode = "ab" if (have > 0 and code == 206) else "wb"
        if mode == "wb":
            have = 0
        with resp:
            with open(tmp, mode) as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    have += len(chunk)
                    if expected_size and have >= expected_size:
                        break
    except (OSError, http.client.HTTPException) as e:
        partial = getattr(e, "partial", None) or getattr(getattr(e, "reason", None), "partial", None)
        if partial:
            with open(tmp, "ab") as out:
                out.write(partial)
        # Partial file on disk stays intact; outer retry loop resumes from its size


def _dl(url, dst, min_bytes=1, expected_size=None, verify_fn=None, max_attempts=15):
    """Download with HTTP/1.1 + resume (-C -). Never wipes partial .part progress on network drops."""
    def _ok(p):
        if not os.path.exists(p):
            return False
        sz = os.path.getsize(p)
        if sz < min_bytes:
            return False
        if expected_size is not None and sz != expected_size:
            return False
        if verify_fn is not None:
            try:
                return bool(verify_fn(p))
            except Exception:
                return False
        return True

    if (not FORCE_REUPLOAD) and _ok(dst):
        print("Using already-downloaded file on VM: %s (%.1f MB)" % (dst, os.path.getsize(dst) / 1048576.0), flush=True)
        return dst

    tmp = dst + ".part"
    print("Downloading directly to Colab VM (resumable, HTTP/1.1):\n  %s\n  -> %s" % (url, dst), flush=True)

    for attempt in range(1, max_attempts + 1):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if expected_size and have > expected_size:
            os.remove(tmp)
            have = 0
        if expected_size and have == expected_size and _ok(tmp):
            os.replace(tmp, dst)
            print("  Complete from existing partial data: %.1f MB" % (os.path.getsize(dst) / 1048576.0), flush=True)
            return dst

        if expected_size:
            print("Attempt %d/%d: already have %.1f / %.1f MB on disk (resuming)..." % (
                attempt, max_attempts, have / 1048576.0, expected_size / 1048576.0), flush=True)
        else:
            print("Attempt %d/%d: already have %.1f MB on disk (resuming)..." % (
                attempt, max_attempts, have / 1048576.0), flush=True)

        rc = None
        try:
            rc = subprocess.call([
                "curl", "-fL", "--http1.1", "-s",
                "--connect-timeout", "30",
                "--speed-limit", "51200", "--speed-time", "45",
                "-C", "-",
                "-o", tmp, url,
            ])
        except FileNotFoundError:
            _py_resume_download(url, tmp, expected_size)
            rc = 0
        except Exception as e:
            print("  Downloader exception (%s) -- partial progress kept." % e, flush=True)
            rc = -1

        if rc == 0 or (rc == 33 and have > 0):  # rc 33 == HTTP 416 (server range already satisfied)
            if _ok(tmp):
                os.replace(tmp, dst)
                print("  Done: %.1f MB" % (os.path.getsize(dst) / 1048576.0), flush=True)
                return dst
            sz = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            if expected_size is not None and 0 < sz < expected_size:
                # Partial prefix only (e.g. CDN edge closed stream cleanly before full size) -> KEEP and resume next attempt
                print("  Stream ended early at %.1f / %.1f MB (curl exit %s) -- partial data KEPT, resuming next attempt..." % (
                    sz / 1048576.0, expected_size / 1048576.0, rc), flush=True)
            else:
                # Full size but failed content check (or server doesn't do ranges) -> corrupt bytes, restart clean
                print("  Transfer ended but file failed verification (size=%d bytes); discarding bad .part and restarting clean." % sz, flush=True)
                if os.path.exists(tmp):
                    os.remove(tmp)
                time.sleep(min(2 * attempt, 12))
        else:
            new_have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            print("  Connection dropped/incomplete (curl exit %s) at %.1f MB -- partial data KEPT, retrying in a few seconds..." % (
                rc, new_have / 1048576.0), flush=True)
            time.sleep(min(2 * attempt, 12))

    raise RuntimeError("Failed to download complete valid file after %d attempts: %s" % (max_attempts, url))


def _verify_npz_ok(p):
    with np.load(p, allow_pickle=False) as z:
        a = z["actions"]
        v = z["velocity"]
        return a.ndim == 2 and a.shape[0] > 0 and v.shape[0] == a.shape[0]


def _make_npy_verifier(expected_n_frames, h, w, c=3):
    expected_bytes = expected_n_frames * h * w * c + 128  # 128-byte .npy v1.0 header

    def _verify(p):
        if os.path.getsize(p) != expected_bytes:
            return False
        arr = np.load(p, mmap_mode="r")
        return tuple(arr.shape) == (expected_n_frames, h, w, c)

    return _verify, expected_bytes


def _resize_rgb(image_rgb, width, height):
    # Exact same nearest-neighbor resize used by collect_carla_data.py and run_model_carla_generic.py
    src_h, src_w = image_rgb.shape[:2]
    if src_h == height and src_w == width:
        return image_rgb
    ys = ((np.arange(height) + 0.5) * (src_h / float(height)) - 0.5).astype(np.int32)
    xs = ((np.arange(width) + 0.5) * (src_w / float(width)) - 0.5).astype(np.int32)
    ys = np.clip(ys, 0, src_h - 1)
    xs = np.clip(xs, 0, src_w - 1)
    return image_rgb[ys[:, None], xs[None, :], :]


def _to_model_input(rgb, src_w, src_h, crop_str, in_w=200, in_h=66):
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.shape[1] != src_w or rgb.shape[0] != src_h:
        rgb = _resize_rgb(rgb, src_w, src_h)
    if crop_str and crop_str.lower() != "none":
        top, bottom = [int(x) for x in crop_str.split(":")]
        end = rgb.shape[0] - bottom if bottom > 0 else rgb.shape[0]
        rgb = rgb[top:end, :, :]
    if rgb.shape[1] != in_w or rgb.shape[0] != in_h:
        rgb = _resize_rgb(rgb, in_w, in_h)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def _load_rgb(path):
    try:
        from PIL import Image
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except ImportError:
        import cv2
        bgr = cv2.imread(path)
        if bgr is None:
            raise RuntimeError("Could not decode image: %s" % path)
        return bgr[:, :, ::-1].copy()


def _write_h5(path, center, left, right, sc, sl, sr, speed, attrs):
    tmp_path = path + ".building"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    print("Writing HDF5 with gzip compression: %s ..." % path, flush=True)
    with h5py.File(tmp_path, "w") as f:
        for name, arr in (("center_images", center), ("left_images", left), ("right_images", right)):
            f.create_dataset(name, data=np.asarray(arr, dtype=np.uint8), dtype="uint8",
                             compression="gzip", compression_opts=4)
        for name, arr in (("steering_center", sc), ("steering_left", sl), ("steering_right", sr),
                          ("steering", sc), ("speed", speed)):
            f.create_dataset(name, data=np.asarray(arr, dtype=np.float32))
        for k, v in attrs.items():
            f.attrs[k] = v
    os.replace(tmp_path, path)
    print("HDF5 written: %s (%.1f MB)" % (path, os.path.getsize(path) / 1048576.0), flush=True)


def is_valid_carla_h5(path):
    try:
        with h5py.File(path, "r") as f:
            return ("center_images" in f and "left_images" in f and "right_images" in f and "steering" in f)
    except Exception:
        return False


def _build_udacity_h5(out_path):
    zip_path = os.path.join(WORK_DIR, "udacity_data.zip")
    extract_dir = os.path.join(WORK_DIR, "udacity_extracted")
    csvs = [] if FORCE_REUPLOAD else glob.glob(os.path.join(extract_dir, "**", "driving_log.csv"), recursive=True)
    if not csvs:
        if FORCE_REUPLOAD and os.path.exists(extract_dir):
            shutil.rmtree(extract_dir)
        _dl(UDACITY_ZIP_URL, zip_path, min_bytes=100000000)
        if not zipfile.is_zipfile(zip_path):
            raise RuntimeError("Downloaded Udacity file is not a valid zip.")
        os.makedirs(extract_dir, exist_ok=True)
        print("Extracting Udacity zip on Colab VM...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        csvs = glob.glob(os.path.join(extract_dir, "**", "driving_log.csv"), recursive=True)
        if not csvs:
            raise FileNotFoundError("driving_log.csv not found inside Udacity zip.")

    base_dir = os.path.dirname(csvs[0])
    print("Udacity base folder:", base_dir)
    rows = []
    with open(os.path.join(base_dir, "driving_log.csv"), "r", newline="", encoding="utf-8-sig") as cf:
        for raw in csv.DictReader(cf):
            r = {}
            for k, v in raw.items():
                if k is not None:
                    r[k.strip().lower()] = (v or "").strip()
            if "steering" not in r:
                continue
            try:
                st = float(r["steering"])
                sp = float(r.get("speed", "0") or 0.0)
            except ValueError:
                continue
            c_rel = r.get("center", "")
            if not c_rel:
                continue
            l_rel = r.get("left") or c_rel
            r_rel = r.get("right") or c_rel
            rows.append((c_rel, l_rel, r_rel, st, sp * 1.60934))  # Udacity speed is mph -> store km/h

    def _resolve(rel):
        rel_clean = rel.replace("\\", "/").strip()
        p1 = os.path.join(base_dir, rel_clean)
        if os.path.exists(p1):
            return p1
        bn = os.path.basename(rel_clean)
        for sub in ("IMG", "img", "."):
            p2 = os.path.join(base_dir, sub, bn)
            if os.path.exists(p2):
                return p2
        raise FileNotFoundError("Missing image for CSV entry '%s' under %s" % (rel, base_dir))

    n_src = len(rows)
    print("Udacity CSV timestamps: %d (building 3-camera arrays at 200x66 RGB)" % n_src, flush=True)
    if n_src < 200:
        raise RuntimeError("Too few valid Udacity CSV rows: %d" % n_src)

    center = np.empty((n_src, 66, 200, 3), dtype=np.uint8)
    left = np.empty((n_src, 66, 200, 3), dtype=np.uint8)
    right = np.empty((n_src, 66, 200, 3), dtype=np.uint8)
    sc = np.empty(n_src, dtype=np.float32)
    sl = np.empty(n_src, dtype=np.float32)
    sr = np.empty(n_src, dtype=np.float32)
    spd = np.empty(n_src, dtype=np.float32)

    for i, (c_rel, l_rel, r_rel, st, sp_kmh) in enumerate(rows):
        center[i] = _to_model_input(_load_rgb(_resolve(c_rel)), 320, 160, "60:25")
        left[i] = _to_model_input(_load_rgb(_resolve(l_rel)), 320, 160, "60:25")
        right[i] = _to_model_input(_load_rgb(_resolve(r_rel)), 320, 160, "60:25")
        sc[i] = np.clip(st, -1.0, 1.0)
        sl[i] = np.clip(st + UDACITY_SIDE_CORR, -1.0, 1.0)
        sr[i] = np.clip(st - UDACITY_SIDE_CORR, -1.0, 1.0)
        spd[i] = sp_kmh
        if (i + 1) % 1000 == 0 or i + 1 == n_src:
            print("  Converted %d / %d timestamps..." % (i + 1, n_src), flush=True)

    attrs = {
        "input_height": 66, "input_width": 200, "input_channels": 3,
        "source_width": 320, "source_height": 160, "crop": "60:25", "fov": 100.0,
        "color": "rgb", "normalize": "udacity", "layout": "nhwc", "steer_scale": 1.0,
        "steer_correction": float(UDACITY_SIDE_CORR), "dataset_source": "udacity_s3",
    }
    _write_h5(out_path, center, left, right, sc, sl, sr, spd, attrs)


def _build_mini_carla_h5(out_path):
    towns = [str(t).strip().lower().replace("vehicle_", "") for t in MINI_CARLA_TOWNS]
    towns = [t for t in towns if t]
    if not towns:
        raise ValueError("MINI_CARLA_TOWNS must list at least one town, e.g. ['town01', 'town03']")

    stride = max(1, int(MINI_CARLA_STRIDE))
    min_v = float(MINI_CARLA_MIN_SPEED_KMH)
    all_c, all_s, all_sp = [], [], []

    for tw in towns:
        stem = "vehicle_" + tw
        npz_path = os.path.join(WORK_DIR, stem + ".npz")
        npy_path = os.path.join(WORK_DIR, stem + "_frames.npy")
        npy_verify, npy_bytes = _make_npy_verifier(12000, 192, 320, 3)
        _dl(MINI_CARLA_BASE_URL + "/" + stem + ".npz", npz_path, min_bytes=1000, verify_fn=_verify_npz_ok)
        _dl(MINI_CARLA_BASE_URL + "/" + stem + "_frames.npy", npy_path, min_bytes=npy_bytes,
            expected_size=npy_bytes, verify_fn=npy_verify)

        with np.load(npz_path, allow_pickle=False) as z:
            actions = np.asarray(z["actions"], dtype=np.float32)
            vel = np.asarray(z["velocity"], dtype=np.float32)
        n_frames = int(actions.shape[0])
        speed_kmh = 3.6 * np.sqrt(np.sum(vel[:, :2] ** 2, axis=1))
        steer = np.clip(actions[:, 1], -1.0, 1.0)

        idxs = np.arange(0, n_frames, stride, dtype=np.int64)
        idxs = idxs[speed_kmh[idxs] >= min_v]
        if len(idxs) == 0:
            raise RuntimeError("No moving frames left for %s (lower MINI_CARLA_MIN_SPEED_KMH)." % tw)
        print("%s: %d raw frames -> %d moving timestamps (stride=%d, speed>=%.1f km/h)" % (
            stem, n_frames, len(idxs), stride, min_v), flush=True)

        mmap_arr = np.load(npy_path, mmap_mode="r")
        if mmap_arr.shape != (n_frames, 192, 320, 3):
            raise RuntimeError("Unexpected frame array shape %r in %s (expected (%d,192,320,3))" % (mmap_arr.shape, npy_path, n_frames))
        part_c = np.empty((len(idxs), 66, 200, 3), dtype=np.uint8)
        chunk = 256
        for start in range(0, len(idxs), chunk):
            bi = idxs[start:start + chunk]
            batch = mmap_arr[bi[0]:bi[-1] + 1]  # contiguous disk read -> plain ndarray slice
            off = int(bi[0])
            for j in range(len(bi)):
                part_c[start + j] = _to_model_input(batch[int(bi[j]) - off], 320, 192, "68:19")
            done = min(start + chunk, len(idxs))
            if (start // chunk) % 4 == 0 or done == len(idxs):
                print("  %s converted %d / %d ..." % (tw, done, len(idxs)), flush=True)
        del mmap_arr

        all_c.append(part_c)
        all_s.append(steer[idxs].astype(np.float32))
        all_sp.append(speed_kmh[idxs].astype(np.float32))

    center = np.concatenate(all_c, axis=0)
    steer_all = np.concatenate(all_s, axis=0)
    speed_all = np.concatenate(all_sp, axis=0)
    # mini-carla has one front camera; mirror into left/right slots with identical labels so trainer runs unchanged.
    left = center
    right = center

    attrs = {
        "input_height": 66, "input_width": 200, "input_channels": 3,
        "source_width": 320, "source_height": 192, "crop": "68:19", "fov": 90.0,
        "color": "rgb", "normalize": "udacity", "layout": "nhwc", "steer_scale": 1.0,
        "dataset_source": "mini_carla_single_cam",
    }
    _write_h5(out_path, center, left, right, steer_all, steer_all, steer_all, speed_all, attrs)
    print("NOTE: mini-carla is single-camera, so left/right mirror center. carla_cnn_config.json will use FOV=90, 320x192, crop 68:19.")
    print("      Validation MAE is slightly optimistic with mirrored cameras -- check real driving in local CARLA.")


# ---------------- Main source selector ----------------
if DATA_SOURCE == "udacity":
    print("=== Fetching Udacity/NVIDIA 3-camera dataset ONLINE on Colab VM (0 PC internet) ===", flush=True)
    _build_udacity_h5(DATA_PATH)

elif DATA_SOURCE == "mini_carla":
    print("=== Fetching CARLA mini-carla dataset ONLINE from HuggingFace on Colab VM (0 PC internet) ===", flush=True)
    _build_mini_carla_h5(DATA_PATH)

elif DATA_SOURCE == "drive":
    from google.colab import drive
    drive.mount("/content/drive")
    if not os.path.exists(DRIVE_H5_PATH):
        raise FileNotFoundError("Not found in Google Drive: %s (set DRIVE_H5_PATH to your file)" % DRIVE_H5_PATH)
    if os.path.abspath(DRIVE_H5_PATH) != os.path.abspath(DATA_PATH):
        print("Copying from Google Drive to fast local VM disk %s ..." % DATA_PATH, flush=True)
        shutil.copyfile(DRIVE_H5_PATH, DATA_PATH)

elif DATA_SOURCE == "upload":
    if (not FORCE_REUPLOAD) and os.path.exists(DATA_PATH) and is_valid_carla_h5(DATA_PATH):
        print("Using dataset already present on VM:", DATA_PATH)
        print("(Set FORCE_REUPLOAD = True to upload a different file.)")
    else:
        from google.colab import files
        print("Select your carla_data.h5 from your Windows PC:")
        uploaded = files.upload()
        chosen = None
        for name in uploaded:
            candidates = [os.path.join(WORK_DIR, name), os.path.join("/content", name), os.path.abspath(name)]
            p = next((c for c in candidates if os.path.exists(c)), candidates[0])
            if is_valid_carla_h5(p):
                chosen = p
                break
        if chosen is None:
            raise RuntimeError("Uploaded file(s) did not contain CARLA datasets (center_images / left_images / right_images / steering).")
        if os.path.abspath(chosen) != os.path.abspath(DATA_PATH):
            shutil.move(chosen, DATA_PATH)
        print("Dataset ready at:", DATA_PATH)

else:
    raise ValueError("Unknown DATA_SOURCE '%s'. Use 'udacity', 'mini_carla', 'upload', or 'drive'." % DATA_SOURCE)

# ---------------- Validate HDF5 contents & print summary ----------------
with h5py.File(DATA_PATH, "r") as f:
    for k in ("center_images", "left_images", "right_images", "steering"):
        assert k in f, "Missing dataset: %s" % k
    N = f["steering"].shape[0]
    shp_c = f["center_images"].shape
    shp_l = f["left_images"].shape
    shp_r = f["right_images"].shape
    assert shp_c == shp_l == shp_r, "Camera dataset shapes differ: %s %s %s" % (shp_c, shp_l, shp_r)
    assert shp_c[0] == N, "Image count (%d) != label count (%d)" % (shp_c[0], N)
    sc = f["steering_center"][:] if "steering_center" in f else f["steering"][:]
    attrs = dict(f.attrs)
    f_dtype = f["center_images"].dtype
    has_percam = ("steering_left" in f and "steering_right" in f)
    first_img = f["center_images"][0]
    assert int(attrs.get("input_height", shp_c[1])) == shp_c[1] and int(attrs.get("input_width", shp_c[2])) == shp_c[2], \
        "input_height/input_width attrs do not match image dataset shape"

print("=" * 68)
print("Dataset verified: %s" % DATA_PATH)
print("Source              : %s" % attrs.get("dataset_source", DATA_SOURCE))
print("File size           : %.1f MB" % (os.path.getsize(DATA_PATH) / 1048576.0))
print("Timestamps (N)      : %d  ->  %d training images (3 camera datasets)" % (N, 3 * N))
print("Image shape per cam : %s dtype=%s" % (shp_c[1:], f_dtype))
print("Mean pixel RGB      : [%.1f, %.1f, %.1f] (sanity: should be ~40-150, not 0 or 255)" % (
    float(first_img[:, :, 0].mean()), float(first_img[:, :, 1].mean()), float(first_img[:, :, 2].mean())))
print("Attrs               : crop=%s, fov=%s, source=%sx%s" % (
    attrs.get("crop", "?"), attrs.get("fov", "?"), attrs.get("source_width", "?"), attrs.get("source_height", "?")))
if has_percam:
    print("Per-cam labels      : steering_center, steering_left, steering_right")
else:
    print("Per-cam labels      : not present -> fallback steer +/- STEER_CORRECTION will be used")
thr = 0.04
print("Center L/S/R        : %.1f%% / %.1f%% / %.1f%% (threshold |steer|=%.2f)" % (
    100.0 * float((sc < -thr).mean()), 100.0 * float((np.abs(sc) <= thr).mean()), 100.0 * float((sc > thr).mean()), thr))
print("Mean |steer|        : %.4f, std(steer) = %.4f" % (float(np.mean(np.abs(sc))), float(np.std(sc))))
print("=" * 68)
assert N >= 200, "Dataset too small (%d timestamps). Need at least 200 timestamps." % N
