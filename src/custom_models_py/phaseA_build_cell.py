# -*- coding: utf-8 -*-
"""
colab_build_seg_carla_h5.py  (multi_source_carla_builder_v2_2)
==============================================================
Standalone Google Colab script (run on a FREE CPU runtime):
combines THREE real CARLA datasets into ONE /content/carla_data.h5 and copies it
(plus a small JSON summary) to Google Drive (/content/drive/MyDrive/carla_data.h5).

100% of dataset downloads, MP4/JPEG/HDF5 decoding, camera alignment and sign
verification run on the Colab VM. ZERO dataset bytes are downloaded to your PC.

Quotas: initial SOURCE_WEIGHTS=(0.35,0.325,0.325) -> [42,39,39] chunks (sum=120).
compute_source_quotas caps each source at ~80% of its candidate pool (leaving backup
candidates for pixel/flow substitution) and redistributes the remainder in multiples
of 3 so every source has >=3 chunks and sum(quotas)=120 chunks (18,000 images total).

  Source 1 (default 42 chunks): nightmare-nectarine/segmentation-carla-driving
      CARLA 0.9.14, 20 Hz (dt=0.05s), RGB 288x200, HFOV=90, cam pitch=-15 deg.
      HDF5: frame (tick ids, 10-20 tick noise windows unrecorded), controls[:,1]=steer,
      measurements[:,0]=speed km/h, rgb (N,200,288,3) uint8 RGB. Identity canonical view.
      hlc (1=L, 2=R upcoming junction maneuver) checked print-only (advisory).
      Pass 1 at target_dt_s=0.10; relax passes 1-4 at native target_dt_s=0.05 over
      remaining unused row positions (orig_idx remap -> pos always indexes episode rows).
      Read via exact HDF5 chunk byte ranges (get_chunk_info_by_coord -> direct parallel
      HTTP Range -> numpy tile assembly) with an in-RAM 89-row slab cache shared across
      chunks of the same episode; avoids block rounding and slow h5py demand reads.
      Falls back to local curl download if exact range reads fail (Python 3.7 / h5py 2.10).
  Source 2 (default 39 chunks): kamwoh/mini-carla-192x320-v3 (vehicle_town03 ONLY)
      CARLA 0.9.16, fixed_delta_seconds=0.05 (20 Hz), 320x192 MP4, fov=90.
      actions[:,1]=steer from vehicle.get_control(), speed=hypot(vx,vy)*3.6 km/h,
      pose[:,3]=camera world pitch deg (per-episode median). Noon weather + brightness gate.
      Only SELECTED episodes' MP4s are downloaded (after metadata-only chunk selection).
  Source 3 (default 39 chunks, redistributes if pool smaller): PDM-Lite
      autonomousvision/PDM_Lite_Carla_LB2 (Town03 primary; highway/interurban and
      multi-town fallback zips from SAME repo top up pool when Town03 < target).
      carla_fps=20, data_save_freq=5 -> saved 4 Hz (tick_dt=0.25s). Routes average ~113
      saved frames (short ~160 m routes) with red-light stops, so pack_route_chunks:
        - filters routes to n_common >= 150 BEFORE downloading JSONs and packs longest
          routes first (skips hopeless <150-frame routes with zero HTTP waste);
        - slices 150-position windows (stride 1 or 2 in allowed row space) WITHOUT
          compacting out slow frames in relaxed mode (min_moving_frac < 1), so brief
          red-light stops stay inside windows instead of breaking them;
        - gates each window by mean speed, moving_frac (fraction >= min_speed_kmh),
          good-step fraction (diff(tick)<=3) and dt_eff <= max_mean_dt_s;
        - enforces BOTH tick guard (>guard_ticks vs prior chunks via forbidden tick set)
          AND explicit row-position disjointness across passes (chosen_pos -> forbidden_pos).
      rgb/XXXX.jpg ONLY (NEVER rgb_augmented which shifts camera without relabelling!).
      measurements/XXXX.json.gz -> steer (CARLA VehicleControl.steer: -1=left, +1=right),
      speed m/s (*3.6 km/h, cross-checked vs pos_global displacement). Route brightness
      gate (skip night/dark routes; missing fetch bytes never mark a route dark).
      RemoteZip read_members isolates failed spans/members with per-member retries.
      Camera 1024x512, fov_h=110, pitch=0 -> warped by exact pinhole rotation homography
      to canonical (pitch=-15, HFOV=90, 288x200); rows 10:46 100% covered, only bottom
      ~12 rows (~18%) outside FOV filled with neutral 127.

Canonical target view: 288x200, HFOV=90, pitch=-15 deg -> crop "35:20" -> 66x200 RGB.
Pixels outside a source camera's field of view are filled with neutral 127 (~0.0 after
/127.5-1.0). Steering-sign gate runs on covered rows 10:46 for EVERY source separately
(corr(steer, dx) < -0.10 with >=20 pairs, adaptive ~0.5s pair separation). Build ABORTS
rather than writing a 2-source or mis-signed dataset.

Anti-leak guarantees:
  - Tick-aware non-overlapping chunker: every 150-row chunk is one trainer block (150),
    all row positions within any sequence are strictly disjoint across its chunks.
  - Chunks assigned to trainer arrays (center, left, right) are NOT geometric shifted
    cameras: each array holds independent canonical (image, true steer) pairs, and
    trainer uses steering_center/left/right directly when STEER_CORRECTION=None.
  - Block order avoids adjacent blocks sharing a sequence; prefer 1 chunk per sequence.
"""
from collections import OrderedDict
import contextlib
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

# ----------------------------- Configuration -----------------------------
MARKER = "multi_source_carla_builder_v2_2"
REPO_ID = "nightmare-nectarine/segmentation-carla-driving"
SRC2_ID = "kamwoh/mini-carla-192x320-v3"
SRC3_ID = "autonomousvision/PDM_Lite_Carla_LB2"
SRC2_SUBDIR = "train/vehicle_town03"
SRC3_ZIP_NAMES = [
    "VehicleTurningRoute.zip",
    "SignalizedJunctionLeftTurn.zip",
    "NoScenario.zip",
    "SignalizedJunctionRightTurn.zip",
    "DynamicObjectCrossing.zip",
    "OppositeVehicleRunningRedLight.zip",
    "ControlLoss.zip",
]
# Exact filenames verified via HF tree API (town/data/<name>). Used ONLY if Town03 + relax
# passes yield fewer than SRC3_MIN_CANDIDATES_TARGET packed candidates. Same PDM-Lite repo.
# Ordered for sustained-motion yield (PDM-Lite routes are short ~160 m, so long highway /
# interurban / unsignalized Town05 routes with few red-light stops give 150-row chunks most reliably).
SRC3_FALLBACK_ZIPS = [
    "Town05/NoScenario.zip",
    "Town12/InterurbanAdvancedActorFlow.zip",
    "Town12/InterurbanActorFlow.zip",
    "Town12/HighwayExit.zip",
    "Town12/HighwayCutIn.zip",
    "Town05/VehicleTurningRoute.zip",
    "Town04/VehicleTurningRoute.zip",
    "Town13/InterurbanAdvancedActorFlow.zip",
    "Town13/InterurbanActorFlow.zip",
    "Town13/HighwayExit.zip",
    "Town13/HighwayCutIn.zip",
    "Town13/VehicleTurningRoute.zip",
    "Town12/VehicleTurningRoute.zip",
    "Town05/ControlLoss.zip",
    "Town05/DynamicObjectCrossing.zip",
    "Town04/NoScenario.zip",
    "Town10/NoScenario.zip",
    "Town10/VehicleTurningRoute.zip",
    "Town01/VehicleTurningRoute.zip",
    "Town04/ControlLoss.zip",
]
SRC3_MIN_CANDIDATES_TARGET = 165
SRC3_MAX_ROUTES_PER_FALLBACK_ZIP = 300
SRC1_TARGET_CANDIDATES = 210

LOCAL_H5_PATH = "/content/carla_data.h5"
DRIVE_H5_PATH = "/content/drive/MyDrive/carla_data.h5"
DRIVE_INFO_PATH = "/content/drive/MyDrive/carla_data_build_info.json"
COPY_TO_DRIVE = True

# Canonical geometry (matches run_model_carla_generic.py preprocess_frame, color='rgb')
SRC_W, SRC_H = 288, 200
IN_W, IN_H = 200, 66
CROP = "35:20"
FOV = 90.0
CAM_X, CAM_Y, CAM_Z, CAM_PITCH = 1.5, 0.0, 2.4, -15.0

# Chunking / filtering
TARGET_DT_S = 0.10            # sources 1-2: tick_dt=0.05 -> STEP_TICKS=2 (10 Hz effective)
MIN_SPEED_KMH = 8.0
MIN_CHUNK_MEAN_SPEED = 10.0
CHUNK_LEN = 150               # == trainer block_size (150 rows = one pure block)
N_CHUNKS_PER_BUCKET = 40      # 40*150 = 6000 rows per cam array -> 18,000 images total
TIER_A_FRAC, TIER_B_FRAC = 0.50, 0.30
TIER_A_MIN_MAS = 0.09
TIER_B_MIN_MAS = 0.045
SOURCE_WEIGHTS = (0.35, 0.325, 0.325)  # -> default quotas [42, 39, 39] (multiples of 3)

MAX_EPISODES_TO_SCAN = 64
MAX_SCAN_SECONDS_SRC1 = 1200.0
MAX_SRC3_SCAN_SECONDS = 2400.0
MAX_SRC3_ROUTES_SCAN = 4500
SRC3_MIN_ROUTES_TARGET = 90      # target distinct routes with packed Source 3 chunks

BUILD_SEED = 42
META_BLOCK_SIZE = 256 * 1024
META_HEAD_WARM_BYTES = 8 * 1024 * 1024
RGB_BLOCK_SIZE = 4 * 1024 * 1024
FPR_BLOCK_SIZE = 1024 * 1024
FPR_MAX_CACHE_BYTES = 768 * 1024 * 1024


# =========================================================================
# HTTP Range + pure-Python remote ZIP reader (stdlib + numpy only)
# =========================================================================

_tls = threading.local()


def _get_requests_session():
    sess = getattr(_tls, "req_session", None)
    if sess is None:
        try:
            import requests
        except Exception:
            return None
        sess = requests.Session()
        sess.headers.update({"User-Agent": "carla-colab-builder/1.0", "Accept-Encoding": "identity"})
        adapter = None
        try:
            from requests.adapters import HTTPAdapter
            adapter = HTTPAdapter(pool_connections=64, pool_maxsize=64, max_retries=0)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
        except Exception:
            pass
        _tls.req_session = sess
    return sess


def _is_local_path(path):
    if path.startswith("file://"):
        return True
    return ("://" not in path) and os.path.exists(path)


def _local_path_str(path):
    return path[7:] if path.startswith("file://") else path


def http_range_get(url, start, end_inclusive, timeout=60.0, max_retries=5):
    """Fetch inclusive byte range [start, end_inclusive]. Verifies HTTP 206 + Content-Range
    start so a server ignoring Range NEVER streams a multi-GB zip into memory."""
    start = int(start)
    end_inclusive = int(end_inclusive)
    if end_inclusive < start:
        raise ValueError("Empty range %d-%d" % (start, end_inclusive))
    expected = end_inclusive - start + 1

    if _is_local_path(url):
        p = _local_path_str(url)
        with open(p, "rb") as f:
            f.seek(start)
            data = f.read(expected)
        if len(data) != expected:
            raise IOError("Local short read on %s: got %d expected %d" % (p, len(data), expected))
        return data

    last_err = None
    for attempt in range(max_retries):
        try:
            sess = _get_requests_session()
            if sess is not None:
                r = sess.get(url, headers={"Range": "bytes=%d-%d" % (start, end_inclusive),
                                           "Accept-Encoding": "identity"},
                             stream=True, allow_redirects=True, timeout=timeout)
                try:
                    sc = int(r.status_code)
                    if sc != 206:
                        cr = r.headers.get("Content-Range", "")
                        raise RuntimeError("Expected HTTP 206, got %d (Content-Range=%r)" % (sc, cr))
                    cr = r.headers.get("Content-Range", "")
                    if cr:
                        m = re.match(r"\s*bytes\s+(\d+)-(\d+)/(\d+|\*)", cr)
                        if m and int(m.group(1)) != start:
                            raise RuntimeError("Content-Range start mismatch: %s vs wanted %d" % (cr, start))
                    chunks = []
                    got = 0
                    while got < expected:
                        buf = r.raw.read(min(1024 * 1024, expected - got))
                        if not buf:
                            break
                        chunks.append(buf)
                        got += len(buf)
                    data = b"".join(chunks)
                finally:
                    r.close()
            else:
                req = urllib.request.Request(url, headers={
                    "Range": "bytes=%d-%d" % (start, end_inclusive),
                    "Accept-Encoding": "identity",
                    "User-Agent": "carla-colab-builder/1.0",
                })
                resp = urllib.request.urlopen(req, timeout=timeout)
                try:
                    sc = int(getattr(resp, "status", resp.getcode()))
                    if sc != 206:
                        raise RuntimeError("Expected HTTP 206, got %d" % sc)
                    data = resp.read(expected + 1)
                    if len(data) > expected:
                        raise RuntimeError("Server sent more than requested range (%d > %d)" % (len(data), expected))
                finally:
                    resp.close()
            if len(data) != expected:
                raise IOError("Range read size mismatch: got %d expected %d (url=%s)" % (
                    len(data), expected, url[-90:]))
            return data
        except Exception as e:
            last_err = e
            time.sleep(min(8.0, 1.2 * (2 ** attempt)))
    raise RuntimeError("http_range_get failed after %d retries for %s [%d-%d]: %s" % (
        max_retries, url[-100:], start, end_inclusive, last_err))


def http_range_get_large(url, start, length, chunk_bytes=4 * 1024 * 1024, max_workers=8, timeout=120.0):
    """Fetch [start, start+length) in parallel pieces of <= chunk_bytes (each 206-verified)."""
    start = int(start)
    length = int(length)
    if length <= 0:
        return b""
    pieces = []
    off = 0
    while off < length:
        n = min(int(chunk_bytes), length - off)
        pieces.append((start + off, start + off + n))
        off += n
    if len(pieces) == 1 or max_workers <= 1:
        return b"".join(http_range_get(url, s, e - 1, timeout=timeout) for s, e in pieces)
    def _one(se):
        s, e = se
        return http_range_get(url, s, e - 1, timeout=timeout)
    with ThreadPoolExecutor(max_workers=min(max_workers, len(pieces))) as ex:
        parts = list(ex.map(_one, pieces))
    out = b"".join(parts)
    if len(out) != length:
        raise IOError("http_range_get_large length mismatch: %d != %d" % (len(out), length))
    return out


def remote_total_size(url, timeout=60.0):
    if _is_local_path(url):
        return os.path.getsize(_local_path_str(url))
    sess = _get_requests_session()
    if sess is not None:
        for attempt in range(2):
            try:
                h = sess.head(url, headers={"Accept-Encoding": "identity"}, allow_redirects=True, timeout=timeout)
                try:
                    sz_str = h.headers.get("X-Linked-Size") or h.headers.get("Content-Length")
                    sc = int(h.status_code)
                    if sc == 200 and sz_str:
                        sz = int(sz_str)
                        if sz >= 1024:
                            return sz
                finally:
                    h.close()
            except Exception:
                time.sleep(0.8 * (attempt + 1))
    last_err = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"})
            resp = urllib.request.urlopen(req, timeout=timeout)
            try:
                cr = resp.headers.get("Content-Range", "")
                resp.read(2)
            finally:
                resp.close()
            m = re.search(r"/(\d+)", cr)
            if m:
                return int(m.group(1))
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    # Fallback via requests stream headers
    sess = _get_requests_session()
    if sess is not None:
        r = sess.get(url, headers={"Range": "bytes=0-0"}, stream=True, allow_redirects=True, timeout=timeout)
        try:
            cr = r.headers.get("Content-Range", "")
            m = re.search(r"/(\d+)", cr)
            if m:
                return int(m.group(1))
        finally:
            r.close()
    raise RuntimeError("Could not determine remote file size for %s: %s" % (url[-90:], last_err))

def _tier_name(ch):
    if ch["mas"] >= TIER_A_MIN_MAS:
        return "A"
    if ch["mas"] >= TIER_B_MIN_MAS:
        return "B"
    return "C"

def resize_rgb_2d(image_rgb, width, height):
    """Byte-for-byte identical to run_model_carla_generic.py:resize_rgb."""
    src_h, src_w = image_rgb.shape[:2]
    if src_h == height and src_w == width:
        return image_rgb
    ys = ((np.arange(height) + 0.5) * (src_h / float(height)) - 0.5).astype(np.int32)
    xs = ((np.arange(width) + 0.5) * (src_w / float(width)) - 0.5).astype(np.int32)
    ys = np.clip(ys, 0, src_h - 1)
    xs = np.clip(xs, 0, src_w - 1)
    return image_rgb[ys[:, None], xs[None, :], :]

def to_model_input_batch(rgb4d, src_w=SRC_W, src_h=SRC_H, crop_str=CROP, in_w=IN_W, in_h=IN_H):
    """Vectorized uint8 batch equivalent of run_model_carla_generic.py:preprocess_frame
    with color='rgb' (pre-normalization uint8, which trainer then divides by 127.5 - 1.0)."""
    img = np.asarray(rgb4d, dtype=np.uint8)
    h0, w0 = int(img.shape[1]), int(img.shape[2])
    if (src_h and src_w) and (h0 != src_h or w0 != src_w):
        ys = np.clip(((np.arange(src_h) + 0.5) * (h0 / float(src_h)) - 0.5).astype(np.int32), 0, h0 - 1)
        xs = np.clip(((np.arange(src_w) + 0.5) * (w0 / float(src_w)) - 0.5).astype(np.int32), 0, w0 - 1)
        img = img[:, ys[:, None], xs[None, :], :]
    if crop_str and str(crop_str).lower() != "none":
        parts = str(crop_str).split(":")
        top, bottom = int(parts[0]), int(parts[1])
        end = img.shape[1] - bottom if bottom > 0 else img.shape[1]
        img = img[:, top:end, :, :]
    hc, wc = int(img.shape[1]), int(img.shape[2])
    if hc != in_h or wc != in_w:
        ys = np.clip(((np.arange(in_h) + 0.5) * (hc / float(in_h)) - 0.5).astype(np.int32), 0, hc - 1)
        xs = np.clip(((np.arange(in_w) + 0.5) * (wc / float(in_w)) - 0.5).astype(np.int32), 0, wc - 1)
        img = img[:, ys[:, None], xs[None, :], :]
    return np.ascontiguousarray(img, dtype=np.uint8)

def interleaved_episode_order(max_ep=MAX_EPISODES_TO_SCAN, total_available=64):
    """Well-spread permutation across 0..total_available-1 using coprime stride."""
    pool = list(range(min(max_ep, total_available)))
    # Stride 19 is coprime with 64 -> pure permutation of pool indices when pool len==64
    if len(pool) == 64:
        return [(i * 19) % 64 for i in range(64)]
    # Generic fallback: bit-like spread via sorting by fractional position of k*phi
    keyed = sorted(pool, key=lambda x: ((x * 0.61803398875) % 1.0))
    return keyed


# =========================================================================
# Remote / local I/O layer
# =========================================================================

def _hf_fs_path(ep_num):
    return ("datasets/%s/train/episode_%d.hdf5" % (REPO_ID, ep_num))

def _repo_file_url(ep_num):
    return ("https://huggingface.co/datasets/%s/resolve/main/train/episode_%d.hdf5" % (REPO_ID, ep_num))


def _merge_byte_spans(intervals, max_span_bytes=8 * 1024 * 1024, merge_gap_bytes=2 * 1024 * 1024):
    """Merge (start, end_excl) byte intervals into disjoint sorted spans of <= max_span_bytes."""
    ivs = sorted((int(s), int(e)) for s, e in intervals if int(e) > int(s))
    if not ivs:
        return []
    max_span_bytes = max(4096, int(max_span_bytes))
    merge_gap_bytes = max(0, int(merge_gap_bytes))
    spans = []
    for s, e in ivs:
        if spans:
            cs, ce = spans[-1]
            if (s - ce) <= merge_gap_bytes and (max(ce, e) - cs) <= max_span_bytes:
                spans[-1][1] = max(ce, e)
                continue
        if e - s > max_span_bytes:
            off = s
            while off < e:
                ee = min(e, off + max_span_bytes)
                spans.append([off, ee])
                off = ee
        else:
            spans.append([s, e])
    return [(s, e) for s, e in spans]


def _collect_chunk_byte_intervals(ds, row_intervals):
    """Use ds.id.get_chunk_info_by_coord (h5py>=3.0) on MAIN thread to get exact file byte
    ranges of every HDF5 chunk intersecting row_intervals [(s, e), ...]. Returns sorted
    deduplicated [(byte_start, byte_end_excl), ...]. Element coords = grid index * chunk dims."""
    chunks = tuple(int(x) for x in (ds.chunks or ()))
    if not chunks:
        return []
    if not hasattr(ds.id, "get_chunk_info_by_coord"):
        raise RuntimeError("get_chunk_info_by_coord not available in this h5py/HDF5 build")
    import itertools
    shape = tuple(int(x) for x in ds.shape)
    ndim = len(shape)
    dim_grids = [list(range(0, shape[d], chunks[d])) for d in range(1, ndim)]
    seen = set()
    out = []
    for s, e in row_intervals:
        s0 = max(0, int(s))
        e0 = min(shape[0], int(e))
        if e0 <= s0:
            continue
        r_start = (s0 // chunks[0]) * chunks[0]
        r_last = ((e0 - 1) // chunks[0]) * chunks[0]
        for r in range(r_start, r_last + 1, chunks[0]):
            for rest in itertools.product(*dim_grids):
                coord = tuple([int(r)] + [int(x) for x in rest])
                info = ds.id.get_chunk_info_by_coord(coord)
                off = getattr(info, "byte_offset", None)
                sz = getattr(info, "size", None)
                if off is None and isinstance(info, tuple) and len(info) >= 4:
                    off, sz = info[2], info[3]
                if off is not None and sz is not None and int(sz) > 0:
                    key = (int(off), int(sz))
                    if key not in seen:
                        seen.add(key)
                        out.append((int(off), int(off) + int(sz)))
    out.sort()
    return out


def _collect_dataset_byte_intervals(ds):
    """Byte intervals [(start, end_excl), ...] for a whole dataset (chunked or contiguous)."""
    if tuple(int(x) for x in ds.shape)[0:1] == (0,):
        return []
    if ds.chunks:
        return _collect_chunk_byte_intervals(ds, [(0, int(ds.shape[0]))])
    off = ds.id.get_offset()
    if off is None or int(off) >= (1 << 62):
        return []
    nbytes = int(np.prod([int(x) for x in ds.shape])) * int(ds.dtype.itemsize)
    if nbytes <= 0:
        return []
    return [(int(off), int(off) + nbytes)]


class ParallelRangeFile(object):
    """Read-only file-like object over HTTP Range GET (or local file path for offline tests).
    Implements every method h5py's fileobj driver calls: read, readinto, seek, tell, flush,
    truncate, close (plus write/seekable/readable/writable/closed and context manager).
    Demand reads fill a thread-safe LRU block cache using PARALLEL HTTP Range fetches; worker
    threads ONLY run http_range_get + byte slicing (NEVER touch h5py). Call populate_cache with
    chunk byte intervals before ds[s:e] so hyperslab reads hit RAM."""

    def __init__(self, url, block_size=FPR_BLOCK_SIZE, max_cache_bytes=FPR_MAX_CACHE_BYTES,
                 max_workers=16, timeout=90.0):
        self.url = url
        self.block_size = max(65536, int(block_size))
        self.max_cache_bytes = max(int(self.block_size), int(max_cache_bytes))
        self.max_workers = max(1, int(max_workers))
        self.timeout = float(timeout)
        self._size = int(remote_total_size(url, timeout=timeout))
        self._pos = 0
        self._closed = False
        self._lock = threading.RLock()
        self._blocks = OrderedDict()
        self._cache_bytes = 0
        self.bytes_fetched = 0
        self.n_http_calls = 0

    @property
    def size(self):
        return self._size

    @property
    def closed(self):
        return self._closed

    def seekable(self):
        return True

    def readable(self):
        return True

    def writable(self):
        return False

    def flush(self):
        return None

    def close(self):
        with self._lock:
            self._closed = True
            self._blocks.clear()
            self._cache_bytes = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def tell(self):
        with self._lock:
            return self._pos

    def seek(self, offset, whence=0):
        offset = int(offset)
        with self._lock:
            if whence == 0:
                new_pos = offset
            elif whence == 1:
                new_pos = self._pos + offset
            elif whence == 2:
                new_pos = self._size + offset
            else:
                raise ValueError("Invalid whence: %r" % (whence,))
            if new_pos < 0:
                raise ValueError("Negative seek position %d" % new_pos)
            self._pos = int(new_pos)
            return self._pos

    def truncate(self, size=None):
        # No-op on read-only file: h5py's fileobj driver may invoke truncate(f.eoa) on close.
        return 0

    def write(self, b):
        raise io.UnsupportedOperation("ParallelRangeFile is read-only")

    def read(self, size=-1):
        with self._lock:
            if self._closed:
                raise ValueError("I/O operation on closed ParallelRangeFile")
            pos = self._pos
        if pos >= self._size:
            return b""
        if size is None or int(size) < 0:
            end = self._size
        else:
            end = min(self._size, pos + int(size))
        if end <= pos:
            return b""
        data = self._read_range(pos, end)
        with self._lock:
            self._pos = end
        return data

    def readinto(self, b):
        n = len(b)
        if n == 0:
            return 0
        got = 0
        while got < n:
            chunk = self.read(n - got)
            if not chunk:
                raise IOError("Unexpected EOF in ParallelRangeFile.readinto (%d/%d filled)" % (got, n))
            b[got:got + len(chunk)] = chunk
            got += len(chunk)
        return got

    def _evict_locked(self, protect_ids=None):
        protect = set(protect_ids or ())
        while self._cache_bytes > self.max_cache_bytes and len(self._blocks) > 1:
            victim = None
            for k in self._blocks:
                if k not in protect:
                    victim = k
                    break
            if victim is None:
                break
            blk = self._blocks.pop(victim)
            self._cache_bytes -= len(blk)

    def _insert_blocks_locked(self, items):
        bs = self.block_size
        for bid, blk in items:
            if bid in self._blocks:
                self._cache_bytes -= len(self._blocks[bid])
                self._blocks[bid] = blk
                self._blocks.move_to_end(bid)
                self._cache_bytes += len(blk)
            else:
                self._blocks[bid] = blk
                self._cache_bytes += len(blk)

    def _fetch_spans_to_blocks(self, spans, protect_ids=None, max_workers=None,
                               max_piece_bytes=2 * 1024 * 1024):
        """Fetch block-aligned (start, end_excl) spans using parallel pieces of <= max_piece_bytes
        so even one contiguous 15 MiB slab uses many HTTP streams, and insert into cache as
        pieces complete. Worker threads ONLY run http_range_get (never h5py)."""
        bs = self.block_size
        nsize = self._size
        piece_cap = max(bs, (int(max_piece_bytes) // bs) * bs)
        pieces = []
        for s0, e0 in spans:
            s = (int(s0) // bs) * bs
            e = min(nsize, ((int(e0) + bs - 1) // bs) * bs)
            off = s
            while off < e:
                ee = min(e, off + piece_cap)
                pieces.append((off, ee))
                off = ee
        # Deduplicate pieces and skip pieces already fully cached
        uniq = []
        seen_p = set()
        for p in pieces:
            if p in seen_p:
                continue
            seen_p.add(p)
            b0, b1 = p[0] // bs, (p[1] - 1) // bs
            with self._lock:
                if all(b in self._blocks for b in range(b0, b1 + 1)):
                    continue
            uniq.append(p)
        pieces = uniq
        if not pieces:
            return 0
        mw = int(max_workers) if max_workers else self.max_workers
        mw = max(1, min(mw, len(pieces)))

        def _one(sp):
            s, e = sp
            data = http_range_get(self.url, s, e - 1, timeout=self.timeout, max_retries=6)
            if len(data) != e - s:
                raise IOError("Span byte count mismatch %d != %d" % (len(data), e - s))
            items = []
            b = s // bs
            while b * bs < e:
                b0 = b * bs
                b1 = min(nsize, b0 + bs)
                chunk = data[b0 - s:b1 - s]
                if len(chunk) != b1 - b0:
                    raise IOError("Block slice length mismatch for block %d" % b)
                items.append((b, chunk))
                b += 1
            return (len(data), items)

        fetched = 0
        with ThreadPoolExecutor(max_workers=mw) as ex:
            for nbytes, items in ex.map(_one, pieces):
                with self._lock:
                    self._insert_blocks_locked(items)
                    self.bytes_fetched += nbytes
                    self.n_http_calls += 1
                    fetched += nbytes
                    self._evict_locked(protect_ids)
        return fetched

    def _block_aligned_spans(self, byte_intervals, max_span_bytes=8 * 1024 * 1024, merge_gap_bytes=2 * 1024 * 1024):
        bs = self.block_size
        aligned = []
        for s, e in byte_intervals:
            s0 = max(0, int(s))
            e0 = min(self._size, int(e))
            if e0 <= s0:
                continue
            b_start = (s0 // bs) * bs
            b_end = min(self._size, ((e0 + bs - 1) // bs) * bs)
            aligned.append((b_start, b_end))
        msp = max(bs, (int(max_span_bytes) // bs) * bs)
        spans = _merge_byte_spans(aligned, max_span_bytes=msp, merge_gap_bytes=merge_gap_bytes)
        # Split any oversized span on exact block boundaries and align merge endpoints stay on bs
        out = []
        for s, e in spans:
            off = s
            while off < e:
                ee = min(e, off + msp)
                if (ee - off) % bs != 0 and ee < self._size:
                    ee = off + bs
                out.append((off, ee))
                off = ee
        return out

    def populate_cache(self, byte_intervals, max_span_bytes=8 * 1024 * 1024,
                       merge_gap_bytes=2 * 1024 * 1024, max_workers=None):
        """Prefetch byte_intervals [(start, end_excl), ...] in parallel into block cache so
        subsequent h5py reads of those ranges perform ZERO network requests."""
        spans = self._block_aligned_spans(byte_intervals, max_span_bytes=max_span_bytes,
                                          merge_gap_bytes=merge_gap_bytes)
        todo = []
        need_blocks = set()
        for s, e in spans:
            b0 = s // self.block_size
            b1 = (e - 1) // self.block_size
            span_need = set(range(b0, b1 + 1))
            need_blocks |= span_need
            with self._lock:
                if all(b in self._blocks for b in span_need):
                    continue
            todo.append((s, e))
        fetched = self._fetch_spans_to_blocks(todo, protect_ids=need_blocks, max_workers=max_workers)
        return {"n_spans_fetched": len(todo), "bytes_fetched": int(fetched), "n_spans_total": len(spans)}

    def _read_range(self, start, end):
        bs = self.block_size
        b_first = int(start) // bs
        b_last = (int(end) - 1) // bs
        with self._lock:
            missing = [b for b in range(b_first, b_last + 1) if b not in self._blocks]
        if missing:
            # Group consecutive missing blocks into spans <= 2 MiB aligned to blocks
            spans = []
            run_s = missing[0]
            prev = missing[0]
            for b in missing[1:] + [None]:
                if b is not None and b == prev + 1 and ((prev + 1 - run_s) * bs) < 2 * 1024 * 1024:
                    prev = b
                    continue
                spans.append((run_s * bs, min(self._size, (prev + 1) * bs)))
                if b is not None:
                    run_s = b
                    prev = b
            self._fetch_spans_to_blocks(spans, protect_ids=set(range(b_first, b_last + 1)))
        parts = []
        with self._lock:
            for b in range(b_first, b_last + 1):
                blk = self._blocks.get(b)
                if blk is None:
                    raise IOError("ParallelRangeFile block %d missing after fetch" % b)
                self._blocks.move_to_end(b)
                parts.append(blk)
        blob = b"".join(parts)
        return blob[int(start) - b_first * bs:int(end) - b_first * bs]


class EpisodeSource(object):
    def __init__(self, mode, cache_dir="/content/seg_src_cache"):
        self.mode = mode  # "http_range" | "local" (legacy http_hfs/http_fsspec retained)
        self.cache_dir = cache_dir
        self.hfs = None
        self.http_fs = None
        if mode == "http_hfs":
            from huggingface_hub import HfFileSystem
            self.hfs = HfFileSystem()
        elif mode == "http_fsspec":
            import fsspec
            self.http_fs = fsspec.filesystem("http")

    def _open_remote_fileobj(self, ep_num, block_size):
        if self.mode == "http_hfs":
            return self.hfs.open(_hf_fs_path(ep_num), "rb", block_size=block_size)
        return self.http_fs.open(_repo_file_url(ep_num), "rb", block_size=block_size)

    def local_path(self, ep_num):
        return os.path.join(self.cache_dir, "episode_%d.hdf5" % int(ep_num))

    def is_local_ready(self, ep_num):
        p = self.local_path(ep_num)
        return os.path.exists(p) and os.path.getsize(p) > 10 * 1024 * 1024

    def ensure_local_downloaded(self, ep_nums, max_workers=8):
        if not ep_nums:
            return
        if not os.path.isdir(self.cache_dir):
            os.makedirs(self.cache_dir, exist_ok=True)
        todo = []
        for ep in ep_nums:
            ep = int(ep)
            if self.is_local_ready(ep):
                continue
            # Resume partial .part file only if it exists; curl -C - handles resume
            todo.append(ep)
        if not todo:
            return
        t0 = time.time()
        print("Downloading %d episode files on Colab VM (%d parallel curl workers)..." % (len(todo), max_workers), flush=True)

        def _dl_one(ep):
            url = _repo_file_url(ep)
            final_p = self.local_path(ep)
            tmp_p = final_p + ".part"
            cmd = ["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3", "-C", "-",
                   "-sS", "-o", tmp_p, url]
            ts = time.time()
            subprocess.check_call(cmd)
            sz = os.path.getsize(tmp_p)
            os.replace(tmp_p, final_p)
            return ep, sz, time.time() - ts

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            for ep, sz, dt in ex.map(_dl_one, todo):
                done_cnt += 1
                print("  [%d/%d] episode_%d: %.1f MiB in %.1fs (%.1f MiB/s)" % (
                    done_cnt, len(todo), ep, sz / 1048576.0, dt, (sz / 1048576.0) / max(dt, 0.01)), flush=True)
        print("Parallel download batch of %d finished in %.1fs" % (len(todo), time.time() - t0), flush=True)

    @contextlib.contextmanager
    def open_http_range(self, ep_num, block_size=FPR_BLOCK_SIZE, max_cache_bytes=FPR_MAX_CACHE_BYTES):
        fobj = ParallelRangeFile(_repo_file_url(ep_num), block_size=block_size,
                                 max_cache_bytes=max_cache_bytes, max_workers=16)
        hf = None
        try:
            hf = h5py.File(fobj, "r")
            yield hf, fobj
        finally:
            try:
                if hf is not None:
                    hf.close()
            except Exception:
                pass
            try:
                fobj.close()
            except Exception:
                pass

    @contextlib.contextmanager
    def open_h5(self, ep_num, block_size=RGB_BLOCK_SIZE):
        if self.mode == "local":
            self.ensure_local_downloaded([ep_num], max_workers=1)
            with h5py.File(self.local_path(ep_num), "r") as hf:
                yield hf
            return
        if self.mode == "http_range":
            with self.open_http_range(ep_num, block_size=block_size) as (hf, _fobj):
                yield hf
            return
        fobj = self._open_remote_fileobj(ep_num, block_size)
        hf = None
        try:
            hf = h5py.File(fobj, "r")
            yield hf
        finally:
            try:
                if hf is not None:
                    hf.close()
            except Exception:
                pass
            try:
                fobj.close()
            except Exception:
                pass

    def read_metadata(self, ep_num):
        t0 = time.time()
        if self.mode == "http_range":
            fobj = ParallelRangeFile(_repo_file_url(ep_num), block_size=META_BLOCK_SIZE,
                                     max_cache_bytes=512 * 1024 * 1024, max_workers=16)
            hf = None
            try:
                # Warm file head in parallel BEFORE opening h5py so superblock / object headers /
                # chunk B-trees do not trigger serial HTTP readinto under h5py's global phil lock.
                head_n = min(fobj.size, META_HEAD_WARM_BYTES)
                if head_n > 0:
                    fobj.populate_cache([(0, head_n)], max_span_bytes=2 * 1024 * 1024,
                                        merge_gap_bytes=2 * 1024 * 1024, max_workers=8)
                hf = h5py.File(fobj, "r")
                ivs = []
                for k in ("frame", "controls", "measurements", "hlc"):
                    if k in hf:
                        try:
                            ivs.extend(_collect_dataset_byte_intervals(hf[k]))
                        except Exception as e:
                            print("  [meta] episode_%d dataset %s interval lookup skipped (%s)" % (
                                int(ep_num), k, str(e)[:120]), flush=True)
                if ivs:
                    try:
                        fobj.populate_cache(ivs, max_span_bytes=2 * 1024 * 1024,
                                            merge_gap_bytes=512 * 1024, max_workers=16)
                    except Exception as e:
                        print("  [meta] episode_%d byte-interval prefetch skipped (%s)" % (
                            int(ep_num), str(e)[:120]), flush=True)
                meta, layout = _read_meta_from_h5(hf)
            finally:
                if hf is not None:
                    try:
                        hf.close()
                    except Exception:
                        pass
                fobj.close()
            return meta, layout, time.time() - t0
        with self.open_h5(ep_num, META_BLOCK_SIZE) as hf:
            meta, layout = _read_meta_from_h5(hf)
        return meta, layout, time.time() - t0

def _read_meta_from_h5(hf):
    keys = list(hf.keys())
    for req in ("frame", "controls", "measurements", "rgb"):
        if req not in hf:
            raise RuntimeError("Missing expected dataset '%s' in HDF5 (keys=%s)" % (req, keys))
    frame = np.asarray(hf["frame"][:]).reshape(-1).astype(np.int64)
    controls = np.asarray(hf["controls"][:])
    if controls.ndim != 2 or controls.shape[1] < 2:
        raise RuntimeError("Unexpected controls shape: %s" % (controls.shape,))
    steer = controls[:, 1].astype(np.float64)
    speed = np.asarray(hf["measurements"][:]).reshape(-1).astype(np.float64)
    if "hlc" in hf:
        hlc = np.asarray(hf["hlc"][:]).reshape(-1).astype(np.int64)
    else:
        hlc = np.zeros(len(frame), dtype=np.int64)
    n = len(frame)
    if not (len(steer) == n and len(speed) == n and len(hlc) == n):
        raise RuntimeError("Length mismatch: frame=%d steer=%d speed=%d hlc=%d" % (
            n, len(steer), len(speed), len(hlc)))
    rgb_ds = hf["rgb"]
    shp = tuple(int(x) for x in rgb_ds.shape[1:])
    meta = {"frame": frame, "steer": steer, "speed": speed, "hlc": hlc, "N": n}
    layout = {
        "rgb_shape_tail": shp,
        "rgb_dtype": str(rgb_ds.dtype),
        "rgb_chunks": tuple(int(x) for x in rgb_ds.chunks) if rgb_ds.chunks else None,
        "rgb_compression": str(rgb_ds.compression) if rgb_ds.compression else None,
        "keys": keys,
    }
    return meta, layout

def detect_source_mode():
    """Test ParallelRangeFile (http_range) with parallel chunk-index prefetch on episode_0.
    Falls back to parallel curl download on Colab disk if HTTP Range fails or is too slow."""
    print("=== Step 0: Testing ParallelRangeFile + chunk-index prefetch on train/episode_0.hdf5 ===", flush=True)
    try:
        src = EpisodeSource("http_range")
        meta, layout, dt = src.read_metadata(0)
        print("Mode http_range metadata read in %.2fs: N=%d, rgb shape tail=%s dtype=%s chunks=%s compression=%s" % (
            dt, meta["N"], layout["rgb_shape_tail"], layout["rgb_dtype"],
            layout["rgb_chunks"], layout["rgb_compression"]), flush=True)
        if tuple(layout["rgb_shape_tail"]) != (SRC_H, SRC_W, 3):
            raise RuntimeError("Unexpected rgb frame shape %s (expected %s)" % (
                layout["rgb_shape_tail"], (SRC_H, SRC_W, 3)))
        if layout["rgb_dtype"] != "uint8":
            raise RuntimeError("Unexpected rgb dtype %s (expected uint8)" % layout["rgb_dtype"])
        ad_tmp = Source1Adapter(src, pre_meta={0: (meta, layout)})
        t_rgb = time.time()
        rows_map = ad_tmp._read_rows_rgb(0, [(0, 20, list(range(20)))])
        dt_rgb = time.time() - t_rgb
        sample = np.stack([rows_map[i] for i in range(20)], axis=0)
        mb_est = 14.7
        print("  20-row rgb parallel-prefetch test: shape=%s in %.2fs (~%.2f MiB/s effective), mean RGB=%s" % (
            sample.shape, dt_rgb, mb_est / max(dt_rgb, 1e-3),
            [round(float(sample[:, :, :, c].mean()), 1) for c in range(3)]), flush=True)
        if dt_rgb < 60.0 and 5.0 < float(sample.mean()) < 250.0:
            return src, {0: (meta, layout)}
        print("  http_range 20-row test too slow or dark (%.2fs, mean=%.1f) -> trying local mode" % (
            dt_rgb, float(sample.mean())), flush=True)
    except Exception as e:
        print("Mode http_range failed/unusable: %s" % str(e)[:400], flush=True)
        traceback.print_exc()

    print("Falling back to LOCAL download mode (parallel curl of episode files on Colab disk).", flush=True)
    src = EpisodeSource("local")
    free_gb = shutil.disk_usage("/content").free / (1024.0 ** 3)
    print("Free space on /content: %.1f GiB" % free_gb, flush=True)
    # Pre-download episode 0 and first wave in parallel
    first_eps = [0] + [e for e in interleaved_episode_order() if e != 0][:7]
    src.ensure_local_downloaded(first_eps, max_workers=8)
    meta, layout, dt = src.read_metadata(0)
    return src, {0: (meta, layout)}


# =========================================================================
# Full pipeline
# =========================================================================

def check_hlc_steer_sign(ep_metas):
    """Independent metadata sign check using high-level command hlc:
    1=Left, 2=Right vs raw VehicleControl.steer (-1=left, +1=right)."""
    all_steer = np.concatenate([m["steer"] for m in ep_metas]) if ep_metas else np.zeros(0)
    all_hlc = np.concatenate([m["hlc"] for m in ep_metas]) if ep_metas else np.zeros(0, dtype=np.int64)
    strong = np.abs(all_steer) >= 0.08
    left_mask = (all_hlc == 1) & strong
    right_mask = (all_hlc == 2) & strong

    res = {
        "n_left_strong": int(left_mask.sum()),
        "n_right_strong": int(right_mask.sum()),
        "left_hlc_mean_steer": float(all_steer[left_mask].mean()) if left_mask.sum() else None,
        "right_hlc_mean_steer": float(all_steer[right_mask].mean()) if right_mask.sum() else None,
        "left_hlc_pct_neg": float((all_steer[left_mask] < 0).mean() * 100.0) if left_mask.sum() else None,
        "right_hlc_pct_pos": float((all_steer[right_mask] > 0).mean() * 100.0) if right_mask.sum() else None,
    }

    if ep_metas:
        diffs = []
        for m in ep_metas:
            f = m["frame"]
            s = m["steer"]
            cont = (np.diff(f) == 1)
            if cont.any():
                diffs.append(np.abs(np.diff(s))[cont])
        if diffs:
            all_d = np.concatenate(diffs)
            res["median_abs_dsteer_1tick"] = float(np.median(all_d))
            res["p95_abs_dsteer_1tick"] = float(np.percentile(all_d, 95))

    ok = True
    reasons = []
    if res["n_left_strong"] >= 20 and res["n_right_strong"] >= 20:
        if not (res["left_hlc_mean_steer"] < 0 and res["right_hlc_mean_steer"] > 0):
            ok = False
            reasons.append("hlc sign mismatch: mean steer for hlc=1 (Left) is not <0 or hlc=2 (Right) not >0")
        if res["left_hlc_pct_neg"] < 55.0 or res["right_hlc_pct_pos"] < 55.0:
            ok = False
            reasons.append("hlc sign agreement below 55% for Left or Right strong-steer frames")
    else:
        ok = False
        reasons.append("Too few strong steer samples under hlc=1 or hlc=2 to verify sign from hlc")
    res["ok"] = bool(ok)
    res["reasons"] = reasons
    return res

def write_carla_h5(path, center, left, right, sc, sl, sr, speed, attrs):
    """Identical layout to capstone.ipynb Step 3 _write_h5 (atomic temp write + gzip-4)."""
    tmp_path = path + ".building"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    print("Writing HDF5 with gzip-4 compression: %s ..." % path, flush=True)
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
    print("HDF5 written: %s (%.1f MiB)" % (path, os.path.getsize(path) / 1048576.0), flush=True)

def _copy_to_google_drive(local_h5, drive_h5, info_dict, info_json_path):
    from google.colab import drive
    if not os.path.ismount("/content/drive"):
        print("Mounting Google Drive (please complete the Google sign-in prompt if shown)...", flush=True)
        drive.mount("/content/drive")
    if not os.path.isdir("/content/drive/MyDrive"):
        raise RuntimeError("Google Drive mount did not produce /content/drive/MyDrive")

    drive_dir = os.path.dirname(drive_h5)
    os.makedirs(drive_dir, exist_ok=True)
    free_gb = shutil.disk_usage(drive_dir).free / (1024.0 ** 3)
    print("Drive folder ready: %s | free space reported: %.2f GiB" % (drive_dir, free_gb), flush=True)

    src_sz = os.path.getsize(local_h5)
    part_path = drive_h5 + ".part"
    if os.path.exists(part_path):
        try:
            os.remove(part_path)
        except Exception:
            pass

    print("Copying %.1f MiB to Google Drive (%s) ..." % (src_sz / 1048576.0, drive_h5), flush=True)
    t0 = time.time()
    copied = 0
    buf_size = 8 * 1024 * 1024
    next_report = 128 * 1024 * 1024
    with open(local_h5, "rb") as fin, open(part_path, "wb") as fout:
        while True:
            buf = fin.read(buf_size)
            if not buf:
                break
            fout.write(buf)
            copied += len(buf)
            if copied >= next_report or copied == src_sz:
                el = time.time() - t0
                print("  copied %.0f / %.0f MiB (%.1f%%) at %.1f MiB/s" % (
                    copied / 1048576.0, src_sz / 1048576.0, 100.0 * copied / src_sz,
                    (copied / 1048576.0) / max(el, 0.01)), flush=True)
                next_report = copied + 128 * 1024 * 1024
        fout.flush()
        try:
            os.fsync(fout.fileno())
        except Exception:
            pass

    try:
        os.replace(part_path, drive_h5)
    except Exception:
        if os.path.exists(drive_h5):
            os.remove(drive_h5)
        shutil.move(part_path, drive_h5)

    dst_sz = os.path.getsize(drive_h5)
    assert dst_sz == src_sz, "Drive file size mismatch: %d vs %d" % (dst_sz, src_sz)
    # Re-open Drive HDF5 through FUSE to confirm valid readable header & datasets
    with h5py.File(drive_h5, "r") as hf:
        for k in ("center_images", "left_images", "right_images", "steering"):
            assert k in hf, "Drive copy missing dataset %s" % k
        n_chk = int(hf["steering"].shape[0])
    print("Drive HDF5 verified readable: %s (%d rows per cam, %.1f MiB)" % (drive_h5, n_chk, dst_sz / 1048576.0), flush=True)

    info_dict = dict(info_dict)
    info_dict["drive_h5_path"] = drive_h5
    with open(info_json_path, "w", encoding="utf-8") as jf:
        json.dump(info_dict, jf, indent=2)
    print("Wrote small build-info JSON: %s" % info_json_path, flush=True)

class RemoteZip(object):
    """Read selected members from a remote (HTTP Range) or local ZIP / ZIP64 archive.
    Uses central directory + local header offsets; verifies PK\\x03\\x04 magic, uncompressed
    size and CRC32 on every extracted member so a bad byte range can never pass silently."""

    def __init__(self, url, timeout=60.0, verbose=True):
        self.url = url
        self.timeout = timeout
        self.verbose = verbose
        self.total_size = remote_total_size(url, timeout=timeout)
        t0 = time.time()
        tail_len = min(self.total_size, 512 * 1024)
        tail = http_range_get(url, self.total_size - tail_len, self.total_size - 1, timeout=timeout)
        eocd = -1
        search_end = len(tail)
        while True:
            p = tail.rfind(b"PK\x05\x06", 0, search_end)
            if p < 0:
                break
            if p + 22 <= len(tail):
                cm_len = struct.unpack_from("<H", tail, p + 20)[0]
                if p + 22 + cm_len == len(tail):
                    eocd = p
                    break
            search_end = p
        if eocd < 0:
            raise RuntimeError("EOCD signature not found in tail of zip: %s" % url[-80:])

        n_total16 = struct.unpack_from("<H", tail, eocd + 10)[0]
        cd_size32 = struct.unpack_from("<I", tail, eocd + 12)[0]
        cd_off32 = struct.unpack_from("<I", tail, eocd + 16)[0]
        if n_total16 == 0xFFFF or cd_size32 == 0xFFFFFFFF or cd_off32 == 0xFFFFFFFF:
            if eocd < 20 or tail[eocd - 20:eocd - 16] != b"PK\x06\x07":
                raise RuntimeError("ZIP64 locator missing before EOCD in %s" % url[-80:])
            z64_off = struct.unpack_from("<Q", tail, eocd - 20 + 8)[0]
            z64 = http_range_get(url, z64_off, min(self.total_size - 1, z64_off + 55), timeout=timeout)
            if z64[:4] != b"PK\x06\x06":
                raise RuntimeError("Bad ZIP64 EOCD signature")
            n_total = struct.unpack_from("<Q", z64, 32)[0]
            cd_size = struct.unpack_from("<Q", z64, 40)[0]
            cd_off = struct.unpack_from("<Q", z64, 48)[0]
        else:
            n_total, cd_size, cd_off = n_total16, cd_size32, cd_off32

        self.n_total = int(n_total)
        self.cd_size = int(cd_size)
        self.cd_off = int(cd_off)
        if self.cd_size > 2 * 1024 * 1024 * 1024:
            raise RuntimeError("Implausibly large central directory (%d bytes)" % self.cd_size)
        cd = (http_range_get_large(url, self.cd_off, self.cd_size,
                                   chunk_bytes=4 * 1024 * 1024, max_workers=8,
                                   timeout=max(timeout, 240.0)) if self.cd_size > 0 else b"")

        entries = []
        pos = 0
        for _ in range(self.n_total):
            if pos + 46 > len(cd) or cd[pos:pos + 4] != b"PK\x01\x02":
                raise RuntimeError("Central directory parse error at entry %d (pos=%d)" % (_, pos))
            flags, method = struct.unpack_from("<HH", cd, pos + 8)
            crc = struct.unpack_from("<I", cd, pos + 16)[0]
            csize, usize = struct.unpack_from("<II", cd, pos + 20)
            fn_len, ex_len, cm_len = struct.unpack_from("<HHH", cd, pos + 28)
            lho = struct.unpack_from("<I", cd, pos + 42)[0]
            fn_b = cd[pos + 46:pos + 46 + fn_len]
            try:
                fname = fn_b.decode("utf-8" if (flags & 0x800) else "cp437")
            except Exception:
                fname = fn_b.decode("utf-8", errors="replace")
            if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF or lho == 0xFFFFFFFF:
                extra = cd[pos + 46 + fn_len:pos + 46 + fn_len + ex_len]
                ep = 0
                while ep + 4 <= len(extra):
                    tag, sz = struct.unpack_from("<HH", extra, ep)
                    body = extra[ep + 4:ep + 4 + sz]
                    if tag == 0x0001:
                        bp = 0
                        if usize == 0xFFFFFFFF and bp + 8 <= len(body):
                            usize = struct.unpack_from("<Q", body, bp)[0]
                            bp += 8
                        if csize == 0xFFFFFFFF and bp + 8 <= len(body):
                            csize = struct.unpack_from("<Q", body, bp)[0]
                            bp += 8
                        if lho == 0xFFFFFFFF and bp + 8 <= len(body):
                            lho = struct.unpack_from("<Q", body, bp)[0]
                            bp += 8
                        break
                    ep += 4 + sz
            entries.append({
                "name": fname, "method": int(method), "flags": int(flags),
                "crc": int(crc), "csize": int(csize), "usize": int(usize),
                "lho": int(lho), "end_lho": 0,
            })
            pos += 46 + fn_len + ex_len + cm_len

        entries_by_lho = sorted(entries, key=lambda e: e["lho"])
        for i, e in enumerate(entries_by_lho):
            min_need = e["lho"] + 30 + e["csize"]
            if i + 1 < len(entries_by_lho):
                nl = entries_by_lho[i + 1]["lho"]
                e["end_lho"] = min(max(nl, min_need), self.total_size)
            else:
                bound = self.cd_off if self.cd_off >= min_need else self.total_size
                e["end_lho"] = min(max(bound, min_need), self.total_size)

        self.files = {}
        for e in entries:
            if not e["name"].endswith("/"):
                self.files[e["name"]] = e
        if self.verbose:
            print("RemoteZip index ready: %s -> %d files (zip %.2f GB, index parsed in %.1fs)" % (
                url.split("/")[-1], len(self.files), self.total_size / 1e9, time.time() - t0), flush=True)

    def read_member(self, entry_or_name):
        e = self.files[entry_or_name] if isinstance(entry_or_name, str) else entry_or_name
        return self.read_members([e])[e["name"]]

    def _resolve(self, entries_or_names):
        out = []
        seen = set()
        for x in entries_or_names:
            e = self.files[x] if isinstance(x, str) else x
            key = (e["lho"], e["name"])
            if key not in seen:
                seen.add(key)
                out.append(e)
        out.sort(key=lambda e: e["lho"])
        return out

    def _extract_from_span(self, e, span, span_s0):
        rel = e["lho"] - span_s0
        if rel < 0 or rel + 30 > len(span) or span[rel:rel + 4] != b"PK\x03\x04":
            raise IOError("Bad local header for %s (rel=%d)" % (e["name"], rel))
        fn_l, ex_l = struct.unpack_from("<HH", span, rel + 26)
        d0 = rel + 30 + fn_l + ex_l
        d1 = d0 + e["csize"]
        if d1 > len(span):
            raise IOError("Compressed data extends past fetched span for %s" % e["name"])
        comp = span[d0:d1]
        if e["method"] == 0:
            out = comp
        elif e["method"] == 8:
            out = zlib.decompress(comp, -15)
        else:
            raise IOError("Unsupported zip compression method %d for %s" % (e["method"], e["name"]))
        if e["usize"] and len(out) != e["usize"]:
            raise IOError("Uncompressed size mismatch for %s: %d vs %d" % (e["name"], len(out), e["usize"]))
        if (zlib.crc32(out) & 0xFFFFFFFF) != e["crc"]:
            raise IOError("CRC32 mismatch for %s" % e["name"])
        return out

    def read_members(self, entries_or_names, max_span_bytes=16 * 1024 * 1024,
                     merge_gap_bytes=4 * 1024 * 1024, max_workers=16, timeout=90.0):
        todo = self._resolve(entries_or_names)
        if not todo:
            return {}
        spans = []  # [s0, s1, [member_entries]]
        for e in todo:
            s0 = e["lho"]
            s1 = max(e["end_lho"], e["lho"] + 30 + e["csize"] + 64)
            if spans:
                cur = spans[-1]
                if (s0 - cur[1]) <= merge_gap_bytes and (max(cur[1], s1) - cur[0]) <= max_span_bytes:
                    cur[1] = max(cur[1], s1)
                    cur[2].append(e)
                    continue
            spans.append([s0, s1, [e]])

        sub_workers = max(1, min(4, 24 // max(1, min(len(spans), 16))))

        def _fetch_span(sp):
            s0, s1 = sp[0], sp[1]
            last_err = None
            for attempt in range(3):
                try:
                    if (s1 - s0) > 4 * 1024 * 1024:
                        data = http_range_get_large(self.url, s0, s1 - s0, chunk_bytes=4 * 1024 * 1024,
                                                    max_workers=sub_workers, timeout=timeout)
                    else:
                        data = http_range_get(self.url, s0, s1 - 1, timeout=timeout)
                    return data
                except Exception as ex:
                    last_err = ex
                    time.sleep(1.5 * (attempt + 1))
            raise RuntimeError("Span fetch failed %d-%d: %s" % (s0, s1, last_err))

        results = {}
        retry_members = []

        def _try_span(sp):
            try:
                return sp, _fetch_span(sp)
            except Exception:
                return sp, None

        if max_workers <= 1 or len(spans) == 1:
            span_out = [_try_span(sp) for sp in spans]
        else:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(spans))) as ex:
                span_out = list(ex.map(_try_span, spans))

        for sp, span_bytes in span_out:
            if span_bytes is None:
                retry_members.extend(sp[2])
                continue
            s0 = sp[0]
            for e in sp[2]:
                try:
                    results[e["name"]] = self._extract_from_span(e, span_bytes, s0)
                except Exception:
                    retry_members.append(e)
        # Retry individually with a freshly fetched exact span (covers rare overlap/range quirks
        # and failed spans); omit only members that still fail after 2 retries (callers handle
        # missing entries via .get / explicit checks so one bad member never aborts a batch).
        failed_final = 0
        for e in retry_members:
            s0 = e["lho"]
            s1 = max(e["end_lho"], e["lho"] + 30 + e["csize"] + 64)
            got = None
            for attempt in range(3):
                try:
                    data = http_range_get(self.url, s0, s1 - 1, timeout=timeout)
                    got = self._extract_from_span(e, data, s0)
                    break
                except Exception:
                    time.sleep(0.8 * (attempt + 1))
            if got is not None:
                results[e["name"]] = got
            else:
                failed_final += 1
        if failed_final:
            print("  [RemoteZip] %d/%d members unfetchable after retries (omitted)" % (
                failed_final, len(todo)), flush=True)
        return results


_SOF_MARKERS = set([0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF])


def jpeg_size_sof(jpg_bytes):
    """Pure-Python JPEG SOF parser -> (width, height) or None. Does not decode pixels."""
    b = jpg_bytes
    n = len(b)
    if n < 4 or b[0] != 0xFF or b[1] != 0xD8:
        return None
    i = 2
    while i + 4 <= n:
        if b[i] != 0xFF:
            i += 1
            continue
        while i < n and b[i] == 0xFF:
            i += 1
        if i + 3 > n:
            break
        marker = b[i]
        if marker in (0xD8, 0xD9, 0xDA, 0x01) or (0xD0 <= marker <= 0xD7):
            if marker in (0xD9, 0xDA):
                break
            i += 1
            continue
        seg_len = (b[i + 1] << 8) | b[i + 2]
        if seg_len < 2:
            return None
        if marker in _SOF_MARKERS:
            if i + 8 > n:
                return None
            h = (b[i + 4] << 8) | b[i + 5]
            w = (b[i + 6] << 8) | b[i + 7]
            return (int(w), int(h))
        i += 1 + seg_len
    return None


def decode_image_rgb(b):
    """Decode JPEG/PNG bytes -> HxWx3 uint8 RGB on Colab (cv2 preferred, PIL fallback)."""
    try:
        import cv2
        arr = np.frombuffer(b, dtype=np.uint8)
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is not None:
            return np.ascontiguousarray(im[:, :, ::-1], dtype=np.uint8)
    except Exception:
        pass
    from PIL import Image
    im = Image.open(io.BytesIO(b)).convert("RGB")
    return np.asarray(im, dtype=np.uint8)


def parallel_curl_download(pairs, max_workers=8):
    """pairs = [(url, dst_path), ...]. Downloads via curl to .part then atomic replace.
    Falls back to urllib if curl is unavailable. Returns list of downloaded paths."""
    todo = []
    for url, dst in pairs:
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            continue
        todo.append((url, dst))
    if not todo:
        return [dst for _, dst in pairs]
    use_curl = shutil.which("curl") is not None

    def _one(item):
        url, dst = item
        tmp = dst + ".part"
        t0 = time.time()
        if use_curl:
            cmd = ["curl", "-L", "--fail", "--retry", "5", "--retry-delay", "3",
                   "-C", "-", "-sS", "-o", tmp, url]
            subprocess.check_call(cmd)
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "carla-colab-builder/1.0"})
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1024 * 1024)
        sz = os.path.getsize(tmp)
        if sz <= 0:
            raise IOError("Downloaded empty file from %s" % url)
        os.replace(tmp, dst)
        return dst, sz, time.time() - t0

    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for dst, sz, dt in ex.map(_one, todo):
            done += 1
            print("  [%d/%d] %s: %.1f MiB in %.1fs" % (
                done, len(todo), os.path.basename(dst), sz / 1048576.0, dt), flush=True)
    return [dst for _, dst in pairs]

# =========================================================================
# Tick-aware chunking, balanced selection and bucket ordering (pure functions)
# =========================================================================

def extract_episode_chunks(seq_key, tick, steer, speed, tick_dt_s,
                           src_idx=0, ep_num=0, target_dt_s=TARGET_DT_S,
                           min_speed_kmh=MIN_SPEED_KMH, chunk_len=CHUNK_LEN,
                           min_chunk_mean_speed=MIN_CHUNK_MEAN_SPEED,
                           max_gap_seconds=1.2, max_span_factor=2.2):
    """Tick-aware non-overlapping chunk extractor.

    tick: int64 tick ids in units of tick_dt_s seconds (Source 1 frame ids, Source 2 row
    ticks, Source 3 saved stems). Rows are eligible when finite, |steer|<=1, speed>=min_speed.
    Consecutive eligible rows stay in the same segment iff 1 <= tick_diff <= max_gap_ticks
    (bridges Source 1's unrecorded 10-20 tick noise windows without merging across stops).
    Within each segment rows are thinned to >= STEP_TICKS ticks apart and cut into
    DISJOINT consecutive slices of chunk_len row positions."""
    tick = np.asarray(tick).reshape(-1).astype(np.int64)
    steer = np.asarray(steer).reshape(-1).astype(np.float64)
    speed = np.asarray(speed).reshape(-1).astype(np.float64)
    n = len(tick)
    if n < chunk_len or len(steer) != n or len(speed) != n or tick_dt_s <= 0:
        return []
    if not np.all(np.diff(tick) > 0):
        order = np.argsort(tick, kind="mergesort")
        if np.any(np.diff(tick[order]) <= 0):
            return []
        tick, steer, speed = tick[order], steer[order], speed[order]

    step_ticks = max(1, int(math.floor(float(target_dt_s) / float(tick_dt_s) + 0.5)))
    max_gap_ticks = max(step_ticks, int(math.floor(float(max_gap_seconds) / float(tick_dt_s) + 1e-6)))
    max_span_ticks = float((chunk_len - 1) * step_ticks) * float(max_span_factor) + step_ticks

    elig = np.isfinite(steer) & np.isfinite(speed) & (np.abs(steer) <= 1.0) & (speed >= min_speed_kmh)
    pos = np.flatnonzero(elig).astype(np.int64)
    if len(pos) < chunk_len:
        return []

    dframe = np.diff(tick[pos])
    breaks = np.where((dframe < 1) | (dframe > max_gap_ticks))[0] + 1
    segments = np.split(pos, breaks)

    chunks = []
    for seg in segments:
        if len(seg) < chunk_len:
            continue
        picked = []
        last_t = None
        for p in seg.tolist():
            t = int(tick[p])
            if last_t is None or t >= last_t + step_ticks:
                picked.append(p)
                last_t = t
        if len(picked) < chunk_len:
            continue
        for s0 in range(0, len(picked) - chunk_len + 1, chunk_len):
            cpos = np.asarray(picked[s0:s0 + chunk_len], dtype=np.int64)
            t_sel = tick[cpos]
            span_ticks = int(t_sel[-1] - t_sel[0])
            if span_ticks > max_span_ticks:
                continue
            cs = steer[cpos]
            cspd = speed[cpos]
            mean_spd = float(cspd.mean())
            if mean_spd < min_chunk_mean_speed:
                continue
            dt_eff = float(np.mean(np.diff(t_sel)) * float(tick_dt_s)) if chunk_len > 1 else float(tick_dt_s)
            chunks.append({
                "src_idx": int(src_idx),
                "seq_key": str(seq_key),
                "ep": int(ep_num),
                "pos": cpos,
                "steer": cs.astype(np.float32),
                "speed": cspd.astype(np.float32),
                "tick": t_sel.astype(np.int64),
                "tick_dt_s": float(tick_dt_s),
                "step_ticks": int(step_ticks),
                "dt_eff_s": dt_eff,
                "t_span_s": float(span_ticks * float(tick_dt_s)),
                "mas": float(np.mean(np.abs(cs))),
                "mean_s": float(cs.mean()),
                "l_frac": float((cs < -0.04).mean()),
                "r_frac": float((cs > 0.04).mean()),
                "s_frac": float((np.abs(cs) <= 0.04).mean()),
                "mean_spd": mean_spd,
            })
    return chunks


def select_balanced_chunks(candidates, n_total, seed=BUILD_SEED,
                           tier_fracs=(TIER_A_FRAC, TIER_B_FRAC, 1.0 - TIER_A_FRAC - TIER_B_FRAC),
                           span_weight=0.0):
    """Pick up to n_total chunks balanced across steer tiers A/B/C and sequence-neutral,
    strongly preferring 1 chunk per distinct sequence (cap schedule 1,2,3,4,8,...).
    When span_weight > 0, prefer tighter row_span chunks (fewer 89-row HDF5 slabs)."""
    rng = np.random.RandomState(seed)
    n_total = min(int(n_total), len(candidates))
    if n_total <= 0:
        return [], {"tiers": {"A": 0, "B": 0, "C": 0}, "episodes_used": 0, "unique_sequences": 0, "max_per_ep": 0}

    nA = int(round(n_total * tier_fracs[0]))
    nB = int(round(n_total * tier_fracs[1]))
    nC = max(0, n_total - nA - nB)
    while nA + nB + nC > n_total:
        if nC > 0:
            nC -= 1
        elif nA >= nB and nA > 0:
            nA -= 1
        else:
            nB -= 1
    targets = {"A": nA, "B": nB, "C": nC}

    pools = {"A": [], "B": [], "C": []}
    for idx, ch in enumerate(candidates):
        pools[_tier_name(ch)].append(idx)
    for t in ("A", "B", "C"):
        rng.shuffle(pools[t])

    def _sk(ch):
        return str(ch.get("seq_key", ch.get("ep", 0)))

    chosen_ids = set()
    chosen = []
    seq_counts = {}
    t_count = {"A": 0, "B": 0, "C": 0}
    t_sum = {"A": 0.0, "B": 0.0, "C": 0.0}

    for cap in (1, 2, 3, 4, 8, 10 ** 9):
        made_progress = True
        while made_progress and len(chosen) < n_total:
            made_progress = False
            # Order tiers by largest unfilled fraction
            order_t = sorted(("A", "B", "C"),
                             key=lambda t: -(targets[t] - t_count[t]) / float(max(1, targets[t])))
            for t in order_t:
                if len(chosen) >= n_total:
                    break
                # Try to fill target tier, but never leave quota unfilled at final cap
                if t_count[t] >= targets[t] and cap < 10 ** 8:
                    continue
                avail = []
                for ci in pools[t]:
                    if ci in chosen_ids:
                        continue
                    sk = _sk(candidates[ci])
                    if seq_counts.get(sk, 0) >= cap:
                        continue
                    avail.append(ci)
                if not avail:
                    continue
                avail_ms = np.array([candidates[i]["mean_s"] for i in avail], dtype=np.float64)
                avail_sc = np.array([seq_counts.get(_sk(candidates[i]), 0) for i in avail], dtype=np.float64)
                run_avg = (t_sum[t] + avail_ms) / float(t_count[t] + 1)
                score = 2.0 * np.abs(run_avg) + 0.10 * avail_sc + rng.uniform(0.0, 0.05, size=len(avail))
                if span_weight > 0.0:
                    avail_rs = np.array([float(candidates[i].get("row_span", 0.0))
                                         for i in avail], dtype=np.float64)
                    score = score + span_weight * np.minimum(avail_rs, 600.0)
                best = avail[int(np.argmin(score))]
                ch = candidates[best]
                chosen_ids.add(best)
                chosen.append(ch)
                sk = _sk(ch)
                seq_counts[sk] = seq_counts.get(sk, 0) + 1
                t_count[t] += 1
                t_sum[t] += float(ch["mean_s"])
                made_progress = True

    info = {
        "tiers": dict(t_count),
        "tier_targets": dict(targets),
        "episodes_used": len(seq_counts),
        "unique_sequences": len(seq_counts),
        "max_per_ep": max(seq_counts.values()) if seq_counts else 0,
    }
    return chosen, info


def compute_source_quotas(avail_counts, total_chunks, weights=SOURCE_WEIGHTS, unit=3):
    """Per-source chunk quotas that are multiples of unit (3) and sum to total_chunks (120).
    Each source is capped at ~80% of its candidate pool (so pixel verification keeps backup
    candidates for dark/corrupt substitution) and given >= unit chunks; deficit from capped
    sources is redistributed to sources with spare capacity."""
    n_src = len(avail_counts)
    # Cap each source's quota at ~80% of its candidate pool (rounded to `unit`) so pixel
    # verification always keeps backup candidates to substitute bad/dark chunks. Sources
    # with few candidates only reduce their own quota; surplus is redistributed below.
    caps = []
    for a in avail_counts:
        a = int(a)
        if a < unit:
            caps.append(0)
        else:
            c = (int(a * 0.8) // unit) * unit
            caps.append(min(a, max(unit, c)))
    total_chunks = int((int(total_chunks) // unit) * unit)
    q = [int(round(total_chunks * float(w) / unit)) * unit for w in weights[:n_src]]
    while sum(q) > total_chunks:
        i = max(range(n_src), key=lambda k: q[k])
        q[i] -= unit
    while sum(q) < total_chunks:
        i = min(range(n_src), key=lambda k: q[k])
        q[i] += unit
    q = [min(q[i], caps[i]) for i in range(n_src)]
    # Guarantee every source with enough candidates gets at least `unit` chunks
    for i in range(n_src):
        if q[i] < unit and caps[i] >= unit:
            donor = max((k for k in range(n_src) if k != i and q[k] >= 2 * unit),
                        key=lambda k: q[k], default=None)
            if donor is not None:
                q[donor] -= unit
            q[i] = unit
    # Redistribute remaining deficit in multiples of unit to sources with spare capacity
    while sum(q) < total_chunks:
        spare = [(caps[i] - q[i], i) for i in range(n_src) if caps[i] - q[i] >= unit]
        if not spare:
            raise RuntimeError("Insufficient candidate chunks to reach total=%d (avail=%s caps=%s)" % (
                total_chunks, avail_counts, caps))
        _, i = max(spare)
        room = ((caps[i] - q[i]) // unit) * unit
        give = min(total_chunks - sum(q), room)
        q[i] += give
    assert sum(q) == total_chunks and all(x % unit == 0 for x in q) and all(x >= unit for x in q), (q, caps)
    return q


def assign_chunks_to_buckets(chosen, n_buckets=3, seed=BUILD_SEED):
    """Shuffle and deal round-robin into n_buckets lists, then order global block slots
    (bucket 0 slots 0..k-1, then bucket 1, then bucket 2) so adjacent blocks never share
    seq_key and rarely share source. Every 150-row slice of an output cam array = 1 block."""
    n = len(chosen)
    if n % n_buckets != 0:
        raise ValueError("len(chosen)=%d must be divisible by n_buckets=%d" % (n, n_buckets))
    n_per_b = n // n_buckets
    rng = np.random.RandomState(seed + 101)
    shuffled = [chosen[int(i)] for i in rng.permutation(n)]
    raw_buckets = [shuffled[b::n_buckets] for b in range(n_buckets)]

    remaining = [list(b) for b in raw_buckets]
    ordered = [[] for _ in range(n_buckets)]
    prev_seq = None
    prev_src = None
    for g in range(n):
        b = g // n_per_b
        rem = remaining[b]
        best_j, best_score = 0, None
        for j, ch in enumerate(rem):
            sk = str(ch["seq_key"])
            same_seq_rem = sum(1 for x in rem if str(x["seq_key"]) == sk)
            pen_seq = 10000.0 if sk == prev_seq else 0.0
            pen_src = 4.0 if int(ch["src_idx"]) == prev_src else 0.0
            sc = pen_seq + pen_src + 0.3 * (same_seq_rem - 1) + float(rng.uniform(0.0, 1.0))
            if best_score is None or sc < best_score:
                best_score, best_j = sc, j
        ch = rem.pop(best_j)
        ordered[b].append(ch)
        prev_seq = str(ch["seq_key"])
        prev_src = int(ch["src_idx"])

    block_seq_keys = [str(ch["seq_key"]) for b in ordered for ch in b]
    adj_same = sum(1 for i in range(1, len(block_seq_keys)) if block_seq_keys[i] == block_seq_keys[i - 1])
    info = {
        "n_blocks": int(n),
        "n_per_bucket": int(n_per_b),
        "unique_seq_keys": len(set(block_seq_keys)),
        "adjacent_same_seq_blocks": int(adj_same),
        "bucket_source_counts": [
            {str(s): sum(1 for ch in b if int(ch["src_idx"]) == s) for s in (0, 1, 2)}
            for b in ordered
        ],
    }
    return ordered, info

# =========================================================================
# Canonical camera alignment (pinhole rotation homography) and flow sign check
# =========================================================================

_CANON_MAP_CACHE = {}


def _intrinsics_matrix(w, h, fov_h_deg):
    f = (float(w) * 0.5) / math.tan(math.radians(float(fov_h_deg) * 0.5))
    return np.array([[f, 0.0, float(w) * 0.5],
                     [0.0, f, float(h) * 0.5],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def src_to_canonical_homography(src_w, src_h, src_fov_h, src_pitch_deg):
    """H mapping source homogeneous pixel coords -> canonical pixel coords.
    CARLA pitch: negative = tilted down. Camera basis in world (x fwd, y right, z up):
      F(p)=(cos p,0,sin p), R=(0,1,0), D(p)=(sin p,0,-cos p).
    Source ray (X_s,Y_s,Z_s) -> target ray (X_t,Y_t,Z_t) for Delta=p_s-p_t (rad):
      X_t = X_s;  Y_t = Y_s cos(D) - Z_s sin(D);  Z_t = Y_s sin(D) + Z_s cos(D).
    Verified: source pitch 0 deg horizon ray maps to canonical row 100-144*tan(15)=61.42."""
    k_s = _intrinsics_matrix(src_w, src_h, src_fov_h)
    k_t = _intrinsics_matrix(SRC_W, SRC_H, FOV)
    d = math.radians(float(src_pitch_deg) - float(CAM_PITCH))
    c, s = math.cos(d), math.sin(d)
    r = np.array([[1.0, 0.0, 0.0],
                  [0.0, c, -s],
                  [0.0, s, c]], dtype=np.float64)
    return k_t.dot(r).dot(np.linalg.inv(k_s))


def canonical_grid_source_pixels():
    """Exact canonical pixel coordinates sampled by to_model_input_batch (crop then nearest resize)."""
    parts = str(CROP).split(":")
    top, bottom = int(parts[0]), int(parts[1])
    end = SRC_H - bottom if bottom > 0 else SRC_H
    hc, wc = end - top, SRC_W
    ys_c = top + np.clip(((np.arange(IN_H) + 0.5) * (hc / float(IN_H)) - 0.5).astype(np.int32), 0, hc - 1)
    xs_c = np.clip(((np.arange(IN_W) + 0.5) * (wc / float(IN_W)) - 0.5).astype(np.int32), 0, wc - 1)
    return xs_c.astype(np.float64), ys_c.astype(np.float64)


def compute_canonical_maps(src_h, src_w, fov_s, pitch_s):
    """Return (map_u, map_v, valid_mask) of shape (IN_H, IN_W) giving float source pixel
    coordinates (and coverage validity) for each output pixel of the 66x200 model input."""
    key = (int(src_h), int(src_w), round(float(fov_s), 3), round(float(pitch_s), 3))
    if key in _CANON_MAP_CACHE:
        return _CANON_MAP_CACHE[key]
    Hs, Ws = int(src_h), int(src_w)
    xs_c, ys_c = canonical_grid_source_pixels()
    uc, vc = np.meshgrid(xs_c, ys_c)
    h_t2s = np.linalg.inv(src_to_canonical_homography(Ws, Hs, fov_s, pitch_s))
    ones = np.ones_like(uc)
    pts = np.vstack([uc.ravel(), vc.ravel(), ones.ravel()])
    sp = h_t2s.dot(pts)
    denom = sp[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        us = sp[0] / denom
        vs = sp[1] / denom
    map_u = us.reshape(IN_H, IN_W)
    map_v = vs.reshape(IN_H, IN_W)
    valid = ((denom.reshape(IN_H, IN_W) > 1e-6) & np.isfinite(map_u) & np.isfinite(map_v)
             & (map_u >= 0.0) & (map_u <= Ws - 1.0) & (map_v >= 0.0) & (map_v <= Hs - 1.0))
    out = (map_u.astype(np.float64), map_v.astype(np.float64), valid)
    _CANON_MAP_CACHE[key] = out
    return out


def warp_batch_to_model_input(rgb4d, fov_s, pitch_s):
    """Map source RGB uint8 batch (B,Hs,Ws,3) -> canonical model input (B,66,200,3) uint8.
    Exact to_model_input_batch on Source 1 geometry; bilinear homography warp + neutral
    127 fill outside source FOV otherwise."""
    img = np.asarray(rgb4d, dtype=np.uint8)
    if img.ndim != 4 or img.shape[3] != 3:
        raise ValueError("Expected (B,H,W,3) uint8 batch, got %s" % (img.shape,))
    h0, w0 = int(img.shape[1]), int(img.shape[2])
    if (h0 == SRC_H and w0 == SRC_W and abs(float(fov_s) - FOV) < 1e-3
            and abs(float(pitch_s) - CAM_PITCH) < 1e-3):
        return to_model_input_batch(img, src_w=SRC_W, src_h=SRC_H, crop_str=CROP, in_w=IN_W, in_h=IN_H)

    map_u, map_v, valid = compute_canonical_maps(h0, w0, fov_s, pitch_s)
    u0 = np.clip(np.floor(map_u).astype(np.int32), 0, w0 - 1)
    v0 = np.clip(np.floor(map_v).astype(np.int32), 0, h0 - 1)
    u1 = np.minimum(u0 + 1, w0 - 1)
    v1 = np.minimum(v0 + 1, h0 - 1)
    du = (map_u - u0).astype(np.float32)[None, :, :, None]
    dv = (map_v - v0).astype(np.float32)[None, :, :, None]
    f = img.astype(np.float32)
    top = (1.0 - du) * f[:, v0, u0, :] + du * f[:, v0, u1, :]
    bot = (1.0 - du) * f[:, v1, u0, :] + du * f[:, v1, u1, :]
    out_f = (1.0 - dv) * top + dv * bot
    out = np.clip(np.rint(out_f), 0.0, 255.0).astype(np.uint8)
    out[:, ~valid] = 127
    return np.ascontiguousarray(out, dtype=np.uint8)


def fft_shift_dx(gray_a, gray_b):
    """Horizontal shift dx in pixels such that gray_b is gray_a shifted by +dx to the right.
    Positive dx = scene content moved right in image. Phase cross-correlation with Hann
    window and parabolic sub-pixel peak interpolation (helps slower 4 Hz sources)."""
    h, w = gray_a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    a = (gray_a - gray_a.mean()) * win
    b = (gray_b - gray_b.mean()) * win
    fa = np.fft.fft2(a)
    fb = np.fft.fft2(b)
    cross = np.conj(fa) * fb
    cross /= (np.abs(cross) + 1e-8)
    r = np.real(np.fft.ifft2(cross))
    peak = int(np.argmax(r))
    dy_idx, dx_idx = divmod(peak, w)
    dx = float(dx_idx if dx_idx <= w // 2 else dx_idx - w)
    xm = (dx_idx - 1) % w
    xp = (dx_idx + 1) % w
    y0 = float(r[dy_idx, xm])
    y1 = float(r[dy_idx, dx_idx])
    y2 = float(r[dy_idx, xp])
    denom = y0 - 2.0 * y1 + y2
    if denom < -1e-12:
        delta = 0.5 * (y0 - y2) / denom
        if -0.5 <= delta <= 0.5:
            dx += delta
    return dx


def visual_steer_sign_check(images_u8, steer, chunk_dts=None, block_len=CHUNK_LEN,
                            max_pairs=400, row_band=(10, 46), target_sep_s=0.5,
                            chunk_times_s=None):
    """Verify steering sign from camera motion on COVERED rows row_band (default 10:46):
    steering left (steer<0) yaws car left -> scene moves RIGHT (dx>0) -> corr(steer, dx) < 0.
    images_u8: 4D uint8 array (M,66,200,3) OR list of per-chunk (chunk_len,66,200,3) arrays.
    steer: flat steering array of length M (or sum of chunk lengths).
    chunk_dts: per-chunk effective seconds/row (used when chunk_times_s is None).
    chunk_times_s: optional per-chunk list of 1-D timestamp arrays in SECONDS (or flat array of
    length M). When given, pairs row i with same-chunk j minimizing |dt_pair - target_sep_s|,
    skipping pairs with dt_pair < 0.35*target_sep_s or > 1.8*target_sep_s (skips red-light jumps)."""
    if isinstance(images_u8, np.ndarray):
        starts = [i * block_len for i in range(int(math.ceil(images_u8.shape[0] / float(block_len))))]
        lens = [min(block_len, images_u8.shape[0] - s) for s in starts]
        n_chunks = len(starts)
        total = images_u8.shape[0]

        def _gray(i):
            return images_u8[i, row_band[0]:row_band[1], :].astype(np.float32).mean(axis=2)

        row_chunk = np.arange(total, dtype=np.int64) // block_len
    else:
        lens = [len(x) for x in images_u8]
        starts = [0]
        for L in lens:
            starts.append(starts[-1] + L)
        total = starts[-1]
        n_chunks = len(lens)
        row_chunk = np.zeros(total, dtype=np.int64)
        for k, L in enumerate(lens):
            row_chunk[starts[k]:starts[k] + L] = k

        def _gray(i):
            k = int(row_chunk[i])
            return images_u8[k][i - starts[k], row_band[0]:row_band[1], :].astype(np.float32).mean(axis=2)

    steer = np.asarray(steer, dtype=np.float64).reshape(-1)
    if len(steer) != total:
        raise ValueError("len(steer)=%d != total images %d" % (len(steer), total))
    if chunk_dts is None:
        chunk_dts = [0.10] * n_chunks
    elif np.isscalar(chunk_dts):
        chunk_dts = [float(chunk_dts)] * n_chunks
    else:
        chunk_dts = [float(d) for d in chunk_dts]
    if len(chunk_dts) != n_chunks:
        raise ValueError("chunk_dts len %d != n_chunks %d" % (len(chunk_dts), n_chunks))

    row_dt = np.array([max(1e-3, chunk_dts[int(c)]) for c in row_chunk], dtype=np.float64)
    row_step = np.maximum(1, np.minimum(60, np.rint(target_sep_s / row_dt).astype(np.int64)))

    times_per_chunk = None
    pair_j_map = {}
    pair_dt_map = {}
    if chunk_times_s is not None:
        if isinstance(chunk_times_s, (list, tuple)) and len(chunk_times_s) == n_chunks and (
                n_chunks == 0 or hasattr(chunk_times_s[0], "__len__")):
            times_per_chunk = [np.asarray(t, dtype=np.float64).reshape(-1) for t in chunk_times_s]
        else:
            flat_t = np.asarray(chunk_times_s, dtype=np.float64).reshape(-1)
            if len(flat_t) != total:
                raise ValueError("flat chunk_times_s len %d != total %d" % (len(flat_t), total))
            times_per_chunk = [flat_t[starts[k]:starts[k] + lens[k]] for k in range(n_chunks)]
        for k, tarr in enumerate(times_per_chunk):
            if len(tarr) != lens[k]:
                raise ValueError("chunk_times_s[%d] len %d != chunk len %d" % (k, len(tarr), lens[k]))

    dt_lo = 0.35 * float(target_sep_s)
    dt_hi = 1.8 * float(target_sep_s)
    cand_l, cand_r, cand_all = [], [], []
    for i in range(total):
        if times_per_chunk is not None:
            k = int(row_chunk[i])
            li = i - starts[k]
            tarr = times_per_chunk[k]
            if li >= len(tarr):
                continue
            dt_vec = tarr - tarr[li]
            local_idx = np.arange(len(tarr))
            mask = (local_idx > li) & (dt_vec >= dt_lo) & (dt_vec <= dt_hi)
            cand_local = np.flatnonzero(mask)
            if len(cand_local) == 0:
                continue
            dts_c = dt_vec[cand_local]
            best = cand_local[int(np.argmin(np.abs(dts_c - float(target_sep_s))))]
            j = starts[k] + int(best)
            pair_j_map[i] = j
            pair_dt_map[i] = float(tarr[int(best)] - tarr[li])
        else:
            j = i + int(row_step[i])
            if j >= total or row_chunk[j] != row_chunk[i]:
                continue
        s = float(steer[i])
        if s <= -0.05:
            cand_l.append(i)
        elif s >= 0.05:
            cand_r.append(i)
        cand_all.append(i)

    rng = np.random.RandomState(BUILD_SEED + 7)
    picked = set()
    for pool, quota in ((cand_l, max_pairs // 2), (cand_r, max_pairs // 2)):
        if not pool:
            continue
        arr = np.array(pool, dtype=np.int64)
        if len(arr) > quota:
            sel = rng.choice(arr, size=quota, replace=False)
            picked.update(int(x) for x in sel)
        else:
            picked.update(int(x) for x in arr)
    if len(picked) < max_pairs:
        extra = np.array([i for i in cand_all if i not in picked], dtype=np.int64)
        if len(extra):
            take = min(max_pairs - len(picked), len(extra))
            sel = rng.choice(extra, size=take, replace=False)
            picked.update(int(x) for x in sel)
    picked_list = sorted(picked)

    gcache = {}
    steers_v, dxs_v, dts_used = [], [], []
    for i in picked_list:
        j = pair_j_map[i] if times_per_chunk is not None else i + int(row_step[i])
        if i not in gcache:
            gcache[i] = _gray(i)
        if j not in gcache:
            gcache[j] = _gray(j)
        dx = fft_shift_dx(gcache[i], gcache[j])
        steers_v.append(steer[i])
        dxs_v.append(dx)
        dts_used.append(float(pair_dt_map[i]) if times_per_chunk is not None else float(row_dt[i] * row_step[i]))

    steers_a = np.array(steers_v, dtype=np.float64)
    dxs_a = np.array(dxs_v, dtype=np.float64)
    if len(steers_a) >= 10 and steers_a.std() > 1e-6 and dxs_a.std() > 1e-6:
        corr = float(np.corrcoef(steers_a, dxs_a)[0, 1])
    else:
        corr = 0.0
    if not np.isfinite(corr):
        corr = 0.0
    left_dx = dxs_a[steers_a < -0.05]
    right_dx = dxs_a[steers_a > 0.05]
    return {
        "n_pairs": int(len(steers_a)),
        "n_left": int(len(left_dx)),
        "n_right": int(len(right_dx)),
        "median_dx_when_left_steer": float(np.median(left_dx)) if len(left_dx) else None,
        "median_dx_when_right_steer": float(np.median(right_dx)) if len(right_dx) else None,
        "median_pair_dt_s": float(np.median(dts_used)) if dts_used else None,
        "row_band": [int(row_band[0]), int(row_band[1])],
        "corr_steer_vs_dx": corr,
        "sign_consistent": bool(len(steers_a) >= 20 and corr < -0.10),
        "uses_chunk_times_s": bool(times_per_chunk is not None),
    }

# =========================================================================
# Source 1 adapter: nightmare-nectarine/segmentation-carla-driving
# =========================================================================

def _merge_exact_byte_intervals(intervals, gap_bytes=8192, max_span_bytes=4 * 1024 * 1024,
                                piece_bytes=2 * 1024 * 1024):
    """Merge sorted [(start, end_excl), ...] exact HDF5 chunk byte intervals only across
    tiny gaps (never pull 2 MiB of unrelated chunks). Return (merged_spans, pieces) where
    every piece is <= piece_bytes so 16 HTTP streams can fetch one 89-row slab in parallel."""
    ivs = sorted((int(s), int(e)) for s, e in intervals if int(e) > int(s))
    merged = []
    for s, e in ivs:
        if merged and s - merged[-1][1] <= gap_bytes and e - merged[-1][0] <= max_span_bytes:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    pieces = []
    for s, e in merged:
        off = s
        while off < e:
            ee = min(e, off + int(piece_bytes))
            if ee > off:
                pieces.append((off, ee))
            off = ee
    return [(s, e) for s, e in merged], pieces


def _assemble_slab_from_ranges(slab, entries, pieces_data, tile_dims):
    """Fill a uint8 slab (nrows,H,W,C) from raw uncompressed HDF5 tile bytes.
    entries = [(byte_start, byte_end_excl, row_off, h, w, c, expected_len), ...].
    pieces_data = {(piece_start, piece_end_excl): bytes} fetched in parallel."""
    cr, ch, cw, cc = [int(x) for x in tile_dims]
    piece_list = sorted(pieces_data.items())
    for s, e, r_off, h, w, c, exp in entries:
        parts = []
        pos = s
        for (p0, p1), buf in piece_list:
            if p1 <= pos:
                continue
            if p0 >= e:
                break
            a = max(pos, p0)
            b = min(e, p1)
            parts.append(buf[a - p0:b - p0])
            pos = b
            if pos >= e:
                break
        raw = b"".join(parts)
        # A partial edge chunk may be stored either at its exact used size or at the
        # full allocated chunk size; in the latter case trailing bytes are padding.
        if len(raw) < int(exp):
            raise IOError("Exact HDF5 tile short read: got %d expected %d" % (len(raw), int(exp)))
        raw = raw[:int(exp)]
        nr = min(cr, int(slab.shape[0]) - int(r_off))
        nh = min(ch, int(slab.shape[1]) - int(h))
        nw = min(cw, int(slab.shape[2]) - int(w))
        nc = min(cc, int(slab.shape[3]) - int(c))
        if nr <= 0 or nh <= 0 or nw <= 0 or nc <= 0 or nr * nh * nw * nc != int(exp):
            raise IOError("Exact HDF5 tile size mismatch: %s vs exp %d" % ((nr, nh, nw, nc), int(exp)))
        arr = np.frombuffer(raw, dtype=slab.dtype).reshape(nr, nh, nw, nc)
        slab[int(r_off):int(r_off) + nr, int(h):int(h) + nh,
             int(w):int(w) + nw, int(c):int(c) + nc] = arr


class Source1Adapter(object):
    source_idx = 0
    source_short = "seg_carla_hdf5"
    source_name = "nightmare-nectarine/segmentation-carla-driving"

    def __init__(self, ep_source, pre_meta=None):
        self.ep_source = ep_source
        self.pre_meta = dict(pre_meta or {})
        self._rgb_http_failures = {}
        # Exact-chunk reader state (main thread only for h5py; HTTP workers never touch h5py)
        self._exact_handles = OrderedDict()   # ep_num -> (hf, fobj), small LRU
        self._slab_cache = OrderedDict()      # (ep_num, r0) -> ndarray (nrows,H,W,C) uint8
        self._slab_max_items = 12             # ~184 MiB at 89x200x288x3 per slab
        self._slab_bytes_fetched = 0
        self._slab_http_calls = 0
        self._slabs_fetched = 0
        self._exact_fail_episodes = set()

    def _fetch_meta_safe(self, ep_num):
        try:
            meta, layout, dt = self.ep_source.read_metadata(int(ep_num))
            return int(ep_num), meta, layout, dt, None
        except Exception as e:
            return int(ep_num), None, None, 0.0, str(e)[:220]

    def scan_candidates(self, quota_target, max_eps=MAX_EPISODES_TO_SCAN):
        t0 = time.time()
        ep_metas_hlc = []
        order = interleaved_episode_order(max_ep=min(max_eps, 64), total_available=64)
        deadline = t0 + MAX_SCAN_SECONDS_SRC1

        # 1. Parallel metadata read across episodes (each worker opens its OWN ParallelRangeFile
        #    and h5py.File; h5py C calls serialize on h5py's internal lock; block fetches parallelize).
        metas_by_ep = {}
        layout_by_ep = {}
        for ep in order:
            if ep in self.pre_meta:
                m, l = self.pre_meta[ep]
                metas_by_ep[int(ep)] = m
                layout_by_ep[int(ep)] = l

        todo = [ep for ep in order if ep not in metas_by_ep]
        print("[Source 1] Parallel metadata scan of up to %d episodes (%d to fetch, 8 workers)..." % (
            len(order), len(todo)), flush=True)
        fetch_errors = 0
        for b0 in range(0, len(todo), 16):
            if time.time() > deadline and len(metas_by_ep) >= 24:
                print("[Source 1] Scan time budget reached after %d episodes metadata" % len(metas_by_ep), flush=True)
                break
            batch = todo[b0:b0 + 16]
            with ThreadPoolExecutor(max_workers=8) as ex:
                for ep, meta, layout, dt, err in ex.map(self._fetch_meta_safe, batch):
                    if err is not None:
                        fetch_errors += 1
                        if fetch_errors <= 6:
                            print("  episode_%d metadata read failed: %s" % (ep, err), flush=True)
                        continue
                    self.pre_meta[ep] = (meta, layout)
                    metas_by_ep[ep] = meta
                    layout_by_ep[ep] = layout
            print("  [Source 1] metadata fetched for %d/%d episodes (%.1fs)" % (
                len(metas_by_ep), len(order), time.time() - t0), flush=True)

        # Validate rgb layout and keep interleaved episode ordering
        valid_eps = []
        scanned = 0
        for ep in order:
            ep = int(ep)
            if ep not in metas_by_ep:
                continue
            scanned += 1
            layout = layout_by_ep[ep]
            if tuple(layout.get("rgb_shape_tail", (SRC_H, SRC_W, 3))) != (SRC_H, SRC_W, 3):
                print("  episode_%d unexpected rgb shape %s - skipped" % (ep, layout.get("rgb_shape_tail")), flush=True)
                continue
            meta = metas_by_ep[ep]
            frame = meta["frame"]
            hlc = meta.get("hlc", np.zeros(len(frame), dtype=np.int64))
            ep_metas_hlc.append({"frame": frame, "steer": meta["steer"], "hlc": hlc})
            valid_eps.append(ep)

        # 2. Pass 1 + overlap-safe relax passes on CACHED metadata (zero extra network)
        candidates = []
        used_pos_by_seq = {}
        seq_keys_by_ep = {ep: "s1_ep%03d" % int(ep) for ep in valid_eps}

        def _run_pass(min_sp, min_msp, max_gap_s, max_span_f, label, target_dt_s=TARGET_DT_S):
            added = 0
            for ep in valid_eps:
                meta = metas_by_ep[ep]
                seq_key = seq_keys_by_ep[ep]
                sset = used_pos_by_seq.setdefault(seq_key, set())
                # Remove already-chosen row positions BEFORE slicing into 150-row chunks so
                # relax passes fill the unused gaps instead of slicing from 0 and colliding
                # with pass-1 windows. Map filtered indices back to original row positions.
                if sset:
                    keep = np.ones(len(meta["frame"]), dtype=bool)
                    for p in sset:
                        if 0 <= p < len(keep):
                            keep[p] = False
                    orig_idx = np.flatnonzero(keep).astype(np.int64)
                else:
                    orig_idx = None
                if orig_idx is not None and len(orig_idx) < CHUNK_LEN:
                    continue
                if orig_idx is not None:
                    chs_sub = extract_episode_chunks(
                        seq_key=seq_key, tick=meta["frame"][orig_idx], steer=meta["steer"][orig_idx],
                        speed=meta["speed"][orig_idx], tick_dt_s=0.05, src_idx=0, ep_num=int(ep),
                        target_dt_s=target_dt_s, min_speed_kmh=min_sp, min_chunk_mean_speed=min_msp,
                        max_gap_seconds=max_gap_s, max_span_factor=max_span_f,
                    )
                    chs = []
                    for c0 in chs_sub:
                        c = dict(c0)
                        c["pos"] = orig_idx[np.asarray(c0["pos"], dtype=np.int64)]
                        chs.append(c)
                else:
                    chs = extract_episode_chunks(
                        seq_key=seq_key, tick=meta["frame"], steer=meta["steer"], speed=meta["speed"],
                        tick_dt_s=0.05, src_idx=0, ep_num=int(ep), target_dt_s=target_dt_s,
                        min_speed_kmh=min_sp, min_chunk_mean_speed=min_msp,
                        max_gap_seconds=max_gap_s, max_span_factor=max_span_f,
                    )
                for c in chs:
                    cp = [int(p) for p in c["pos"].tolist()]
                    if any(p in sset for p in cp):
                        continue
                    c["row_span"] = int(max(cp) - min(cp)) + 1
                    candidates.append(c)
                    added += 1
                    for p in cp:
                        sset.add(p)
            print("[Source 1] %s -> +%d candidates (total %d, %.1fs)" % (
                label, added, len(candidates), time.time() - t0), flush=True)

        _run_pass(MIN_SPEED_KMH, MIN_CHUNK_MEAN_SPEED, 1.2, 2.2, "pass1 (strict)", target_dt_s=TARGET_DT_S)
        target_pool = max(SRC1_TARGET_CANDIDATES, int(quota_target) * 4)
        # Relax passes use native 20 Hz target_dt_s=0.05 (step_ticks=1 -> 150 rows span ~7.5s
        # instead of 15s), finding non-overlapping 150-row chunks between strict-pass windows
        # and inside shorter moving segments. All on cached metadata (zero extra network).
        for label, min_sp, min_msp, mg, msf, tdt in (
                ("relax1", 5.0, 7.0, 2.0, 2.5, 0.05),
                ("relax2", 4.0, 5.5, 3.0, 3.0, 0.05),
                ("relax3", 3.0, 4.5, 4.5, 4.0, 0.05),
                ("relax4", 2.5, 4.0, 6.0, 5.0, 0.05)):
            if len(candidates) >= target_pool:
                break
            _run_pass(min_sp, min_msp, mg, msf, label, target_dt_s=tdt)

        seq_registry = {}
        for ep in valid_eps:
            sk = seq_keys_by_ep[ep]
            if sk not in used_pos_by_seq:
                continue
            seq_registry[sk] = {
                "seq_key": sk, "src_idx": 0, "ep": int(ep),
                "tick_dt_s": 0.05, "fov": FOV, "pitch": CAM_PITCH,
                "src_w": SRC_W, "src_h": SRC_H, "n_rows": int(metas_by_ep[ep]["N"]),
                "force_local": False,
            }
        ep_with_cands = len(seq_registry)
        hlc_check = check_hlc_steer_sign(ep_metas_hlc)
        print("[Source 1] HLC advisory check (1=L,2=R upcoming maneuver vs current steer): %s" % json.dumps(hlc_check), flush=True)
        stats = {
            "episodes_scanned": scanned,
            "episodes_with_candidates": ep_with_cands,
            "candidate_chunks": len(candidates),
            "metadata_fetch_errors": fetch_errors,
            "scan_seconds": round(time.time() - t0, 1),
            "hlc_check_advisory": hlc_check,
        }
        print("[Source 1] Scan summary: %s" % json.dumps({k: v for k, v in stats.items() if k != "hlc_check_advisory"}), flush=True)
        return candidates, seq_registry, stats

    def _close_exact_handles(self, keep_ep=None, max_open=3):
        for ep in list(self._exact_handles.keys()):
            if ep == keep_ep:
                continue
            if len(self._exact_handles) <= max_open:
                break
            hf, fobj = self._exact_handles.pop(ep)
            try:
                hf.close()
            except Exception:
                pass
            try:
                fobj.close()
            except Exception:
                pass

    def _get_exact_handle(self, ep_num):
        ep_num = int(ep_num)
        if ep_num in self._exact_handles:
            self._exact_handles.move_to_end(ep_num)
            return self._exact_handles[ep_num]
        self._close_exact_handles(keep_ep=ep_num)
        url = _repo_file_url(ep_num)
        fobj = ParallelRangeFile(url, block_size=256 * 1024,
                                 max_cache_bytes=64 * 1024 * 1024, max_workers=8, timeout=90.0)
        try:
            hf = h5py.File(fobj, "r")
        except Exception:
            fobj.close()
            raise
        self._exact_handles[ep_num] = (hf, fobj)
        return hf, fobj

    def _fetch_exact_slab(self, ep_num, r0, hf, ds, tile_dims):
        """Fetch exact uncompressed HDF5 chunk byte ranges of one 89-row slab in parallel.
        get_chunk_info_by_coord runs on the MAIN thread only; worker threads only run
        http_range_get and never touch h5py."""
        cr, ch, cw, cc = tile_dims
        H, Hh, Hw, C = ds.shape
        nrows = min(cr, H - r0)
        entries = []
        byte_ivs = []
        for r in range(r0, r0 + nrows, cr):
            nr = min(cr, r0 + nrows - r, H - r)
            for h in range(0, Hh, ch):
                nh = min(ch, Hh - h)
                for w in range(0, Hw, cw):
                    nw = min(cw, Hw - w)
                    for c in range(0, C, cc):
                        nc = min(cc, C - c)
                        info = ds.id.get_chunk_info_by_coord((int(r), int(h), int(w), int(c)))
                        off = getattr(info, "byte_offset", None)
                        sz = getattr(info, "size", None)
                        if off is None and isinstance(info, tuple) and len(info) >= 4:
                            off, sz = info[2], info[3]
                        if off is None or sz is None or int(sz) <= 0:
                            raise IOError("Missing HDF5 chunk info at (%d,%d,%d,%d)" % (r, h, w, c))
                        off, sz = int(off), int(sz)
                        exp = nr * nh * nw * nc
                        full_exp = cr * nh * nw * nc
                        if sz < exp or sz > full_exp:
                            raise IOError("Unexpected HDF5 chunk size %d (exp %d..%d)" % (
                                sz, exp, full_exp))
                        entries.append((off, off + sz, r - r0, h, w, c, exp))
                        byte_ivs.append((off, off + sz))
        _spans, pieces = _merge_exact_byte_intervals(byte_ivs)
        url = _repo_file_url(ep_num)
        pieces_data = {}
        with ThreadPoolExecutor(max_workers=16) as ex:
            futs = [(pc, ex.submit(http_range_get, url, pc[0], pc[1] - 1,
                                   timeout=90.0, max_retries=6)) for pc in pieces]
            for pc, fut in futs:
                pieces_data[pc] = fut.result()
        slab = np.empty((nrows, Hh, Hw, C), dtype=np.uint8)
        _assemble_slab_from_ranges(slab, entries, pieces_data, tile_dims)
        del pieces_data, futs, entries, byte_ivs
        self._slab_bytes_fetched += sum(pc[1] - pc[0] for pc in pieces)
        self._slab_http_calls += len(pieces)
        self._slabs_fetched += 1
        if self._slabs_fetched % 8 == 0:
            print("  [Source 1] exact slab fetch: %d slabs, %.1f MiB, %d HTTP ranges" % (
                self._slabs_fetched, self._slab_bytes_fetched / 1048576.0,
                self._slab_http_calls), flush=True)
        return slab

    def _read_rows_exact(self, ep_num, pos_sorted):
        """Exact-chunk slab reader -> {pos: (H,W,3) uint8}. Raises on failure so the
        caller can fall back to the legacy local-download path."""
        ep_num = int(ep_num)
        hf, _fobj = self._get_exact_handle(ep_num)
        ds = hf["rgb"]
        if not ds.chunks or ds.compression is not None:
            raise RuntimeError("rgb dataset is not uncompressed chunked")
        tile_dims = tuple(int(x) for x in ds.chunks)
        cr = int(tile_dims[0])
        need_slabs = sorted(set(int(p // cr) * cr for p in pos_sorted))
        for r0 in need_slabs:
            key = (ep_num, int(r0))
            if key not in self._slab_cache:
                slab = self._fetch_exact_slab(ep_num, int(r0), hf, ds, tile_dims)
                self._slab_cache[key] = slab
                self._slab_cache.move_to_end(key)
                while len(self._slab_cache) > self._slab_max_items:
                    self._slab_cache.popitem(last=False)
        out = {}
        for p in pos_sorted:
            key = (ep_num, (int(p) // cr) * cr)
            out[int(p)] = np.array(self._slab_cache[key][int(p) % cr], copy=True)
        return out

    def _read_intervals_into(self, hf, fobj, intervals, out):
        ds = hf["rgb"]
        if fobj is not None and ds.chunks and ds.compression is None:
            try:
                t_pf = time.time()
                row_ints = [(int(s), int(e)) for s, e, _ in intervals]
                byte_ivs = _collect_chunk_byte_intervals(ds, row_ints)
                pf = fobj.populate_cache(byte_ivs, max_span_bytes=2 * 1024 * 1024,
                                         merge_gap_bytes=2 * 1024 * 1024, max_workers=16)
                dt_pf = time.time() - t_pf
                mb = pf["bytes_fetched"] / 1048576.0
                print("  [Source 1] chunk prefetch: %d byte-ranges -> %d spans, %.1f MiB in %.2fs (%.1f MiB/s)" % (
                    len(byte_ivs), pf["n_spans_fetched"], mb, dt_pf, mb / max(dt_pf, 1e-3)), flush=True)
            except Exception as e:
                print("  [Source 1] chunk-index prefetch fallback (%s) -> cached block reads" % str(e)[:160], flush=True)
        for s, e, want_pos in intervals:
            sub = np.asarray(ds[s:e], dtype=np.uint8)
            for p in want_pos:
                out[int(p)] = sub[int(p) - s]

    def _read_rows_rgb(self, ep_num, intervals, force_local=False):
        out = {}
        mode_local = (self.ep_source.mode == "local") or force_local

        def _read_from_local():
            self.ep_source.ensure_local_downloaded([int(ep_num)], max_workers=2)
            with h5py.File(self.ep_source.local_path(ep_num), "r") as hf:
                self._read_intervals_into(hf, None, intervals, out)

        if mode_local:
            _read_from_local()
            return out

        try:
            if self.ep_source.mode == "http_range":
                with self.ep_source.open_http_range(ep_num, block_size=FPR_BLOCK_SIZE) as (hf, fobj):
                    self._read_intervals_into(hf, fobj, intervals, out)
            else:
                with self.ep_source.open_h5(ep_num, RGB_BLOCK_SIZE) as hf:
                    self._read_intervals_into(hf, None, intervals, out)
        except Exception as e:
            out.clear()
            self._rgb_http_failures[int(ep_num)] = self._rgb_http_failures.get(int(ep_num), 0) + 1
            print("  episode_%d HTTP rgb read failed (%s) -> falling back to local curl download" % (
                ep_num, str(e)[:160]), flush=True)
            _read_from_local()
        return out

    def iter_processed_frames(self, seq_meta, pos_sorted):
        pos_sorted = sorted(set(int(p) for p in pos_sorted))
        if not pos_sorted:
            return
        ep_num = int(seq_meta["ep"])
        rows_map = None
        if not (self.ep_source.mode == "local" or seq_meta.get("force_local")) and \
                ep_num not in self._exact_fail_episodes:
            try:
                rows_map = self._read_rows_exact(ep_num, pos_sorted)
                if any(int(p) not in rows_map for p in pos_sorted):
                    raise RuntimeError("exact slab reader returned incomplete rows")
            except Exception as e:
                print("  [Source 1] exact slab path failed on episode_%d (%s) -> local curl fallback" % (
                    ep_num, str(e)[:160]), flush=True)
                self._exact_fail_episodes.add(ep_num)
                rows_map = None
        if rows_map is None:
            # Legacy fallback: group row positions into hyperslabs and read via h5py / local file.
            intervals = []
            cur = [pos_sorted[0]]
            for p in pos_sorted[1:]:
                if p - cur[-1] <= 60 and (p - cur[0] + 1) <= 1200:
                    cur.append(p)
                else:
                    intervals.append((cur[0], cur[-1] + 1, cur))
                    cur = [p]
            intervals.append((cur[0], cur[-1] + 1, cur))
            rows_map = self._read_rows_rgb(ep_num, intervals,
                                           force_local=bool(seq_meta.get("force_local")))
        have = [p for p in pos_sorted if p in rows_map]
        if len(have) != len(pos_sorted):
            raise RuntimeError("Source 1 episode_%d missing %d requested rows" % (ep_num, len(pos_sorted) - len(have)))
        for k in range(0, len(have), 16):
            sub_pos = have[k:k + 16]
            batch = np.stack([rows_map[p] for p in sub_pos], axis=0)
            proc = warp_batch_to_model_input(batch, fov_s=seq_meta["fov"], pitch_s=seq_meta["pitch"])
            for idx, p in enumerate(sub_pos):
                yield int(p), proc[idx]
        del rows_map

# =========================================================================
# Source 2 adapter: kamwoh/mini-carla-192x320-v3  (vehicle_town03 ONLY)
# =========================================================================

def _hf_list_files(repo_id, subdir):
    """List file entries in a HF dataset folder via JSON tree API (handles Link pagination)."""
    url = "https://huggingface.co/api/datasets/%s/tree/main/%s?limit=1000" % (repo_id, subdir)
    out = []
    for _ in range(20):
        req = urllib.request.Request(url, headers={"User-Agent": "carla-colab-builder/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            link = resp.headers.get("Link", "")
        out.extend(data)
        m = re.search(r'<([^>]+)>;\s*rel="next"', link or "")
        if not m:
            break
        url = m.group(1)
    return out


def _as_str(x):
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("utf-8", errors="replace")
    return str(x)


def _read_exact_pipe(pipe_out, n):
    chunks = []
    got = 0
    while got < n:
        b = pipe_out.read(n - got)
        if not b:
            break
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


class Source2Adapter(object):
    source_idx = 1
    source_short = "kamwoh_vehicle_town03"
    source_name = "kamwoh/mini-carla-192x320-v3 (vehicle_town03)"

    def __init__(self, cache_dir="/content/kamwoh_cache"):
        self.cache_dir = cache_dir
        self.mp4_dir = os.path.join(cache_dir, "mp4")
        self.npz_path = os.path.join(cache_dir, "vehicle_town03.npz")
        self._loaded = False
        self._episodes = []

    def _load_arrays(self):
        if self._loaded:
            return
        npz_url = "https://huggingface.co/datasets/%s/resolve/main/%s/vehicle_town03.npz" % (
            SRC2_ID, SRC2_SUBDIR)
        parallel_curl_download([(npz_url, self.npz_path)], max_workers=1)
        files = _hf_list_files(SRC2_ID, SRC2_SUBDIR)
        ep_to_url = {}
        for f in files:
            p = f.get("path", "")
            bn = p.split("/")[-1]
            m = re.search(r"_ep(\d+)\.mp4$", bn)
            if m:
                ep_num = int(m.group(1))
                ep_to_url[ep_num] = "https://huggingface.co/datasets/%s/resolve/main/%s" % (SRC2_ID, p)
        if not ep_to_url:
            raise RuntimeError("No vehicle_town03 MP4 files found in HF tree listing for %s/%s" % (SRC2_ID, SRC2_SUBDIR))
        sorted_ep_nums = sorted(ep_to_url.keys())

        z = np.load(self.npz_path, allow_pickle=True)
        print("[Source 2] NPZ keys & shapes: %s" % {k: tuple(z[k].shape) for k in z.files}, flush=True)
        for req in ("actions", "velocity", "pose", "ep_ids"):
            if req not in z.files:
                raise RuntimeError("Missing key '%s' in kamwoh vehicle_town03.npz (keys=%s)" % (req, z.files))
        actions = np.asarray(z["actions"], dtype=np.float64)
        velocity = np.asarray(z["velocity"], dtype=np.float64)
        pose = np.asarray(z["pose"], dtype=np.float64)
        ep_ids = np.asarray(z["ep_ids"]).reshape(-1).astype(np.int64)
        ep_weather = np.asarray(z["ep_weather"]) if "ep_weather" in z.files else None
        if actions.shape[1] < 2:
            raise RuntimeError("Unexpected kamwoh actions shape %s" % (actions.shape,))
        steer_all = actions[:, 1].astype(np.float64)
        if velocity.ndim == 2 and velocity.shape[1] >= 2:
            speed_all = np.hypot(velocity[:, 0], velocity[:, 1]) * 3.6
        else:
            speed_all = np.abs(velocity.reshape(-1)) * 3.6

        u_eps = np.unique(ep_ids)
        n_eps_meta = len(u_eps)
        episodes = []
        for k in range(n_eps_meta):
            rows = np.flatnonzero(ep_ids == u_eps[k])
            if len(rows) == 0 or (int(rows[-1]) - int(rows[0]) + 1) != len(rows):
                continue
            first_row = int(rows[0])
            n_rows = len(rows)
            # Weather lookup: ep_weather indexed by episode ordinal, episode id, or per-frame
            w_str = ""
            if ep_weather is not None:
                try:
                    if len(ep_weather) == n_eps_meta:
                        wv = ep_weather[k]
                    elif len(ep_weather) > int(u_eps[k]) and int(u_eps[k]) >= 0:
                        wv = ep_weather[int(u_eps[k])]
                    elif len(ep_weather) == len(ep_ids):
                        wv = ep_weather[first_row]
                    else:
                        wv = ep_weather[first_row]
                    w_str = _as_str(wv)
                except Exception:
                    w_str = ""

            ep_val = int(u_eps[k])
            if ep_val in ep_to_url:
                mp4_url = ep_to_url[ep_val]
                mp4_ep_num = ep_val
            elif k < len(sorted_ep_nums):
                mp4_ep_num = sorted_ep_nums[k]
                mp4_url = ep_to_url[mp4_ep_num]
            else:
                continue
            mp4_name = mp4_url.split("/")[-1]
            local_mp4 = os.path.join(self.mp4_dir, mp4_name)
            p_sub = pose[rows]
            src_pitch = float(np.median(p_sub[:, 3])) if p_sub.shape[1] >= 4 else 0.0
            cam_z_med = float(np.median(p_sub[:, 2])) if p_sub.shape[1] >= 3 else None

            steer_ep = steer_all[rows]
            speed_ep = speed_all[rows]
            tick_ep = np.arange(n_rows, dtype=np.int64)
            # Chunk per weather group so fallback weather pool can be added cleanly
            chs_noon = []
            chs_other = []
            all_chs = extract_episode_chunks(
                seq_key="s2_ep%04d" % mp4_ep_num, tick=tick_ep, steer=steer_ep, speed=speed_ep,
                tick_dt_s=0.05, src_idx=1, ep_num=mp4_ep_num, target_dt_s=TARGET_DT_S,
                max_gap_seconds=1.2, max_span_factor=2.2,
            )
            for c in all_chs:
                if w_str in ("ClearNoon", "CloudyNoon", "WetNoon"):
                    chs_noon.append(c)
                else:
                    chs_other.append(c)
            meta = {
                "seq_key": "s2_ep%04d" % mp4_ep_num, "src_idx": 1, "ep": mp4_ep_num,
                "tick_dt_s": 0.05, "fov": 90.0, "pitch": src_pitch, "cam_z_median": cam_z_med,
                "src_w": 320, "src_h": 192, "n_rows": n_rows, "expected_frames": n_rows,
                "weather": w_str, "mp4_url": mp4_url, "local_mp4": local_mp4,
            }
            episodes.append({"meta": meta, "noon": chs_noon, "other": chs_other})

        self._episodes = episodes
        self._loaded = True
        print("[Source 2] Loaded %d episodes from NPZ/MP4 index (ep0..%d)" % (
            len(episodes), max(sorted_ep_nums)), flush=True)

    def scan_candidates(self, quota_target):
        t0 = time.time()
        self._load_arrays()
        candidates = []
        seq_registry = {}
        n_noon_eps = 0
        # Pass 1: ClearNoon / CloudyNoon / WetNoon only
        for ep in self._episodes:
            if ep["noon"]:
                n_noon_eps += 1
                candidates.extend(ep["noon"])
                seq_registry[ep["meta"]["seq_key"]] = ep["meta"]
        if len(candidates) < quota_target * 3 or len(seq_registry) < quota_target:
            # Broaden to other non-night weather labels; per-chunk brightness gate still applies
            added = 0
            for ep in self._episodes:
                if ep["other"]:
                    ws = ep["meta"]["weather"].lower()
                    if "night" in ws:
                        continue
                    candidates.extend(ep["other"])
                    seq_registry[ep["meta"]["seq_key"]] = ep["meta"]
                    added += len(ep["other"])
            print("[Source 2] Broadened weather pool beyond Clear/Cloudy/WetNoon (+%d chunks, non-night)" % added, flush=True)

        stats = {
            "episodes_total_indexed": len(self._episodes),
            "episodes_noon_with_chunks": n_noon_eps,
            "episodes_with_candidates": len(seq_registry),
            "candidate_chunks": len(candidates),
            "median_cam_pitch_deg": float(np.median([ep["meta"]["pitch"] for ep in self._episodes])) if self._episodes else None,
            "scan_seconds": round(time.time() - t0, 1),
        }
        print("[Source 2] Scan summary: %s" % json.dumps(stats), flush=True)
        return candidates, seq_registry, stats

    def prefetch_sequences(self, seq_metas, max_workers=6):
        pairs = []
        for m in seq_metas:
            lp = m["local_mp4"]
            if not (os.path.exists(lp) and os.path.getsize(lp) > 100 * 1024):
                pairs.append((m["mp4_url"], lp))
        if pairs:
            print("  [Source 2] Downloading %d selected episode MP4s on Colab (~%.0f MB total)..." % (
                len(pairs), sum(1 for _ in pairs) * 4.6), flush=True)
            parallel_curl_download(pairs, max_workers=max_workers)

    def iter_processed_frames(self, seq_meta, pos_sorted):
        pos_sorted = sorted(set(int(p) for p in pos_sorted))
        if not pos_sorted:
            return
        lp = seq_meta["local_mp4"]
        if not (os.path.exists(lp) and os.path.getsize(lp) > 100 * 1024):
            self.prefetch_sequences([seq_meta], max_workers=1)

        Hs, Ws = int(seq_meta["src_h"]), int(seq_meta["src_w"])
        fb = Ws * Hs * 3
        want = set(pos_sorted)
        max_want = max(pos_sorted)
        out_map = {}
        decoded_count = 0

        # Primary decode path on Colab: ffmpeg rawvideo rgb24 pipe (frame-by-frame, low RAM)
        try:
            cmd = ["ffmpeg", "-v", "error", "-i", lp, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=fb * 8)
            try:
                idx = 0
                while idx <= max_want:
                    buf = _read_exact_pipe(proc.stdout, fb)
                    if len(buf) != fb:
                        break
                    decoded_count = idx + 1
                    if idx in want:
                        out_map[idx] = np.frombuffer(buf, dtype=np.uint8).reshape(Hs, Ws, 3)
                    idx += 1
            finally:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except Exception:
                        proc.kill()
        except Exception as e:
            print("  ffmpeg decode error on %s: %s" % (os.path.basename(lp), str(e)[:160]), flush=True)

        # Fallback: cv2.VideoCapture for any still-missing positions
        missing = want - set(out_map.keys())
        if missing:
            try:
                import cv2
                cap = cv2.VideoCapture(lp)
                idx = 0
                max_missing = max(missing)
                while idx <= max_missing:
                    ret, bgr = cap.read()
                    if not ret or bgr is None:
                        break
                    if idx in missing:
                        out_map[idx] = np.ascontiguousarray(bgr[:, :, ::-1], dtype=np.uint8)
                    idx += 1
                cap.release()
                decoded_count = max(decoded_count, idx)
            except Exception as e:
                print("  cv2.VideoCapture fallback error on %s: %s" % (os.path.basename(lp), str(e)[:160]), flush=True)

        seq_meta["decoded_frames_seen"] = int(max(decoded_count, len(out_map)))
        still_missing = [p for p in pos_sorted if p not in out_map]
        if still_missing:
            raise RuntimeError("Source 2 MP4 %s decoded too few frames (%d) for requested pos (missing %d, max wanted %d)" % (
                os.path.basename(lp), decoded_count, len(still_missing), max_want))

        have = sorted(out_map.keys())
        for k in range(0, len(have), 16):
            sub_pos = have[k:k + 16]
            batch = np.stack([out_map[p] for p in sub_pos], axis=0)
            proc_u8 = warp_batch_to_model_input(batch, fov_s=seq_meta["fov"], pitch_s=seq_meta["pitch"])
            for i, p in enumerate(sub_pos):
                yield int(p), proc_u8[i]
        del out_map

# =========================================================================
# Source 3 adapter: PDM-Lite autonomousvision/PDM_Lite_Carla_LB2 (Town03)
# =========================================================================

def ticks_guard_forbidden(prev_ticks, guard_ticks):
    """Set of tick values within +/- guard_ticks of any already-chosen tick."""
    out = set()
    g = max(0, int(guard_ticks))
    rng_g = range(-g, g + 1)
    for t in prev_ticks:
        ti = int(t)
        for d in rng_g:
            out.add(ti + d)
    return out


def pack_route_chunks(seq_key, tick, steer, speed, ep_num, min_speed_kmh=6.0,
                      min_mean_speed_kmh=8.0, chunk_len=CHUNK_LEN, tick_dt_s=0.25,
                      guard_ticks=16, forbidden=None, max_chunks=3,
                      max_mean_dt_s=1.5, min_good_step_frac=0.6, seed=BUILD_SEED,
                      min_moving_frac=1.0, soft_speed_frac=0.25, forbidden_pos=None):
    """Pure overlap-safe Source 3 chunk packer for short / red-light-interrupted routes.

    Returns up to `max_chunks` chunks, each holding `chunk_len` strictly ascending unique
    row positions `pos` into the route's sorted common `stems`/`tick` arrays (`0 <= p < n`).
    Windows are sliced directly over available row positions (never compacted across long
    red-light stops in relaxed mode, so consecutive chosen rows stay ~0.25-0.5 s apart and
    optical-flow pairs at target_sep_s=0.5 s exist for almost every row).

    Exclusions (never appear in any returned chunk):
      - non-finite steer/speed or |steer| > 1 rows;
      - rows whose `tick` value is in `forbidden` (callers pass prev_ticks + guard band);
      - row indices listed in `forbidden_pos`;
      - within/across chunks of this call, every chosen tick is > guard_ticks away from
        every previously chosen tick (adds +/-guard_ticks neighborhood to a local set).

    Speed gating:
      - min_moving_frac >= 1 (strict default): only rows with speed >= min_speed_kmh are
        window-eligible AND moving_frac >= min_moving_frac (=1) so every packed row has
        speed >= min_speed_kmh (legacy Test-2 contract).
      - min_moving_frac < 1 (Source 3 passes): rows are NOT speed-filtered before windowing
        (so short routes with red-light stops still yield 150 unique positions), and each
        window must satisfy mean(speed) >= min_mean_speed_kmh and
        moving_frac = mean(speed >= min_speed_kmh) >= min_moving_frac.
      - Every window must also satisfy mean(diff(tick) <= 3) >= min_good_step_frac and
        mean(diff(tick)) * tick_dt_s <= max_mean_dt_s.

    Pure function: never mutates `forbidden`, `forbidden_pos` or any input array.
    """
    tick = np.asarray(tick).reshape(-1).astype(np.int64)
    steer = np.asarray(steer).reshape(-1).astype(np.float64)
    speed = np.asarray(speed).reshape(-1).astype(np.float64)
    n = len(tick)
    max_chunks = int(max_chunks)
    chunk_len = int(chunk_len)
    if n < chunk_len or max_chunks <= 0 or tick_dt_s <= 0:
        return []
    if len(steer) != n or len(speed) != n:
        raise ValueError("pack_route_chunks length mismatch: tick=%d steer=%d speed=%d" % (n, len(steer), len(speed)))
    if not np.all(np.diff(tick) > 0):
        return []

    guard_ticks = max(0, int(guard_ticks))
    fset_init = set(int(t) for t in (forbidden or ()))
    fpos_init = set(int(p) for p in (forbidden_pos or ()))

    avail_mask = np.isfinite(steer) & np.isfinite(speed) & (np.abs(steer) <= 1.0)
    if float(min_moving_frac) >= 0.999:
        avail_mask &= (speed >= float(min_speed_kmh))
    if fset_init:
        avail_mask &= ~np.isin(tick, np.asarray(sorted(fset_init), dtype=np.int64))
    if fpos_init:
        fpos_arr = np.asarray(sorted(p for p in fpos_init if 0 <= p < n), dtype=np.int64)
        if len(fpos_arr):
            avail_mask &= ~np.isin(np.arange(n, dtype=np.int64), fpos_arr)
    allowed_pos = np.flatnonzero(avail_mask).astype(np.int64)
    m = len(allowed_pos)
    if m < chunk_len:
        return []

    rng = np.random.RandomState(int(seed) & 0x7FFFFFFF)
    win_cands = []
    for rstride in (1, 2):
        w_span = rstride * (chunk_len - 1) + 1
        k_max = m - w_span
        if k_max < 0:
            continue
        step = max(4, w_span // 25)
        starts_k = list(range(0, k_max + 1, step))
        if starts_k[-1] != k_max:
            starts_k.append(k_max)
        for k0 in starts_k:
            cpos = allowed_pos[k0:k0 + w_span:rstride]
            if len(cpos) != chunk_len:
                continue
            t_sel = tick[cpos]
            cs = steer[cpos]
            cspd = speed[cpos]
            dtk = np.diff(t_sel)
            if not len(dtk):
                continue
            mean_spd = float(cspd.mean())
            if mean_spd < float(min_mean_speed_kmh):
                continue
            moving_frac = float(np.mean(cspd >= float(min_speed_kmh)))
            if moving_frac < float(min_moving_frac) - 1e-9:
                continue
            good_step_frac = float(np.mean(dtk <= 3))
            if good_step_frac < float(min_good_step_frac):
                continue
            dt_eff = float(np.mean(dtk) * float(tick_dt_s))
            if dt_eff > float(max_mean_dt_s):
                continue
            # Prefer moving-rich, steer-diverse windows (strong steering signal helps both
            # PilotNet training and the aggregate corr(steer, dx) < -0.10 flow gate).
            steer_std = float(np.std(cs))
            score = (2.0 * moving_frac + 3.0 * min(0.25, steer_std)
                     + 1.0 * min(0.3, float(np.mean(np.abs(cs))))
                     + float(rng.uniform(0.0, 0.12)))
            win_cands.append((score, cpos, t_sel, cs, cspd, mean_spd, moving_frac, dt_eff))

    win_cands.sort(key=lambda item: -item[0])
    picked_chunks = []
    local_forbidden = set(fset_init)
    local_used_pos = set(fpos_init)
    g_offsets = range(-guard_ticks, guard_ticks + 1)
    for _score, cpos, t_sel, cs, cspd, mean_spd, moving_frac, dt_eff in win_cands:
        if len(picked_chunks) >= max_chunks:
            break
        t_list = [int(t) for t in t_sel.tolist()]
        p_list = [int(p) for p in cpos.tolist()]
        if any(t in local_forbidden for t in t_list):
            continue
        if any(p in local_used_pos for p in p_list):
            continue
        for ti in t_list:
            for d in g_offsets:
                local_forbidden.add(ti + d)
        for p in p_list:
            local_used_pos.add(p)
        t_sel_i64 = np.asarray(t_list, dtype=np.int64)
        med_dtick = float(np.median(np.diff(t_sel_i64))) if len(t_sel_i64) > 1 else 1.0
        picked_chunks.append({
            "src_idx": 2,
            "seq_key": str(seq_key),
            "ep": int(ep_num),
            "pos": np.asarray(cpos, dtype=np.int64),
            "steer": cs.astype(np.float32),
            "speed": cspd.astype(np.float32),
            "tick": t_sel_i64,
            "tick_dt_s": float(tick_dt_s),
            "step_ticks": int(max(1, int(round(med_dtick)))),
            "dt_eff_s": float(dt_eff),
            "t_span_s": float(int(t_sel_i64[-1] - t_sel_i64[0]) * float(tick_dt_s)),
            "mas": float(np.mean(np.abs(cs))),
            "mean_s": float(cs.mean()),
            "l_frac": float((cs < -0.04).mean()),
            "r_frac": float((cs > 0.04).mean()),
            "s_frac": float((np.abs(cs) <= 0.04).mean()),
            "mean_spd": float(mean_spd),
            "moving_frac": float(moving_frac),
        })
    return picked_chunks


class Source3PDMAdapter(object):
    source_idx = 2
    source_short = "pdm_lite_town03"
    source_name = "autonomousvision/PDM_Lite_Carla_LB2 (Town03)"
    TICK_DT_S = 0.25          # carla_fps=20, data_save_freq=5 -> saved 4 Hz
    CAM_FOV = 110.0
    CAM_PITCH = 0.0

    def __init__(self, zip_names=None, fallback_zip_names=None):
        self.zip_names = list(SRC3_ZIP_NAMES if zip_names is None else zip_names)
        self.fallback_zip_names = list(SRC3_FALLBACK_ZIPS if fallback_zip_names is None else fallback_zip_names)
        self.zips = {}           # canonical "TownXX/Name.zip" -> RemoteZip
        self.routes = {}         # route_key -> {"zip_name" (canonical), "route_dir", "meas", "rgb"}
        self.route_cache = {}    # route_key -> {"tick", "stems", "steer", "speed", "dark", ...}
        self.route_ep_ids = {}
        self.next_ep_id = 200000
        self.packed_by_route = {}   # route_key -> list of chunk dicts
        self.chosen_ticks = {}      # route_key -> set of all chosen tick values
        self.chosen_pos = {}        # route_key -> set of all chosen row positions
        self._scan_deadline = float("inf")
        self._seq_to_rk = {}

    def _canon_zip(self, zname):
        z = str(zname).replace("\\", "/").strip("/")
        return z if "/" in z else ("Town03/" + z)

    def _seq_key(self, route_key):
        info = self.routes[route_key]
        zk = info["zip_name"]
        safe_z = re.sub(r"[^A-Za-z0-9_.-]", "_", zk)
        safe_d = re.sub(r"[^A-Za-z0-9_.-]", "_", info["route_dir"].strip("/"))[:60]
        base_crc = zlib.crc32(route_key.encode("utf-8")) & 0xFFFFFFFF
        attempt = 0
        while True:
            sk = "s3_%s_%s_%08x" % (safe_z, safe_d, (base_crc + attempt * 2654435761) & 0xFFFFFFFF)
            owner = self._seq_to_rk.get(sk)
            if owner is None or owner == route_key:
                self._seq_to_rk[sk] = route_key
                return sk
            attempt += 1

    def _ep_for_route(self, route_key):
        if route_key not in self.route_ep_ids:
            self.route_ep_ids[route_key] = self.next_ep_id
            self.next_ep_id += 1
        return self.route_ep_ids[route_key]

    def _open_zip(self, zname):
        zk = self._canon_zip(zname)
        if zk not in self.zips:
            town, _, base = zk.partition("/")
            if not town or not base:
                raise ValueError("Bad Source 3 zip key %r" % (zk,))
            url = "https://huggingface.co/datasets/%s/resolve/main/%s/data/%s" % (SRC3_ID, town, base)
            self.zips[zk] = RemoteZip(url, timeout=90.0)
        return self.zips[zk]

    def _discover_routes(self, zname, rz):
        zk = self._canon_zip(zname)
        meas_map = {}
        rgb_map = {}
        re_meas = re.compile(r"^(.*?)measurements/(\d+)\.json\.gz$")
        re_rgb = re.compile(r"^(.*?)rgb/(\d+)\.jpg$")
        for name in rz.files:
            clean = name[2:] if name.startswith("./") else name
            if "/rgb_augmented/" in clean:
                continue
            m1 = re_meas.match(clean)
            if m1:
                prefix, stem_s = m1.group(1), m1.group(2)
                meas_map.setdefault(prefix, {})[int(stem_s)] = rz.files[name]
                continue
            m2 = re_rgb.match(clean)
            if m2:
                prefix, stem_s = m2.group(1), m2.group(2)
                rgb_map.setdefault(prefix, {})[int(stem_s)] = rz.files[name]

        n_new = 0
        for prefix, md in meas_map.items():
            rd = rgb_map.get(prefix)
            if not rd:
                continue
            common = len(set(md.keys()) & set(rd.keys()))
            if common < CHUNK_LEN:
                continue
            route_key = "%s::%s" % (zk, prefix)
            if route_key not in self.routes:
                self.routes[route_key] = {
                    "zip_name": zk, "route_dir": prefix, "meas": md, "rgb": rd,
                    "n_common": int(common),
                }
                n_new += 1
        print("[Source 3] %s: %d route dirs with measurements/ & rgb/ (%d new usable, total tracked %d)" % (
            zk, len(meas_map), n_new, len(self.routes)), flush=True)
        return n_new

    def _parse_one_route(self, zname, route_key):
        """Fetch & parse one route's measurements (runs in worker thread). Cached in route_cache."""
        if route_key in self.route_cache and self.route_cache[route_key].get("tick") is not None:
            return self.route_cache[route_key]
        zk = self._canon_zip(zname)
        rz = self.zips[zk]
        info = self.routes[route_key]
        md, rd = info["meas"], info["rgb"]
        stems = sorted(set(md.keys()) & set(rd.keys()))
        rec = {"tick": None, "steer": None, "speed": None, "dark": False, "img_wh": None}
        self.route_cache[route_key] = rec  # reserve key (each route parsed once)
        if len(stems) < 20:
            rec["dark"] = True
            return rec
        try:
            entries = [md[s] for s in stems]
            blobs = rz.read_members(entries, max_span_bytes=16 * 1024 * 1024,
                                    merge_gap_bytes=2 * 1024 * 1024, max_workers=4, timeout=90.0)
        except Exception as e:
            rec["error"] = str(e)[:200]
            rec["dark"] = True
            return rec

        ok_stems, steer_l, speed_l, pos_l = [], [], [], []
        for s in stems:
            b = blobs.get(md[s]["name"])
            if not b:
                continue
            try:
                if b[:2] == b"\x1f\x8b":
                    raw = gzip.decompress(b)
                else:
                    raw = b
                obj = json.loads(raw.decode("utf-8"))
                if "steer" not in obj:
                    continue
                st_v = float(obj["steer"])
                sp_v = float(obj.get("speed", 0.0))
                if not (math.isfinite(st_v) and math.isfinite(sp_v)):
                    continue
            except Exception:
                continue
            pg = obj.get("pos_global", None)
            if isinstance(pg, (list, tuple)) and len(pg) >= 2:
                try:
                    xy = (float(pg[0]), float(pg[1]))
                except Exception:
                    xy = (float("nan"), float("nan"))
            else:
                xy = (float("nan"), float("nan"))
            ok_stems.append(int(s))
            steer_l.append(st_v)
            speed_l.append(sp_v)
            pos_l.append(xy)
        del blobs
        if len(ok_stems) < CHUNK_LEN:
            rec["dark"] = True
            rec["error"] = "only %d valid measurement frames (<CHUNK_LEN=%d)" % (len(ok_stems), CHUNK_LEN)
            return rec

        steer = np.asarray(steer_l, dtype=np.float64)
        speed_raw = np.asarray(speed_l, dtype=np.float64)
        posg = np.asarray(pos_l, dtype=np.float64)
        raw_stems = np.asarray(ok_stems, dtype=np.int64)
        # 1 tick unit = 1 saved-frame interval (0.25 s). Works whether stems count saves or sim frames.
        diffs_raw = np.diff(raw_stems)
        pos_diffs = diffs_raw[diffs_raw > 0]
        med_stride = float(np.median(pos_diffs)) if len(pos_diffs) else 1.0
        med_stride = max(1.0, med_stride)
        tick = np.rint((raw_stems - raw_stems[0]) / med_stride).astype(np.int64)
        if len(tick) > 1 and not np.all(np.diff(tick) > 0):
            tick = np.arange(len(raw_stems), dtype=np.int64)

        speed_unit_note = "m/s (default*3.6)"
        speed_kmh = speed_raw * 3.6
        if len(tick) >= 5:
            dt_s = np.diff(tick).astype(np.float64) * self.TICK_DT_S
            dist = np.hypot(np.diff(posg[:, 0]), np.diff(posg[:, 1]))
            ok = np.isfinite(dist) & (dt_s > 0) & (speed_raw[:-1] > 2.0) & (dist > 0.05)
            if int(ok.sum()) >= 10:
                ratios = (dist[ok] / (speed_raw[:-1][ok] * dt_s[ok]))
                med_ratio = float(np.median(ratios))
                if 0.6 <= med_ratio <= 1.6:
                    speed_kmh = speed_raw * 3.6
                    speed_unit_note = "m/s (GPS ratio %.3f)" % med_ratio
                elif 0.2 <= med_ratio <= 0.45:
                    speed_kmh = speed_raw.copy()
                    speed_unit_note = "already km/h (GPS ratio %.3f)" % med_ratio
                else:
                    speed_unit_note = "m/s fallback (GPS ratio %.3f unusual)" % med_ratio
        rec["tick"] = tick
        rec["stems"] = raw_stems
        rec["stem_stride_median"] = med_stride
        rec["steer"] = steer
        rec["speed"] = speed_kmh
        rec["speed_unit_note"] = speed_unit_note
        rec["pos_x_median_span_m"] = float(np.nanmax(posg[:, 0]) - np.nanmin(posg[:, 0])) if np.isfinite(posg[:, 0]).any() else None
        return rec

    def _check_routes_brightness(self, zname, route_keys):
        """Fetch 2 sample JPEGs per route (skips already brightness-checked routes)."""
        zk = self._canon_zip(zname)
        rz = self.zips[zk]
        sample_entries = []
        sample_map = {}
        for rk in route_keys:
            rec = self.route_cache.get(rk)
            if rec is None or rec.get("dark") or rec.get("tick") is None:
                continue
            if rec.get("sample_brightness") is not None:
                continue
            info = self.routes[rk]
            raw_stems = rec.get("stems")
            if raw_stems is not None and len(raw_stems) >= 2:
                n_s = len(raw_stems)
                picks = [int(raw_stems[n_s // 4]), int(raw_stems[n_s // 2])]
            else:
                st = sorted(info["rgb"].keys())
                picks = [st[len(st) // 4], st[len(st) // 2]]
            ent_list = [info["rgb"][s] for s in picks if s in info["rgb"]]
            if ent_list:
                sample_map[rk] = ent_list
                sample_entries.extend(ent_list)
        if not sample_entries:
            return
        blobs = rz.read_members(sample_entries, max_span_bytes=16 * 1024 * 1024,
                                merge_gap_bytes=4 * 1024 * 1024, max_workers=12, timeout=90.0)
        for rk, ents in sample_map.items():
            means = []
            wh = None
            for e in ents:
                b = blobs.get(e["name"])
                if not b:
                    continue  # fetch failure: do not penalize brightness score for missing bytes
                if wh is None:
                    wh = jpeg_size_sof(b)
                try:
                    im = decode_image_rgb(b)
                    means.append(float(im.astype(np.float32).mean()))
                    if wh is None:
                        wh = (int(im.shape[1]), int(im.shape[0]))
                except Exception:
                    means.append(0.0)
            if not means:
                continue  # leave sample_brightness None so a later pass can retry
            rec = self.route_cache[rk]
            m_mean = float(np.mean(means)) if means else 0.0
            rec["sample_brightness"] = m_mean
            rec["img_wh"] = wh or (1024, 512)
            if m_mean < 25.0:
                rec["dark"] = True
        del blobs

    def _ensure_brightness_for_zk(self, zk, route_keys=None):
        cand = []
        for rk in (route_keys if route_keys is not None else self.routes.keys()):
            if rk not in self.routes or self.routes[rk]["zip_name"] != zk:
                continue
            rec = self.route_cache.get(rk)
            if not rec or rec.get("dark") or rec.get("tick") is None:
                continue
            if len(rec["tick"]) < CHUNK_LEN or rec.get("sample_brightness") is not None:
                continue
            cand.append(rk)
        for i0 in range(0, len(cand), 32):
            sub = cand[i0:i0 + 32]
            try:
                self._check_routes_brightness(zk, sub)
            except Exception as e:
                print("  [Source 3] brightness check batch warning (%s): %s" % (zk, str(e)[:160]), flush=True)

    def _pool_count(self):
        return int(sum(len(v) for v in self.packed_by_route.values()))

    def _pack_routes(self, route_keys, min_sp, min_mean_sp, guard_ticks, max_total_per_route, label,
                     zk_filter=None, min_moving_frac=1.0, min_good_step_frac=0.6, max_mean_dt_s=1.5):
        added = 0
        for rk in route_keys:
            if rk not in self.routes:
                continue
            if zk_filter is not None and self.routes[rk]["zip_name"] != zk_filter:
                continue
            rec = self.route_cache.get(rk)
            if not rec or rec.get("dark") or rec.get("tick") is None:
                continue
            if len(rec["tick"]) < CHUNK_LEN:
                continue
            sb = rec.get("sample_brightness")
            if sb is None or sb < 25.0:
                continue
            prev_ticks = self.chosen_ticks.get(rk, set())
            cur_cnt = len(self.packed_by_route.get(rk, ()))
            room = int(max_total_per_route) - cur_cnt
            if room <= 0:
                continue
            forb = ticks_guard_forbidden(prev_ticks, guard_ticks)
            forb_pos = set(self.chosen_pos.get(rk, set()))
            sk = self._seq_key(rk)
            ep_id = self._ep_for_route(rk)
            rseed = BUILD_SEED + 1009 * (cur_cnt + 1) + (zlib.crc32(rk.encode("utf-8")) & 0xFFFF)
            chs = pack_route_chunks(
                seq_key=sk, tick=rec["tick"], steer=rec["steer"], speed=rec["speed"],
                ep_num=ep_id, min_speed_kmh=min_sp, min_mean_speed_kmh=min_mean_sp,
                chunk_len=CHUNK_LEN, tick_dt_s=self.TICK_DT_S, guard_ticks=guard_ticks,
                forbidden=forb, max_chunks=room, seed=rseed,
                min_moving_frac=min_moving_frac, max_mean_dt_s=max_mean_dt_s,
                min_good_step_frac=min_good_step_frac, soft_speed_frac=0.25,
                forbidden_pos=forb_pos,
            )
            if chs:
                self.packed_by_route.setdefault(rk, []).extend(chs)
                pset = self.chosen_ticks.setdefault(rk, set())
                poset = self.chosen_pos.setdefault(rk, set())
                for ch in chs:
                    for t in ch["tick"].tolist():
                        pset.add(int(t))
                    for p in ch["pos"].tolist():
                        poset.add(int(p))
                added += len(chs)
        print("[Source 3] pack %-18s (min_sp=%.1f mean_sp=%.1f mfrac=%.2f gt=%d max/r=%d) -> +%d chunks (pool=%d)" % (
            label, min_sp, min_mean_sp, min_moving_frac, guard_ticks, max_total_per_route, added, self._pool_count()), flush=True)
        return added

    def _parse_and_pack_batches(self, zk, keys, rng_seed, target_pool, scanned_so_far, stop_at_target=True,
                                max_routes=None):
        rng = np.random.RandomState(rng_seed)
        # Only routes with >= CHUNK_LEN common (measurement+rgb) stems can possibly supply a
        # 150-unique-position chunk. Filtering BEFORE downloading measurement JSONs and
        # prioritizing the LONGEST routes first avoids wasting HTTP on short 90-frame routes.
        keys = [rk for rk in keys if int(self.routes[rk].get("n_common", CHUNK_LEN)) >= CHUNK_LEN]
        rng.shuffle(keys)
        keys.sort(key=lambda rk: -int(self.routes[rk].get("n_common", 0)))
        if max_routes is not None and len(keys) > int(max_routes):
            keys = keys[:int(max_routes)]
        zip_scanned = 0
        batch_size = 16
        ex = ThreadPoolExecutor(max_workers=8)

        def _safe_parse(rk):
            try:
                return self._parse_one_route(zk, rk)
            except Exception as e:
                rec = self.route_cache.get(rk)
                if rec is None:
                    rec = {"tick": None, "dark": True}
                    self.route_cache[rk] = rec
                rec["dark"] = True
                rec["tick"] = None
                rec["error"] = str(e)[:200]
                return rec

        try:
            for b0 in range(0, len(keys), batch_size):
                if time.time() > getattr(self, "_scan_deadline", float("inf")):
                    print("  [Source 3] Scan time budget reached inside %s" % zk, flush=True)
                    break
                batch_keys = keys[b0:b0 + batch_size]
                list(ex.map(_safe_parse, batch_keys))
                self._ensure_brightness_for_zk(zk, batch_keys)
                self._pack_routes(batch_keys, 6.0, 9.0, 16, 2, "pass1(b=%d)" % (b0 // batch_size),
                                  zk_filter=zk, min_moving_frac=0.70, min_good_step_frac=0.55, max_mean_dt_s=1.5)
                zip_scanned += len(batch_keys)
                print("  [Source 3] %s scanned(long>=150)=%d/%d routes | seqs w/ chunks=%d | pool=%d" % (
                    zk, zip_scanned, len(keys), sum(1 for v in self.packed_by_route.values() if v), self._pool_count()),
                    flush=True)
                if stop_at_target and self._pool_count() >= target_pool:
                    break
        finally:
            ex.shutdown(wait=True)
        return scanned_so_far + zip_scanned

    def scan_candidates(self, quota_target):
        t0 = time.time()
        deadline = t0 + MAX_SRC3_SCAN_SECONDS
        self._scan_deadline = deadline
        target_pool = max(int(quota_target) * 4, SRC3_MIN_CANDIDATES_TARGET)
        primary_zks = []
        for z in self.zip_names:
            zk = self._canon_zip(z)
            if zk not in primary_zks:
                primary_zks.append(zk)
        primary_zk_set = set(primary_zks)
        scanned_total = 0
        primary_opened = 0

        print("[Source 3] Scanning PDM-Lite zips via HTTP Range (Town03 primary, target pool >= %d)..." % target_pool, flush=True)
        for zip_idx, zk in enumerate(primary_zks):
            if time.time() > deadline or scanned_total >= MAX_SRC3_ROUTES_SCAN:
                break
            if self._pool_count() >= target_pool and primary_opened >= 2:
                break
            try:
                rz = self._open_zip(zk)
            except Exception as e:
                print("[Source 3] Failed to open %s: %s (trying next zip)" % (zk, str(e)[:240]), flush=True)
                continue
            self._discover_routes(zk, rz)
            primary_opened += 1
            keys = [rk for rk in self.routes if self.routes[rk]["zip_name"] == zk and rk not in self.route_cache]
            if not keys:
                continue
            scanned_total = self._parse_and_pack_batches(
                zk, keys, BUILD_SEED + 100 + zip_idx, target_pool, scanned_total, stop_at_target=True)

        # Town03 relax passes on already-cached measurements (zero extra measurement downloads)
        for label, min_sp, min_msp, gt, max_tot, mfrac, gstep, mdt in (
                ("T03_relax2", 4.5, 7.0, 16, 2, 0.55, 0.45, 2.2),
                ("T03_relax3", 3.5, 5.5, 12, 3, 0.45, 0.35, 2.8)):
            if self._pool_count() >= target_pool:
                break
            t03_rks = [rk for rk in self.routes if self.routes[rk]["zip_name"] in primary_zk_set]
            for zk in primary_zks:
                if zk in self.zips:
                    self._ensure_brightness_for_zk(zk, t03_rks)
            self._pack_routes(t03_rks, min_sp, min_msp, gt, max_tot, label,
                              min_moving_frac=mfrac, min_good_step_frac=gstep, max_mean_dt_s=mdt)

        # Optional town-qualified fallback zips from the SAME PDM-Lite dataset if pool < target
        used_fallback = False
        fallback_opened = 0
        if self._pool_count() < target_pool:
            for f_idx, fz in enumerate(self.fallback_zip_names):
                if self._pool_count() >= target_pool:
                    break
                if time.time() > deadline or scanned_total >= MAX_SRC3_ROUTES_SCAN:
                    print("[Source 3] Time/route budget reached before remaining fallback zips", flush=True)
                    break
                zk = self._canon_zip(fz)
                if zk in primary_zk_set:
                    continue
                try:
                    rz = self._open_zip(zk)
                except Exception as e:
                    print("[Source 3] Fallback zip %s failed to open: %s (next zip)" % (zk, str(e)[:200]), flush=True)
                    continue
                used_fallback = True
                fallback_opened += 1
                self._discover_routes(zk, rz)
                keys = [rk for rk in self.routes if self.routes[rk]["zip_name"] == zk and rk not in self.route_cache]
                if keys:
                    scanned_total = self._parse_and_pack_batches(
                        zk, keys, BUILD_SEED + 700 + f_idx, target_pool, scanned_total, stop_at_target=True,
                        max_routes=SRC3_MAX_ROUTES_PER_FALLBACK_ZIP)
                if self._pool_count() < target_pool and time.time() < deadline:
                    self._ensure_brightness_for_zk(zk)
                    self._pack_routes(keys, 4.5, 7.0, 16, 2, "fb_relax2", zk_filter=zk,
                                      min_moving_frac=0.55, min_good_step_frac=0.45, max_mean_dt_s=2.2)
                    if self._pool_count() < target_pool:
                        self._pack_routes(keys, 3.5, 5.5, 12, 3, "fb_relax3", zk_filter=zk,
                                          min_moving_frac=0.45, min_good_step_frac=0.35, max_mean_dt_s=2.8)

        # Last-resort global relax on ALL cached, brightness-verified routes if pool still tiny
        if self._pool_count() < max(int(quota_target) + 6, 45):
            all_rks = list(self.routes.keys())
            zks_left = sorted(set(self.routes[rk]["zip_name"] for rk in all_rks
                                  if self.routes[rk]["zip_name"] in self.zips))
            for zk in zks_left:
                self._ensure_brightness_for_zk(zk, all_rks)
            self._pack_routes(all_rks, 2.5, 4.0, 12, 4, "global_last_resort",
                              min_moving_frac=0.30, min_good_step_frac=0.25, max_mean_dt_s=3.5)

        candidates = []
        seq_registry = {}
        for rk in sorted(self.packed_by_route.keys()):
            chs = self.packed_by_route[rk]
            if not chs:
                continue
            sk = self._seq_key(rk)
            for c in chs:
                c["seq_key"] = sk
            candidates.extend(chs)
            info = self.routes[rk]
            zk = info["zip_name"]
            rec = self.route_cache[rk]
            ep_id = self._ep_for_route(rk)
            wh = rec.get("img_wh") or (1024, 512)
            seq_registry[sk] = {
                "seq_key": sk, "src_idx": 2, "ep": int(ep_id),
                "route_key": rk, "zip_name": zk,
                "tick_dt_s": self.TICK_DT_S, "fov": self.CAM_FOV, "pitch": self.CAM_PITCH,
                "src_w": int(wh[0]), "src_h": int(wh[1]), "n_rows": int(len(rec["tick"])),
            }

        if len(candidates) < 18:
            raise RuntimeError(
                "Source 3 (PDM-Lite) produced only %d candidate chunks (%d routes) after all relax "
                "passes and %d fallback zips (minimum 18 required so Source 3 gets >=12 chunks)." % (
                    len(candidates), len(seq_registry), fallback_opened))

        if used_fallback:
            self.source_short = "pdm_lite_multi_town"
            self.source_name = "autonomousvision/PDM_Lite_Carla_LB2 (Town03 + PDM-Lite fallback towns)"
        else:
            self.source_short = "pdm_lite_town03"
            self.source_name = "autonomousvision/PDM_Lite_Carla_LB2 (Town03)"

        towns_used = sorted(set(self.routes[rk]["zip_name"].split("/")[0] for rk in self.packed_by_route))
        zips_with_chunks = sorted(set(self.routes[rk]["zip_name"] for rk in self.packed_by_route))
        n_dark = sum(1 for r in self.route_cache.values() if r.get("dark") and r.get("sample_brightness") is not None)
        strides = [round(float(r["stem_stride_median"]), 2) for r in self.route_cache.values()
                   if r.get("stem_stride_median") is not None]
        med_stride_all = float(np.median(strides)) if strides else 1.0
        speed_notes = {}
        for r in self.route_cache.values():
            if r.get("tick") is not None and r.get("speed_unit_note"):
                key = str(r["speed_unit_note"]).split(" (")[0]
                speed_notes[key] = speed_notes.get(key, 0) + 1
        stats = {
            "speed_unit_notes": speed_notes,
            "zips_opened": len(self.zips),
            "primary_zips_opened": primary_opened,
            "fallback_zips_opened": fallback_opened,
            "used_fallback_towns": bool(used_fallback),
            "towns_used_for_chunks": towns_used,
            "zips_with_candidate_chunks": zips_with_chunks,
            "raw_stem_stride_median": med_stride_all,
            "zip_keys_opened": sorted(self.zips.keys()),
            "routes_tracked": len(self.routes),
            "routes_parsed": len(self.route_cache),
            "routes_dark_brightness_skipped": n_dark,
            "routes_with_candidates": len(seq_registry),
            "candidate_chunks": len(candidates),
            "tick_dt_s": self.TICK_DT_S,
            "src_fov_h": self.CAM_FOV,
            "src_pitch": self.CAM_PITCH,
            "scan_seconds": round(time.time() - t0, 1),
        }
        print("[Source 3] Scan summary: %s" % json.dumps(stats), flush=True)
        return candidates, seq_registry, stats

    def iter_processed_frames(self, seq_meta, pos_sorted):
        pos_sorted = sorted(set(int(p) for p in pos_sorted))
        if not pos_sorted:
            return
        route_key = seq_meta["route_key"]
        zk = self._canon_zip(seq_meta["zip_name"])
        rz = self.zips[zk]
        rgb_map = self.routes[route_key]["rgb"]
        raw_stems = self.route_cache[route_key]["stems"]

        for g0 in range(0, len(pos_sorted), 48):
            sub_pos = pos_sorted[g0:g0 + 48]
            entries = [rgb_map[int(raw_stems[p])] for p in sub_pos]
            blobs = rz.read_members(entries, max_span_bytes=16 * 1024 * 1024,
                                    merge_gap_bytes=2 * 1024 * 1024, max_workers=12, timeout=120.0)
            missing_n = sum(1 for e in entries if e["name"] not in blobs)
            if missing_n:
                raise RuntimeError("route %s: %d/%d rgb members missing after retries" % (
                    route_key, missing_n, len(entries)))
            for m0 in range(0, len(sub_pos), 16):
                mpos = sub_pos[m0:m0 + 16]
                mentries = entries[m0:m0 + 16]
                imgs = [decode_image_rgb(blobs[e["name"]]) for e in mentries]
                h0, w0 = int(imgs[0].shape[0]), int(imgs[0].shape[1])
                imgs = [im if (im.shape[0] == h0 and im.shape[1] == w0) else
                        im[:h0, :w0] for im in imgs]
                batch = np.stack(imgs, axis=0)
                proc_u8 = warp_batch_to_model_input(batch, fov_s=seq_meta["fov"], pitch_s=seq_meta["pitch"])
                for i, p in enumerate(mpos):
                    yield int(p), np.array(proc_u8[i], copy=True)
            del blobs

# =========================================================================
# H5 verification (matches trainer split + block purity + label alignment)
# =========================================================================

def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (float,)):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return float(obj)
    return obj


def verify_written_h5(path, n_per_cam, seed=42, val_frac=0.15, block_size=None):
    """Re-open written H5, check capstone Step 3 schema/shape assertions, exact trainer
    contiguous-block val split hash overlap, and block purity. n_per_cam is the length of
    steering / center_images / left_images / right_images (e.g. 6000), and total labels
    y_all = concat(steering_center, steering_left, steering_right) has 3*n_per_cam rows."""
    if block_size is None:
        block_size = CHUNK_LEN
    info = {}
    with h5py.File(path, "r") as f:
        for k in ("center_images", "left_images", "right_images", "steering",
                  "steering_center", "steering_left", "steering_right", "speed"):
            assert k in f, "Missing dataset in written H5: %s" % k
        n_steer = int(f["steering"].shape[0])
        shp_c = tuple(int(x) for x in f["center_images"].shape)
        shp_l = tuple(int(x) for x in f["left_images"].shape)
        shp_r = tuple(int(x) for x in f["right_images"].shape)
        assert shp_c == shp_l == shp_r, "Camera shapes differ: %s %s %s" % (shp_c, shp_l, shp_r)
        assert shp_c[0] == n_steer == n_per_cam, "Shape/label mismatch: shp_c=%s n_steer=%d expected n_per_cam=%d" % (
            shp_c, n_steer, n_per_cam)
        attrs = dict(f.attrs)
        assert int(attrs.get("input_height", 0)) == shp_c[1]
        assert int(attrs.get("input_width", 0)) == shp_c[2]
        assert int(attrs.get("input_channels", 3)) == shp_c[3]
        assert abs(float(attrs.get("steer_correction", 0.0))) < 1e-9
        assert f["center_images"].dtype == np.uint8
        assert int(f["speed"].shape[0]) == n_per_cam

        sc = f["steering_center"][:].astype(np.float32)
        sl = f["steering_left"][:].astype(np.float32)
        sr = f["steering_right"][:].astype(np.float32)
        assert np.allclose(f["steering"][:].astype(np.float32), sc, atol=1e-6), "steering != steering_center"
        y_all = np.concatenate([sc, sl, sr], axis=0)

        # Exact trainer logic (train_carla_cnn_colab.py lines 148-156 with default SEED=42, VAL_FRACTION=0.15)
        n_all = len(y_all)
        assert n_all == 3 * n_per_cam
        block_size = int(block_size)
        block_ids = np.arange(n_all) // block_size
        n_blocks = int(np.ceil(n_all / float(block_size)))
        unique_b = np.unique(block_ids)
        rng = np.random.RandomState(seed)
        rng.shuffle(unique_b)
        val_blocks = set(int(x) for x in unique_b[:max(1, int(round(n_blocks * val_frac)))].tolist())
        val_mask = np.array([int(b) in val_blocks for b in block_ids], dtype=bool)
        assert val_mask.sum() >= 100 and (~val_mask).sum() >= 100

        train_hashes, val_hashes = set(), set()
        for cam_idx, cam in enumerate(("center_images", "left_images", "right_images")):
            for s in range(0, n_per_cam, block_size):
                e = min(n_per_cam, s + block_size)
                global_row0 = cam_idx * n_per_cam + s
                global_row1 = cam_idx * n_per_cam + e - 1
                assert int(block_ids[global_row0]) == int(block_ids[global_row1]), \
                    "A %d-row slice crosses a trainer block boundary!" % block_size
                arr = f[cam][s:e, ::3, ::3, :]
                h = hashlib.md5(arr.tobytes()).hexdigest()
                b_id = int(block_ids[global_row0])
                if b_id in val_blocks:
                    val_hashes.add(h)
                else:
                    train_hashes.add(h)
        overlap = len(train_hashes & val_hashes)
        info["n_per_cam"] = int(n_per_cam)
        info["n_all_labels"] = int(n_all)
        info["val_blocks"] = int(len(val_blocks))
        info["n_blocks"] = int(n_blocks)
        info["train_val_block_hash_overlap"] = int(overlap)
        info["zero_steer_val_mae"] = float(np.mean(np.abs(y_all[val_mask])))
        info["mean_steer_val_mae"] = float(np.mean(np.abs(y_all[val_mask] - np.mean(y_all[~val_mask]))))
        info["steer_std_all"] = float(np.std(y_all))
        info["steer_std_center"] = float(np.std(sc))
        info["steer_min_all"] = float(np.min(y_all))
        info["steer_max_all"] = float(np.max(y_all))
        info["center_LS_R_pct"] = [float((sc < -0.04).mean() * 100.0),
                                   float((np.abs(sc) <= 0.04).mean() * 100.0),
                                   float((sc > 0.04).mean() * 100.0)]
        for idx in (0, n_per_cam // 2, n_per_cam - 1):
            for cam in ("center_images", "left_images", "right_images"):
                im = f[cam][idx]
                assert im.shape == shp_c[1:] and np.isfinite(im).all()
                assert float(im.std()) > 3.0, "Degenerate constant image in %s at idx=%d" % (cam, idx)
    assert info["train_val_block_hash_overlap"] == 0, "Block hashes overlap between train and val!"
    return info

# =========================================================================
# Per-source materialization with pixel-quality backups and hard flow gate
# =========================================================================

def _chunk_pixel_quality(arr):
    """arr: (chunk_len,66,200,3) uint8 -> (ok, info_dict). Rejects dark/black/blank frames
    and over-filled (>45% neutral 127 uncovered pixels) warps."""
    sub = arr[::10].astype(np.float32)
    mean_rgb = float(sub.mean())
    med_fstd = float(np.median(np.std(sub, axis=(1, 2, 3))))
    std_gray = float(sub.mean(axis=3).std())
    frac_127 = float(np.all(arr == 127, axis=3).mean())
    ok = (15.0 <= mean_rgb <= 230.0) and (med_fstd >= 4.0) and (std_gray >= 4.0) and (frac_127 < 0.45)
    return bool(ok), {
        "mean_rgb": round(mean_rgb, 2), "median_frame_std": round(med_fstd, 2),
        "gray_std": round(std_gray, 2), "frac_neutral127": round(frac_127, 4),
    }


def verify_and_materialize_source(adapter, candidates, seq_registry, quota, src_idx,
                                  chunk_len, chunk_cache_dir, seed=BUILD_SEED):
    """Materialize `quota` verified, non-overlapping chunks from one source.
    Honors select_balanced_chunks priority order (which prefers 1 chunk per sequence first
    and balances A/B/C steer tiers), fetches pixels once per sequence within each priority
    window, saves verified chunks to disk-backed .npy files (tiny RAM footprint), retries
    transient sequence fetch failures once, and substitutes later backup candidates for
    dark/blank/bad chunks. Enforces hard per-source flow sign gate before returning."""
    t0 = time.time()
    src_name = getattr(adapter, "source_name", "source_%d" % src_idx)
    src_short = getattr(adapter, "source_short", "src%d" % src_idx)
    quota = int(quota)
    if quota <= 0:
        return [], {"source_name": src_name, "chunks": 0, "flow_check": None}

    # Order priority list by cap-1-first sequence cap schedule; keep generous backup tail
    pool_n = min(len(candidates), max(quota * 4, quota + 48))
    sel, _ = select_balanced_chunks(candidates, pool_n, seed=seed + 17 * src_idx,
                                    span_weight=0.004 if src_idx == 0 else 0.0)
    sel_ids = set(id(c) for c in sel)
    priority = sel + [c for c in candidates if id(c) not in sel_ids]

    print("[%s] Materializing %d verified chunks (from %d candidates; priority pool %d)..." % (
        src_short, quota, len(candidates), len(priority)), flush=True)

    verified = []
    used_ids = set()
    failed_seq_count = {}
    seq_blacklist = set()
    deferred = []
    bad_pixel_chunks = 0
    window_size = 24

    for sweep in (0, 1):
        if len(verified) >= quota:
            break
        work_list = priority if sweep == 0 else deferred
        i = 0
        while i < len(work_list) and len(verified) < quota:
            window = []
            while i < len(work_list) and len(window) < window_size:
                ch = work_list[i]
                i += 1
                sk = str(ch["seq_key"])
                if id(ch) in used_ids or sk in seq_blacklist or sk not in seq_registry:
                    continue
                if sweep == 0 and failed_seq_count.get(sk, 0) >= 1:
                    continue  # deferred to sweep 1 for a single clean retry
                window.append(ch)
            if not window:
                continue
            for ch in window:
                used_ids.add(id(ch))

            by_sk = {}
            sk_order = []
            for ch in window:
                sk = str(ch["seq_key"])
                if sk not in by_sk:
                    by_sk[sk] = []
                    sk_order.append(sk)
                by_sk[sk].append(ch)

            metas_needed = [seq_registry[sk] for sk in sk_order if sk in seq_registry]
            if hasattr(adapter, "prefetch_sequences") and metas_needed:
                try:
                    adapter.prefetch_sequences(metas_needed)
                except Exception as e:
                    print("  [%s] prefetch_sequences warning: %s" % (src_short, str(e)[:160]), flush=True)

            ok_recs_by_id = {}
            for sk in sk_order:
                if sk not in by_sk:
                    continue
                chs_sk = by_sk[sk]
                seq_meta = seq_registry[sk]
                want_pos = sorted(set(int(p) for ch in chs_sk for p in ch["pos"].tolist()))
                frames_map = {}
                err = None
                gen = None
                try:
                    gen = adapter.iter_processed_frames(seq_meta, want_pos)
                    for p, im in gen:
                        frames_map[int(p)] = im
                except Exception as e:
                    err = str(e)[:200]
                finally:
                    if gen is not None and hasattr(gen, "close"):
                        try:
                            gen.close()
                        except Exception:
                            pass

                if err is not None or not frames_map:
                    failed_seq_count[sk] = failed_seq_count.get(sk, 0) + 1
                    print("  [%s] sequence %s fetch issue (%s) -> %s" % (
                        src_short, sk, err or "0 frames",
                        "deferred for 1 retry" if sweep == 0 else "blacklisted, using backups"), flush=True)
                    if sweep == 0:
                        deferred.extend(chs_sk)
                    else:
                        seq_blacklist.add(sk)
                    del frames_map
                    continue

                for ch in chs_sk:
                    cpos = ch["pos"]
                    if any(int(p) not in frames_map for p in cpos.tolist()):
                        bad_pixel_chunks += 1
                        continue
                    arr = np.stack([frames_map[int(p)] for p in cpos.tolist()], axis=0).astype(np.uint8)
                    ok, qinfo = _chunk_pixel_quality(arr)
                    if not ok:
                        bad_pixel_chunks += 1
                        continue
                    npy_path = os.path.join(
                        chunk_cache_dir, "src%d_verified_%03d.npy" % (src_idx, len(verified) + len(ok_recs_by_id)))
                    np.save(npy_path, arr)
                    t_arr = ch.get("tick", None)
                    if t_arr is None:
                        t_arr = np.arange(len(cpos), dtype=np.int64)
                    t_arr = np.asarray(t_arr, dtype=np.int64).reshape(-1)
                    if len(t_arr) != len(cpos):
                        t_arr = np.arange(len(cpos), dtype=np.int64)
                    ok_recs_by_id[id(ch)] = {
                        "npy_path": npy_path,
                        "seq_key": sk,
                        "src_idx": int(src_idx),
                        "ep": int(ch.get("ep", 0)),
                        "pos": np.asarray(ch["pos"], dtype=np.int64),
                        "tick": t_arr,
                        "tick_dt_s": float(ch.get("tick_dt_s", seq_meta.get("tick_dt_s", 0.05))),
                        "steer": np.asarray(ch["steer"], dtype=np.float32),
                        "speed": np.asarray(ch["speed"], dtype=np.float32),
                        "dt_eff_s": float(ch.get("dt_eff_s", seq_meta.get("tick_dt_s", 0.1))),
                        "mas": float(ch.get("mas", np.mean(np.abs(ch["steer"])))),
                        "mean_s": float(ch.get("mean_s", np.mean(ch["steer"]))),
                        "t_span_s": float(ch.get("t_span_s", 0.0)),
                        "mean_spd": float(ch.get("mean_spd", np.mean(ch["speed"]))),
                        "pixel_q": qinfo,
                    }
                del frames_map

            # Emit verified chunks strictly in window (priority) order
            for ch in window:
                if len(verified) >= quota:
                    break
                rec = ok_recs_by_id.get(id(ch))
                if rec is not None:
                    verified.append(rec)
            # Clean unused .npy files from candidates beyond quota so they never pollute disk
            for cid, rec in list(ok_recs_by_id.items()):
                if all(r["npy_path"] != rec["npy_path"] for r in verified):
                    try:
                        os.remove(rec["npy_path"])
                    except Exception:
                        pass
            if len(verified) % 10 < window_size or len(verified) >= quota:
                print("  [%s] verified %d / %d chunks (%.1fs)" % (
                    src_short, len(verified), quota, time.time() - t0), flush=True)

    if len(verified) < quota:
        raise RuntimeError(
            "Source %d (%s) only produced %d verified chunks, needed %d "
            "(candidates=%d, sequences_failed=%d, blacklisted_seqs=%d, bad_pixel_chunks=%d). "
            "Refusing to write partial-source H5." % (
                src_idx, src_name, len(verified), quota, len(candidates),
                len(failed_seq_count), len(seq_blacklist), bad_pixel_chunks))

    # Per-source hard steering-sign flow gate on covered canonical band (rows 10:46)
    chunk_views = [np.load(r["npy_path"], mmap_mode="r") for r in verified]
    steer_cat = np.concatenate([np.asarray(r["steer"], dtype=np.float32) for r in verified])
    dts = [float(r["dt_eff_s"]) for r in verified]
    chunk_times_s = [
        np.asarray(r["tick"], dtype=np.float64) * float(r.get("tick_dt_s", r.get("dt_eff_s", 0.1)))
        for r in verified
    ]
    flow = visual_steer_sign_check(chunk_views, steer_cat, chunk_dts=dts, block_len=chunk_len,
                                   max_pairs=400, row_band=(10, 46), target_sep_s=0.5,
                                   chunk_times_s=chunk_times_s)
    del chunk_views

    st_all = np.concatenate([np.asarray(r["steer"], dtype=np.float32) for r in verified])
    sp_all = np.concatenate([np.asarray(r["speed"], dtype=np.float32) for r in verified])
    seq_set = set(r["seq_key"] for r in verified)
    tier_counts = {"A": 0, "B": 0, "C": 0}
    for r in verified:
        tier_counts[_tier_name(r)] += 1

    src_stats = {
        "source_idx": int(src_idx),
        "source_name": src_name,
        "source_short": src_short,
        "chunks": int(quota),
        "images": int(quota * chunk_len),
        "unique_sequences_used": int(len(seq_set)),
        "steer_mean": float(st_all.mean()),
        "steer_std": float(st_all.std()),
        "steer_min": float(st_all.min()),
        "steer_max": float(st_all.max()),
        "left_pct": float((st_all < -0.04).mean() * 100.0),
        "straight_pct": float((np.abs(st_all) <= 0.04).mean() * 100.0),
        "right_pct": float((st_all > 0.04).mean() * 100.0),
        "mean_speed_kmh": float(sp_all.mean()),
        "tiers_A_B_C": tier_counts,
        "flow_check": flow,
        "bad_pixel_chunks_skipped": int(bad_pixel_chunks),
        "sequences_with_fetch_failures": int(len(failed_seq_count)),
        "materialize_seconds": round(time.time() - t0, 1),
    }
    if hasattr(adapter, "_slab_bytes_fetched"):
        src_stats["exact_slab_mib"] = round(adapter._slab_bytes_fetched / 1048576.0, 2)
        src_stats["exact_slab_ranges"] = int(adapter._slab_http_calls)
        src_stats["exact_slabs_fetched"] = int(adapter._slabs_fetched)
    if hasattr(adapter, "_close_exact_handles"):
        try:
            adapter._close_exact_handles(keep_ep=None, max_open=0)
        except Exception:
            pass
    if hasattr(adapter, "_slab_cache"):
        try:
            adapter._slab_cache.clear()
        except Exception:
            pass
    print("[%s] Per-source flow sign check: %s" % (src_short, json.dumps(flow)), flush=True)
    if not flow["sign_consistent"] or flow["n_pairs"] < 20:
        raise RuntimeError("HARD FAIL: Source %d (%s) failed visual steering-sign verification "
                           "(corr=%.4f, n_pairs=%d; require corr < -0.10 and n_pairs >= 20)." % (
                               src_idx, src_name, flow["corr_steer_vs_dx"], flow["n_pairs"]))
    print("[%s] Per-source summary: steer_std=%.4f L/S/R=%.1f/%.1f/%.1f%% seqs=%d tiers=%s" % (
        src_short, src_stats["steer_std"], src_stats["left_pct"], src_stats["straight_pct"],
        src_stats["right_pct"], len(seq_set), tier_counts), flush=True)
    return verified, src_stats

# =========================================================================
# Full 3-source build pipeline
# =========================================================================

def build_dataset(adapters, h5_out_path, n_chunks_per_bucket=N_CHUNKS_PER_BUCKET,
                  chunk_len=CHUNK_LEN, seed=BUILD_SEED):
    t_start = time.time()
    if len(adapters) != 3:
        raise ValueError("Expected exactly 3 source adapters, got %d" % len(adapters))
    n_per_cam = int(n_chunks_per_bucket * chunk_len)
    total_chunks = int(3 * n_chunks_per_bucket)
    total_images = int(3 * n_per_cam)

    chunk_cache_dir = tempfile.mkdtemp(prefix="carla_verified_chunks_")
    try:
        # 1. Metadata-only candidate scan per source
        init_hints = [int(round(total_chunks * float(w) / 3.0)) * 3 for w in SOURCE_WEIGHTS]
        cands_list, reg_list, scan_stats_list = [], [], []
        for s, ad in enumerate(adapters):
            cands, reg, st = ad.scan_candidates(init_hints[s])
            if len(cands) < 3:
                raise RuntimeError("Source %d (%s) produced only %d candidate chunks during scan." % (
                    s, getattr(ad, "source_name", s), len(cands)))
            cands_list.append(cands)
            reg_list.append(reg)
            scan_stats_list.append(st)
            print("Source %d scan ready: %d candidates from %d sequences" % (
                s + 1, len(cands), len(reg)), flush=True)

        # 2. Balanced quotas (multiples of 3 summing to total_chunks, e.g. [42, 39, 39])
        quotas = compute_source_quotas([len(c) for c in cands_list], total_chunks, SOURCE_WEIGHTS, unit=3)
        print("Per-source chunk quotas: %s (sum=%d; images=%s; total images=%d)" % (
            quotas, sum(quotas), [q * chunk_len for q in quotas], total_images), flush=True)

        # 3. Fetch pixels only for selected candidates (+ backup replacement) & verify per source
        recs_by_src, src_stats_list = [], []
        for s, ad in enumerate(adapters):
            recs, sst = verify_and_materialize_source(
                ad, cands_list[s], reg_list[s], quotas[s], s, chunk_len, chunk_cache_dir, seed=seed)
            sst["scan_stats"] = _json_safe(scan_stats_list[s])
            recs_by_src.append(recs)
            src_stats_list.append(sst)
            if s == 0 and isinstance(ad, Source1Adapter) and ad.ep_source.mode == "local":
                # All Source 1 verified chunks are already saved as .npy; free raw HDF5 cache
                shutil.rmtree(ad.ep_source.cache_dir, ignore_errors=True)

        all_recs = recs_by_src[0] + recs_by_src[1] + recs_by_src[2]
        assert len(all_recs) == total_chunks

        # 4. Prove global (source, sequence, row_pos) disjointness across ALL 18,000 images
        pos_set = set()
        seq_pos_map = {}
        for r in all_recs:
            skey = (int(r["src_idx"]), str(r["seq_key"]))
            seen_in_seq = seq_pos_map.setdefault(skey, set())
            cpos = [int(p) for p in r["pos"].tolist()]
            assert len(cpos) == chunk_len and len(set(cpos)) == chunk_len, "Duplicate row inside a chunk!"
            for p in cpos:
                if p in seen_in_seq:
                    raise AssertionError("Overlapping row pos %d in sequence %s across chosen chunks!" % (p, skey))
                seen_in_seq.add(p)
                tup = (int(r["src_idx"]), str(r["seq_key"]), p)
                assert tup not in pos_set
                pos_set.add(tup)
        assert len(pos_set) == total_images, "Global unique frame tuples %d != %d" % (len(pos_set), total_images)
        del pos_set, seq_pos_map

        # 5. Assign to trainer cam arrays (bucket b -> cam array b) with non-adjacent seq ordering
        buckets, bucket_info = assign_chunks_to_buckets(all_recs, n_buckets=3, seed=seed)
        assert bucket_info["adjacent_same_seq_blocks"] == 0, "Adjacent blocks share a sequence!"

        center = np.empty((n_per_cam, IN_H, IN_W, 3), dtype=np.uint8)
        left = np.empty((n_per_cam, IN_H, IN_W, 3), dtype=np.uint8)
        right = np.empty((n_per_cam, IN_H, IN_W, 3), dtype=np.uint8)
        sc = np.empty(n_per_cam, dtype=np.float32)
        sl = np.empty(n_per_cam, dtype=np.float32)
        sr = np.empty(n_per_cam, dtype=np.float32)
        speed = np.zeros(n_per_cam, dtype=np.float32)

        cam_arrays = (center, left, right)
        cam_labels = (sc, sl, sr)
        for b in range(3):
            tgt_x, tgt_y = cam_arrays[b], cam_labels[b]
            assert len(buckets[b]) == n_chunks_per_bucket
            for k, rec in enumerate(buckets[b]):
                s0, s1 = k * chunk_len, (k + 1) * chunk_len
                block_img = np.load(rec["npy_path"])
                assert block_img.shape == (chunk_len, IN_H, IN_W, 3)
                tgt_x[s0:s1] = block_img
                tgt_y[s0:s1] = rec["steer"]
                if b == 0:
                    speed[s0:s1] = rec["speed"]
        print("Assembled center/left/right arrays (%d rows each, %d blocks of %d total)." % (
            n_per_cam, bucket_info["n_blocks"], chunk_len), flush=True)

        # 6. H5 attributes (canonical camera pose -> exported config -> run_my_model.py)
        mix_attr_brief = {
            "format_version": 1,
            "builder": MARKER,
            "total_images": total_images,
            "chunk_len": chunk_len,
            "per_source": [
                {
                    "idx": s, "name": src_stats_list[s]["source_name"],
                    "chunks": src_stats_list[s]["chunks"], "images": src_stats_list[s]["images"],
                    "steer_std": round(src_stats_list[s]["steer_std"], 4),
                    "flow_corr": round(src_stats_list[s]["flow_check"]["corr_steer_vs_dx"], 4),
                    "unique_seqs": src_stats_list[s]["unique_sequences_used"],
                }
                for s in range(3)
            ],
            "steer_convention": "CARLA -1=left, +1=right (true vehicle steer, no side-cam offsets)",
            "alignment": "pinhole rotation homography to canonical 288x200 fov=90 pitch=-15 then crop 35:20 -> 66x200 RGB",
            "uncovered_fill": 127,
        }
        attrs = {
            "input_height": IN_H, "input_width": IN_W, "input_channels": 3,
            "source_width": SRC_W, "source_height": SRC_H,
            "crop": CROP, "fov": float(FOV), "color": "rgb",
            "normalize": "udacity", "layout": "nhwc",
            "steer_scale": 1.0, "steer_correction": 0.0,
            "cam_x": float(CAM_X), "cam_y": float(CAM_Y), "cam_z": float(CAM_Z), "cam_pitch": float(CAM_PITCH),
            "dataset_source": "multi_source_carla_mix",
            "source_mix": json.dumps(_json_safe(mix_attr_brief), sort_keys=True),
            "builder_marker": MARKER,
        }
        write_carla_h5(h5_out_path, center, left, right, sc, sl, sr, speed, attrs)
        h5_verify = verify_written_h5(h5_out_path, n_per_cam=n_per_cam, seed=seed, val_frac=0.15, block_size=chunk_len)
        print("Written H5 verification: %s" % json.dumps(_json_safe(h5_verify)), flush=True)

        all_steer_labels = np.concatenate([sc, sl, sr])
        corrs = [src_stats_list[s]["flow_check"]["corr_steer_vs_dx"] for s in range(3)]
        summary = {
            "marker": MARKER,
            "dataset_source": "multi_source_carla_mix",
            "n_per_cam": int(n_per_cam),
            "total_images": int(total_images),
            "chunk_len": int(chunk_len),
            "n_blocks": int(bucket_info["n_blocks"]),
            "quotas_chunks_per_source": [int(q) for q in quotas],
            "sources": src_stats_list,
            "source_mix_attr": mix_attr_brief,
            "bucket_info": bucket_info,
            "steer_std": float(np.std(all_steer_labels)),
            "steer_std_center_array": float(np.std(sc)),
            "hlc_check": scan_stats_list[0].get("hlc_check_advisory") if isinstance(scan_stats_list[0], dict) else None,
            "flow_check": {
                "corr_steer_vs_dx": float(min(corrs)),
                "per_source_corrs": [float(c) for c in corrs],
                "all_sources_sign_consistent": True,
                "n_pairs_total": int(sum(s["flow_check"]["n_pairs"] for s in src_stats_list)),
            },
            "episodes_used_for_chunks": int(sum(s["unique_sequences_used"] for s in src_stats_list)),
            "tiers": {t: int(sum(s["tiers_A_B_C"][t] for s in src_stats_list)) for t in ("A", "B", "C")},
            "h5_verify": h5_verify,
            "h5_size_mb": float(os.path.getsize(h5_out_path) / 1048576.0),
            "build_seconds": float(time.time() - t_start),
        }
        summary = _json_safe(summary)

        try:
            _plot_dataset_preview(h5_out_path, center, sc, summary)
        except Exception as e:
            print("Preview plot skipped (non-fatal): %s" % str(e)[:200], flush=True)
        return summary, center, sc
    finally:
        shutil.rmtree(chunk_cache_dir, ignore_errors=True)

def _plot_dataset_preview(h5_path, center, sc, summary):
    """Save a PNG preview + steering histogram next to the H5 on Colab (best-effort)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_png = os.path.splitext(h5_path)[0] + "_preview.png"
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    idxs = np.linspace(0, center.shape[0] - 1, 8).astype(int)
    for k, ax in enumerate(axes.flat):
        idx = int(idxs[k])
        ax.imshow(center[idx])
        ax.set_title("row %d | steer %.3f" % (idx, float(sc[idx])), fontsize=9)
        ax.axis("off")
    fig.suptitle("3-source canonical mix preview (rows 0..N of center_images)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=90)
    plt.close(fig)

    hist_png = os.path.splitext(h5_path)[0] + "_steer_hist.png"
    with h5py.File(h5_path, "r") as f:
        y_all = np.concatenate([f["steering_center"][:], f["steering_left"][:], f["steering_right"][:]])
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.hist(y_all, bins=61, range=(-1.0, 1.0), color="steelblue", alpha=0.85)
    ax2.set_title("All 18,000 steering labels (concat center/left/right)")
    ax2.set_xlabel("steer (-1=left, +1=right)")
    ax2.set_ylabel("count")
    fig2.tight_layout()
    fig2.savefig(hist_png, dpi=90)
    plt.close(fig2)
    print("Saved preview PNGs: %s , %s" % (out_png, hist_png), flush=True)


def main_colab():
    t0 = time.time()
    print("=== %s: 3-source CARLA H5 builder ===" % MARKER, flush=True)
    if os.path.isdir("/content"):
        free_gb = shutil.disk_usage("/content").free / (1024.0 ** 3)
        print("Free disk on /content: %.1f GiB" % free_gb, flush=True)
        if free_gb < 20.0:
            raise RuntimeError("Need at least 20 GiB free on /content (have %.1f GiB)" % free_gb)
    np.random.seed(BUILD_SEED)

    # 1. Source 1 episode reader (ParallelRangeFile HTTP Range + chunk-index prefetch, local fallback)
    ep_src, pre_meta = detect_source_mode()
    ad1 = Source1Adapter(ep_src, pre_meta=pre_meta)
    ad2 = Source2Adapter(cache_dir="/content/kamwoh_cache")
    ad3 = Source3PDMAdapter()

    summary, _, _ = build_dataset([ad1, ad2, ad3], LOCAL_H5_PATH)

    if COPY_TO_DRIVE:
        _copy_to_google_drive(LOCAL_H5_PATH, DRIVE_H5_PATH, summary, DRIVE_INFO_PATH)
        info_local = "/content/carla_data_build_info.json"
        with open(info_local, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        if not os.path.exists(DRIVE_INFO_PATH):
            shutil.copyfile(info_local, DRIVE_INFO_PATH)

    # Clean temporary raw downloads so VM disk stays light (H5 + info JSON stay)
    for d in ("/content/seg_src_cache", "/content/kamwoh_cache"):
        try:
            if os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)
        except Exception:
            pass

    print("\n================ BUILD COMPLETE (%.1f min) ================" % ((time.time() - t0) / 60.0), flush=True)
    print("Local H5 : %s (%.1f MiB)" % (LOCAL_H5_PATH, summary["h5_size_mb"]), flush=True)
    if COPY_TO_DRIVE:
        print("Drive H5 : %s" % DRIVE_H5_PATH, flush=True)
        print("Drive info: %s" % DRIVE_INFO_PATH, flush=True)
    print("Quotas (chunks per source): %s" % summary["quotas_chunks_per_source"], flush=True)
    print("Total images: %d (n_per_cam=%d) | steer_std=%.4f" % (
        summary["total_images"], summary["n_per_cam"], summary["steer_std"]), flush=True)
    for s in summary["sources"]:
        print("  - %-38s chunks=%d seqs=%d steer_std=%.4f flow_corr=%.4f" % (
            s["source_short"], s["chunks"], s["unique_sequences_used"],
            s["steer_std"], s["flow_check"]["corr_steer_vs_dx"]), flush=True)
    print("NEXT STEPS:", flush=True)
    print("  1. Switch Colab runtime to T4 GPU (Runtime -> Change runtime type -> T4 GPU) and reconnect.", flush=True)
    print("  2. In Step 2 set DATA_SOURCE = 'drive' and STEER_CORRECTION = None (FORCE_REUPLOAD = False).", flush=True)
    print("  3. Run Step 1 -> Step 2 -> Step 3 -> Step 4 (Step 4 writes train_carla_cnn_colab.py).", flush=True)
    print("  4. Run the photometric augmentation patcher cell (colab_enable_photometric_aug.py) between Step 4 and Step 5.", flush=True)
    print("  5. Run Step 5 -> Step 6 -> Step 7 to train and download carla_cnn_model_bundle.zip.", flush=True)


# =========================================================================
# Paste-ready single-cell entry point (Phase A v2.2, CPU Colab runtime)
# =========================================================================
def _phaseA_preflight():
    import sys as _sys
    print("[pre-flight] python=%s h5py=%s MARKER=%s" % (
        _sys.version.split()[0], h5py.__version__, MARKER), flush=True)
    assert MARKER == "multi_source_carla_builder_v2_2", "Wrong builder marker: %s" % MARKER
    try:
        has_gci = bool(hasattr(h5py.h5d.DatasetID, "get_chunk_info_by_coord"))
    except Exception:
        has_gci = False
    print("[pre-flight] h5py DatasetID.get_chunk_info_by_coord available: %s (True expected on Colab h5py>=3.6)" % has_gci, flush=True)

    # 1. Strict mode cross-chunk guard / disjoint-position smoke check (no network).
    gt = 16
    tick = np.arange(2400, dtype=np.int64)
    steer = (0.06 * np.sin(np.arange(2400) * 0.03)).astype(np.float64)
    speed = np.full(2400, 18.0, dtype=np.float64)
    chs1 = pack_route_chunks(
        seq_key="preflight_seq", tick=tick, steer=steer, speed=speed, ep_num=200001,
        min_speed_kmh=6.0, min_mean_speed_kmh=8.0, chunk_len=CHUNK_LEN, tick_dt_s=0.25,
        guard_ticks=gt, forbidden=None, max_chunks=2, seed=42)
    assert len(chs1) >= 1, "preflight strict pass 1 produced no chunks"
    all_pos = set()
    pass1_tick_lists = []
    for c in chs1:
        assert np.all(c["speed"] >= 6.0 - 1e-6), "strict mode row below min_speed_kmh"
        assert len(c["pos"]) == CHUNK_LEN == 150
        p = [int(x) for x in c["pos"]]
        assert p == sorted(p) and len(set(p)) == len(p), "pos not ascending/unique"
        assert all_pos.isdisjoint(p), "pos overlap"
        all_pos.update(p)
        ts = sorted(int(x) for x in c["tick"])
        assert ts == sorted(int(tick[x]) for x in p)
        assert float(c["mean_spd"]) >= 8.0 - 1e-6
        for other_ts in pass1_tick_lists:
            assert min(abs(a - b) for a in ts for b in other_ts) > gt, "intra-call chunk guard failed"
        pass1_tick_lists.append(ts)
    prev_ticks = set(t for ts in pass1_tick_lists for t in ts)
    forb = ticks_guard_forbidden(prev_ticks, gt)
    forbidden_snapshot = set(forb)
    chs2 = pack_route_chunks(
        seq_key="preflight_seq", tick=tick, steer=steer, speed=speed, ep_num=200001,
        min_speed_kmh=6.0, min_mean_speed_kmh=8.0, chunk_len=CHUNK_LEN, tick_dt_s=0.25,
        guard_ticks=gt, forbidden=forb, max_chunks=2, seed=43)
    assert set(forb) == forbidden_snapshot, "pack_route_chunks mutated forbidden input"
    pass2_tick_lists = []
    for c in chs2:
        p = [int(x) for x in c["pos"]]
        assert all_pos.isdisjoint(p), "pos overlap across passes"
        all_pos.update(p)
        ts = sorted(int(x) for x in c["tick"])
        for t in ts:
            assert all(abs(t - t0) > gt for t0 in prev_ticks), "cross-pass tick guard failed"
        pass2_tick_lists.append(ts)
    print("[pre-flight] strict pack_route_chunks guard/disjoint checks OK (%d + %d chunks)" % (
        len(chs1), len(chs2)), flush=True)

    # 2. Short red-light-interrupted route check (PDM-Lite ~150-row routes).
    n_s = 160
    tick_s = np.arange(n_s, dtype=np.int64)
    speed_s = np.full(n_s, 24.0)
    steer_s = 0.2 * np.sin(np.arange(n_s) * 0.09)
    speed_s[35:58] = 0.0   # 23 stationary frames -> only 137 rows >= 6 km/h (< 150!)
    steer_s[35:58] = 0.0
    chs_strict_s = pack_route_chunks(
        "s3_short", tick_s, steer_s, speed_s, 300001,
        min_speed_kmh=6.0, min_mean_speed_kmh=9.0, min_moving_frac=1.0,
        guard_ticks=16, max_chunks=2, seed=7)
    assert chs_strict_s == [], "strict mode must reject route with <150 rows >= min_speed"
    chs_relax_s = pack_route_chunks(
        "s3_short", tick_s, steer_s, speed_s, 300001,
        min_speed_kmh=6.0, min_mean_speed_kmh=9.0, min_moving_frac=0.70,
        min_good_step_frac=0.5, max_mean_dt_s=1.5, guard_ticks=16, max_chunks=2, seed=7)
    assert len(chs_relax_s) >= 1, "v2.1 relaxed packer failed on 160-row route with red-light stop"
    pos_s_used = set()
    ticks_s_used = set()
    for pass_k, (mf, gt2) in enumerate(((0.70, 16), (0.55, 16), (0.45, 12))):
        f_tick = ticks_guard_forbidden(ticks_s_used, gt2)
        f_pos = set(pos_s_used)
        snap_t, snap_p = set(f_tick), set(f_pos)
        got = pack_route_chunks(
            "s3_short", tick_s, steer_s, speed_s, 300001,
            min_speed_kmh=4.5, min_mean_speed_kmh=7.0, min_moving_frac=mf,
            min_good_step_frac=0.4, max_mean_dt_s=2.2, guard_ticks=gt2,
            forbidden=f_tick, forbidden_pos=f_pos, max_chunks=2, seed=100 + pass_k)
        assert set(f_tick) == snap_t and set(f_pos) == snap_p, "forbidden input mutated"
        for c in got:
            cp = [int(x) for x in c["pos"]]
            assert len(cp) == 150 and len(set(cp)) == 150 and min(cp) >= 0 and max(cp) < n_s
            assert len(pos_s_used.intersection(cp)) == 0, "pos overlap across passes"
            assert np.all(tick_s[c["pos"]] == c["tick"])
            assert c["moving_frac"] >= mf - 1e-6 and float(c["speed"].mean()) >= 7.0 - 1e-4
            for tv in c["tick"].tolist():
                assert tv not in ticks_s_used
                ticks_s_used.add(int(tv))
            pos_s_used.update(cp)
    print("[pre-flight] short-route relaxed packing + cross-pass pos disjoint OK (%d pos used)" % len(pos_s_used), flush=True)

    # 2b. v2.2 exact-slab merge / tile assembly check (no network).
    m_spans, m_pieces = _merge_exact_byte_intervals(
        [(100, 300), (304, 500), (900, 1100)],
        gap_bytes=8, max_span_bytes=1024, piece_bytes=256)
    assert m_spans == [(100, 500), (900, 1100)], "exact span merge wrong: %s" % (m_spans,)
    assert sum(b - a for a, b in m_pieces) == 600, "exact piece split wrong"
    _slab = np.zeros((2, 2, 4, 1), dtype=np.uint8)
    _raw = np.arange(16, dtype=np.uint8).tobytes()
    _assemble_slab_from_ranges(_slab, [(0, 8, 0, 0, 0, 0, 8), (8, 16, 0, 0, 2, 0, 8)],
                               {(0, 16): _raw}, (2, 2, 2, 1))
    assert np.array_equal(_slab[:, :, 0:2, 0], np.arange(8, dtype=np.uint8).reshape(2, 2, 2))
    assert np.array_equal(_slab[:, :, 2:4, 0], np.arange(8, 16, dtype=np.uint8).reshape(2, 2, 2))
    print("[pre-flight] v2.2 exact HDF5 slab merge + tile assembly OK", flush=True)

    # 3. Early Google Drive mount on Colab so sign-in prompt appears NOW, not after a 1h build.
    if COPY_TO_DRIVE and os.name == "posix" and os.path.isdir("/content"):
        from google.colab import drive as _gdrive
        if not os.path.ismount("/content/drive"):
            print("[pre-flight] Mounting Google Drive NOW (complete the Google sign-in prompt if shown)...", flush=True)
            _gdrive.mount("/content/drive")
        assert os.path.isdir("/content/drive/MyDrive"), "Drive mount did not produce /content/drive/MyDrive"
        print("[pre-flight] Google Drive mounted and MyDrive accessible (H5 will copy here at end).", flush=True)
    else:
        print("[pre-flight] Drive early-mount skipped (not on Colab /content or COPY_TO_DRIVE=False).", flush=True)







if __name__ == "__main__":
    try:
        _phaseA_preflight()
        main_colab()
    except Exception as exc:
        print("\n================ BUILD FAILED ================")
        print("ERROR: %s" % exc)
        traceback.print_exc()
        raise
