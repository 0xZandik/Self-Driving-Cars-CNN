# Paste this entire file into ONE Colab code cell (for example a NEW empty cell at the bottom of capstone.ipynb).
# Pilot inspection of 1 online CARLA dataset shard (immanuelpeter/carla-autopilot-images):
#   - Downloads 1 parquet shard (~480 MB) DIRECTLY onto the Colab VM -> 0 MB downloaded on your PC.
#   - Uses CPU only (no GPU needed). Does NOT modify /content/carla_data.h5, Step 2 settings, or Steps 4-7.
#   - Prints label/camera/steering-sign statistics between REPORT START and REPORT END markers.
#   - Displays 3 side-by-side panels (FRONT_LEFT | FRONT | FRONT_RIGHT) inline and saves /content/pilot_1..3.jpg.
#   - Deletes the downloaded parquet shard from Colab disk at the end (unless IM_KEEP_PARQUET=True).

IM_SHARD_INDEX = int(globals().get("IM_SHARD_INDEX", 0))     # 0..310 (311 shards total); 0 is fine for a pilot
IM_KEEP_PARQUET = bool(globals().get("IM_KEEP_PARQUET", False))  # set True only if you plan to convert this shard next


def _ish_run():
    import collections
    import importlib
    import io
    import os
    import shutil
    import subprocess
    import sys
    import time

    import numpy as np
    from PIL import Image, ImageDraw
    from IPython.display import display

    lines = []

    def rlog(msg=""):
        lines.append(str(msg))
        print(str(msg), flush=True)

    def live(msg=""):
        print(str(msg), flush=True)

    def ensure_pkg(import_name, pip_name):
        try:
            return importlib.import_module(import_name)
        except ImportError:
            live("Installing %s on Colab VM ..." % pip_name)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])
            return importlib.import_module(import_name)

    def decode_rgb(item):
        if item is None or not isinstance(item, dict) or not item.get("bytes"):
            return None
        try:
            return Image.open(io.BytesIO(item["bytes"])).convert("RGB")
        except Exception:
            return None

    def horiz_shift_px(center_im, side_im):
        a = np.asarray(center_im.convert("L"), dtype=np.float32)
        b = np.asarray(side_im.convert("L").resize(center_im.size), dtype=np.float32)
        h, w = a.shape
        y0, y1 = int(0.35 * h), int(0.85 * h)
        bh = y1 - y0
        a = a[y0:y1] - a[y0:y1].mean()
        b = b[y0:y1] - b[y0:y1].mean()
        win = np.outer(np.hanning(bh), np.hanning(w))
        fa = np.fft.fft2(a * win)
        fb = np.fft.fft2(b * win)
        cc = np.real(np.fft.ifft2(fb * np.conj(fa)))
        idx = np.unravel_index(int(np.argmax(cc)), cc.shape)
        dy, dx = int(idx[0]), int(idx[1])
        if dx > w // 2:
            dx -= w
        if dy > bh // 2:
            dy -= bh
        peak_ratio = float(cc.max() / max(float(np.median(np.abs(cc))), 1e-6))
        return dx, dy, peak_ratio

    pq = ensure_pkg("pyarrow.parquet", "pyarrow")

    shard_rel = "data/train-%05d-of-00311.parquet" % IM_SHARD_INDEX
    shard_url = "https://huggingface.co/datasets/immanuelpeter/carla-autopilot-images/resolve/main/" + shard_rel
    parquet_path = "/content/im_shard%d.parquet" % IM_SHARD_INDEX

    rlog("Shard URL: %s" % shard_url)
    rlog("Colab VM free disk before download: %.1f GB" % (shutil.disk_usage("/content").free / 1e9))
    rlog("Existing /content/carla_data.h5 untouched? %s" % os.path.exists("/content/carla_data.h5"))

    live("Downloading shard onto Colab VM (resumable curl, 0 bytes on your PC)...")
    t0 = time.time()
    rc = 1
    for attempt in range(1, 16):
        p = subprocess.Popen([
            "curl", "-sS", "-L", "--http1.1", "-C", "-",
            "--connect-timeout", "30", "--max-time", "600",
            "-o", parquet_path, shard_url,
        ])
        while p.poll() is None:
            time.sleep(5)
            sz = os.path.getsize(parquet_path) if os.path.exists(parquet_path) else 0
            el = time.time() - t0
            live("  downloaded %.0f MB (%.1f MB/s elapsed avg) [%ds, attempt %d]" % (
                sz / 1e6, sz / max(el, 1) / 1e6, el, attempt))
        rc = p.returncode
        if rc == 0:
            break
        live("  curl exited rc=%d; resuming partial file in 3s (attempt %d/15)..." % (rc, attempt))
        time.sleep(3)
    if rc != 0:
        raise RuntimeError("Download failed after 15 resume attempts (last curl rc=%d)" % rc)

    sz_mb = os.path.getsize(parquet_path) / 1e6
    rlog("Downloaded shard: %.1f MB in %.1f s (avg %.1f MB/s)" % (sz_mb, time.time() - t0, sz_mb / max(time.time() - t0, 0.1)))

    pf = pq.ParquetFile(parquet_path)
    names = pf.schema_arrow.names
    n_rows = pf.metadata.num_rows
    rlog("")
    rlog("=== SCHEMA (%d columns, %d rows, %d row groups) ===" % (len(names), n_rows, pf.metadata.num_row_groups))
    for i, n in enumerate(names):
        rlog("  [%2d] %-28s %s" % (i, n, str(pf.schema_arrow.field(i).type)[:70]))

    non_img = [c for c in names if not c.lower().startswith("image")]
    tbl = pf.read(columns=non_img)
    d = {c: tbl[c].to_pylist() for c in non_img}
    rlog("")
    rlog("=== NON-IMAGE COLUMN SAMPLES & NON-NULL COUNTS ===")
    for c in non_img:
        vals = d[c]
        non_null = sum(1 for v in vals if v is not None)
        sample = next((v for v in vals if v is not None), None)
        s_str = str(sample)[:60].encode("ascii", "backslashreplace").decode("ascii")
        rlog("  %-26s non-null=%5d/%5d  sample=%s" % (c, non_null, n_rows, s_str))

    def pick_col(exact_candidates, substr_candidates=()):
        lower = {n.lower(): n for n in names}
        for c in exact_candidates:
            if c.lower() in lower:
                return lower[c.lower()]
        for s in substr_candidates:
            for n in names:
                if s.lower() in n.lower():
                    return n
        return None

    def col_arr(col_name, dtype=np.float64, default=np.nan):
        if col_name is None:
            return np.full(n_rows, default, dtype=dtype)
        return np.asarray([default if v is None else v for v in d[col_name]], dtype=dtype)

    c_steer = pick_col(["steer", "steering", "steering_angle"])
    c_speed = pick_col(["speed_kmh", "speed", "velocity"])
    c_thr = pick_col(["throttle", "gas"])
    c_brk = pick_col(["brake"])
    c_map = pick_col(["map_name", "map", "town"])
    c_run = pick_col(["run_id", "run", "episode_id", "episode", "session_id"])
    c_frame = pick_col(["frame", "frame_index", "frame_id", "step"])
    c_yaw = pick_col(["rotation_yaw", "yaw", "ego_yaw"], ["yaw"])
    c_ts = pick_col(["timestamp", "time", "sim_time"], ["time"])
    rlog("")
    rlog("Resolved columns: steer=%s speed=%s thr=%s brk=%s map=%s run=%s frame=%s yaw=%s ts=%s" % (
        c_steer, c_speed, c_thr, c_brk, c_map, c_run, c_frame, c_yaw, c_ts))

    steer = col_arr(c_steer)
    speed = col_arr(c_speed, default=0.0)
    thr = col_arr(c_thr, default=0.0)
    brk = col_arr(c_brk, default=0.0)

    def steer_stats(arr, label):
        s = arr[np.isfinite(arr)]
        if len(s) == 0:
            rlog("%s: EMPTY" % label)
            return
        rlog("%s (n=%d): min=%.4f max=%.4f mean=%+.4f std=%.4f" % (label, len(s), s.min(), s.max(), s.mean(), s.std()))
        rlog("  pct p1/p5/p25/p50/p75/p95/p99: %s" % [round(float(np.percentile(s, q)), 4) for q in (1, 5, 25, 50, 75, 95, 99)])
        rlog("  L(<-0.04)=%.1f%%  straight(|s|<=0.04)=%.1f%%  R(>0.04)=%.1f%%  |steer|>0.10=%.1f%%  |steer|>0.20=%.1f%%" % (
            (s < -0.04).mean() * 100, (np.abs(s) <= 0.04).mean() * 100, (s > 0.04).mean() * 100,
            (np.abs(s) > 0.10).mean() * 100, (np.abs(s) > 0.20).mean() * 100))
        rlog("  unique values rounded to 3 decimals: %d" % int(np.unique(np.round(s, 3)).size))

    rlog("")
    rlog("=== MAP / RUN BREAKDOWN ===")
    if c_map:
        maps_arr = np.array([str(v) for v in d[c_map]])
        for m, cnt in collections.Counter(maps_arr.tolist()).most_common():
            mask = maps_arr == m
            sub_s = steer[mask]
            sub_s = sub_s[np.isfinite(sub_s)]
            rlog("  map=%-18s n=%5d steer mean=%+.4f std=%.4f  mean speed=%.1f" % (
                m, int(mask.sum()), float(sub_s.mean()) if len(sub_s) else 0.0,
                float(sub_s.std()) if len(sub_s) else 0.0, float(np.nanmean(speed[mask]))))
    else:
        maps_arr = np.array(["unknown"] * n_rows)

    run_ids = np.array([str(v) for v in d[c_run]]) if c_run else np.array(["all"] * n_rows)
    frames = col_arr(c_frame, dtype=np.int64, default=-1)
    if (frames < 0).all():
        frames = np.arange(n_rows, dtype=np.int64)
    yaw = col_arr(c_yaw, default=np.nan)
    ts = col_arr(c_ts, default=np.nan)
    rcnt = collections.Counter(run_ids.tolist())
    rlog("Distinct runs: %d (min rows/run=%d, max=%d)" % (len(rcnt), min(rcnt.values()), max(rcnt.values())))

    rlog("")
    rlog("=== STEER DISTRIBUTION ===")
    steer_stats(steer, "ALL frames steer")
    moving = np.isfinite(speed) & (speed > 5.0)
    steer_stats(steer[moving], "MOVING (>5 km/h) steer")
    rlog("Speed (km/h): min=%.2f median=%.2f mean=%.2f p95=%.2f max=%.2f | moving=%.1f%% slow(<1)=%.1f%%" % (
        np.nanmin(speed), np.nanmedian(speed), np.nanmean(speed), np.nanpercentile(speed, 95), np.nanmax(speed),
        moving.mean() * 100, (speed < 1.0).mean() * 100))
    rlog("Brake>0.05: %.1f%% | Throttle mean=%.3f (>0.05: %.1f%%)" % ((brk > 0.05).mean() * 100, np.nanmean(thr), (thr > 0.05).mean() * 100))

    rlog("")
    rlog("=== TEMPORAL / SIGN CHECK (steer vs yaw rate per run) ===")
    dt_all = []
    lag_corrs = dict((k, []) for k in range(-3, 4))
    for rid in sorted(set(run_ids.tolist())):
        idx = np.where(run_ids == rid)[0]
        order = idx[np.argsort(frames[idx])]
        if len(order) < 20:
            continue
        st = steer[order]
        yw = yaw[order]
        sp = speed[order]
        t = ts[order]
        f = frames[order].astype(np.float64)
        dt_step = np.diff(t) if np.isfinite(t).all() else np.diff(f)
        valid_dt = dt_step[(dt_step > 0) & (dt_step < 2.0)]
        if len(valid_dt):
            dt_all.extend(valid_dt.tolist())
        if np.isfinite(yw).mean() < 0.9:
            continue
        rate = np.full(len(order), np.nan)
        for j in range(len(order) - 1):
            dy = (yw[j + 1] - yw[j] + 180.0) % 360.0 - 180.0
            dti = (t[j + 1] - t[j]) if (np.isfinite(t[j + 1]) and np.isfinite(t[j]) and (t[j + 1] - t[j]) > 0) else (f[j + 1] - f[j])
            if dti > 0:
                rate[j] = dy / dti
        for k in range(-3, 4):
            s_a, r_a = [], []
            for j in range(4, len(order) - 5):
                jj = j + k
                if 0 <= jj < len(order) and np.isfinite(st[j]) and np.isfinite(rate[jj]) and sp[j] > 8.0:
                    s_a.append(st[j])
                    r_a.append(rate[jj])
            if len(s_a) > 30:
                cval = float(np.corrcoef(s_a, r_a)[0, 1])
                if np.isfinite(cval):
                    lag_corrs[k].append(cval)

    if dt_all:
        med_dt = float(np.median(dt_all))
        rlog("Median frame spacing dt=%.4f s (%.1f Hz)" % (med_dt, 1.0 / max(med_dt, 1e-6)))
    else:
        rlog("No valid timestamp column; yaw rate computed per frame-index step.")
    rlog("Mean corr(steer[t], yaw_rate[t+k]) across runs (k in frame steps):")
    for k in range(-3, 4):
        vals = lag_corrs[k]
        if vals:
            rlog("  k=%+d: mean corr=%+.4f (across %d runs)" % (k, float(np.mean(vals)), len(vals)))
    c_best_k = max(range(-3, 4), key=lambda k: abs(float(np.mean(lag_corrs[k])) if lag_corrs[k] else 0.0))
    c_best = float(np.mean(lag_corrs[c_best_k])) if lag_corrs[c_best_k] else 0.0
    c_next1 = float(np.mean(lag_corrs[1])) if lag_corrs[1] else 0.0
    rlog("Strongest lag is k=%+d (corr=%+.3f); corr at k=+1 (steer leads yaw by 1 frame, normal driving physics) = %+.3f" % (
        c_best_k, c_best, c_next1))
    ref_c = c_next1 if abs(c_next1) > 0.05 else c_best
    if ref_c > 0.15:
        rlog("SIGN CONCLUSION: corr is POSITIVE (%+.3f). Positive yaw change + positive steer means steer>0 turns yaw positively." % ref_c)
        rlog("  In standard CARLA VehicleControl.steer, -1=LEFT and +1=RIGHT (+yaw in Unreal is right). Verify visually on the 3 panels below:")
        rlog("  NEGATIVE steer panel should show a road bending LEFT (car needs left turn); POSITIVE steer panel should show road bending RIGHT.")
    elif ref_c < -0.15:
        rlog("SIGN CONCLUSION: corr is NEGATIVE (%+.3f) -> steer sign may be INVERTED vs CARLA (-1=left,+1=right)! MUST check visually on panels below." % ref_c)
    else:
        rlog("SIGN CONCLUSION: weak correlation (%+.3f) -> rely on visual check of the 3 panels below to confirm steer sign." % ref_c)

    rlog("")
    rlog("=== CAMERA IMAGES CHECK ===")
    img_cols = {
        "front": pick_col(["image_front", "center", "image_center", "image"]),
        "left": pick_col(["image_front_left", "front_left", "left", "image_left"]),
        "right": pick_col(["image_front_right", "front_right", "right", "image_right"]),
    }
    rlog("Resolved image columns: %s" % img_cols)
    read_cols = [c for c in img_cols.values() if c is not None]
    itbl = pf.read(columns=read_cols) if read_cols else None
    raw_imgs = dict((k, (itbl[c].to_pylist() if (itbl is not None and c is not None) else [None] * n_rows)) for k, c in img_cols.items())

    sizes = dict((k, collections.Counter()) for k in img_cols)
    valid = dict((k, np.zeros(n_rows, dtype=bool)) for k in img_cols)
    for k in img_cols:
        for i, item in enumerate(raw_imgs[k]):
            if isinstance(item, dict) and item.get("bytes"):
                valid[k][i] = True
                try:
                    im = Image.open(io.BytesIO(item["bytes"]))
                    sizes[k][(im.size, im.format)] += 1
                except Exception:
                    pass
        rlog("  %-6s non-null: %d / %d (%.1f%%)  sizes/formats top3: %s" % (
            k, int(valid[k].sum()), n_rows, valid[k].mean() * 100, sizes[k].most_common(3)))

    all3 = valid["front"] & valid["left"] & valid["right"]
    rlog("Rows with ALL 3 front views non-null: %d / %d (%.1f%%)" % (int(all3.sum()), n_rows, all3.mean() * 100))

    if all3.sum() >= 8:
        mads_l, mads_r, sh_l, sh_r = [], [], [], []
        for i in np.where(all3)[0][:16]:
            ci = decode_rgb(raw_imgs["front"][i])
            li = decode_rgb(raw_imgs["left"][i])
            ri = decode_rgb(raw_imgs["right"][i])
            if ci is not None and li is not None and ri is not None and ci.size == li.size == ri.size:
                a = np.asarray(ci, dtype=np.float32)
                mads_l.append(float(np.mean(np.abs(a - np.asarray(li, dtype=np.float32)))))
                mads_r.append(float(np.mean(np.abs(a - np.asarray(ri, dtype=np.float32)))))
                sh_l.append(horiz_shift_px(ci, li))
                sh_r.append(horiz_shift_px(ci, ri))
        if mads_l:
            rlog("Mean abs pixel diff vs center (0.0 = exact duplicate!): left=%.2f (min %.2f), right=%.2f (min %.2f)" % (
                np.mean(mads_l), np.min(mads_l), np.mean(mads_r), np.min(mads_r)))
            dx_l_med = float(np.median([x[0] for x in sh_l]))
            dx_r_med = float(np.median([x[0] for x in sh_r]))
            rlog("Horizontal feature shift of side image vs center (dx>0 = features shifted right, expected for a LEFT-yawed camera):")
            rlog("  left  view: median dx=%+.1f px, dy=%+.1f px, median peak/med ratio=%.1f" % (
                dx_l_med, np.median([x[1] for x in sh_l]), np.median([x[2] for x in sh_l])))
            rlog("  right view: median dx=%+.1f px, dy=%+.1f px, median peak/med ratio=%.1f" % (
                dx_r_med, np.median([x[1] for x in sh_r]), np.median([x[2] for x in sh_r])))
            w0 = sizes["front"].most_common(1)[0][0][0][0]
            dx_abs = abs(dx_l_med)
            f15, f20, f30 = [dx_abs / np.tan(np.radians(a)) for a in (15, 20, 30)]
            rlog("  If side-cam yaw is 15/20/30 deg -> implied focal f = %.0f / %.0f / %.0f px -> HFOV for W=%d = %.1f / %.1f / %.1f deg" % (
                f15, f20, f30, w0,
                2 * np.degrees(np.arctan((w0 / 2.0) / max(f15, 1.0))),
                2 * np.degrees(np.arctan((w0 / 2.0) / max(f20, 1.0))),
                2 * np.degrees(np.arctan((w0 / 2.0) / max(f30, 1.0)))))

    rlog("")
    rlog("=== 3 SAMPLE PANELS (displayed below: FRONT_LEFT | FRONT | FRONT_RIGHT) ===")
    candidates = np.where(valid["front"] & moving)[0]
    if len(candidates) < 30:
        candidates = np.where(valid["front"])[0]
    neg_pool = candidates[steer[candidates] < -0.05]
    pos_pool = candidates[steer[candidates] > 0.05]
    str_pool = candidates[np.abs(steer[candidates]) < 0.01]

    picks = []
    if len(neg_pool) > 0:
        tgt = np.percentile(steer[neg_pool], 15)
        picks.append(("pilot_1.jpg", "NEGATIVE STEER (<0 = LEFT in CARLA)", int(neg_pool[np.argmin(np.abs(steer[neg_pool] - tgt))])))
    if len(str_pool) > 0:
        picks.append(("pilot_2.jpg", "NEAR-STRAIGHT STEER", int(str_pool[len(str_pool) // 2])))
    if len(pos_pool) > 0:
        tgt = np.percentile(steer[pos_pool], 85)
        picks.append(("pilot_3.jpg", "POSITIVE STEER (>0 = RIGHT in CARLA)", int(pos_pool[np.argmin(np.abs(steer[pos_pool] - tgt))])))

    for fname, tag, idx in picks:
        ci = decode_rgb(raw_imgs["front"][idx])
        li = decode_rgb(raw_imgs["left"][idx])
        ri = decode_rgb(raw_imgs["right"][idx])
        if ci is None:
            continue
        base_w, base_h = ci.size
        panel_h = 340
        panel_w = int(round(base_w * panel_h / float(base_h)))
        canvas = Image.new("RGB", (panel_w * 3 + 20, panel_h + 54), (25, 25, 25))
        draw = ImageDraw.Draw(canvas)
        info = "%s | row=%d run=%s map=%s frame=%d steer=%+.4f speed=%.1f thr=%.2f brk=%.2f" % (
            tag, idx, run_ids[idx][:16], maps_arr[idx], int(frames[idx]), steer[idx], speed[idx], thr[idx], brk[idx])
        draw.text((8, 6), info[:150], fill=(255, 255, 120))
        draw.text((8, 23), "Panel 1=FRONT_LEFT | Panel 2=FRONT (center) | Panel 3=FRONT_RIGHT | native=%dx%d" % (base_w, base_h), fill=(220, 220, 220))
        for k, (im, lab) in enumerate(zip((li, ci, ri), ("FRONT_LEFT", "FRONT (CENTER)", "FRONT_RIGHT"))):
            x0 = 5 + k * (panel_w + 5)
            if im is None:
                draw.rectangle([x0, 48, x0 + panel_w, 48 + panel_h], outline=(120, 120, 120))
                draw.text((x0 + 12, 48 + panel_h // 2), "%s MISSING" % lab, fill=(255, 100, 100))
            else:
                canvas.paste(im.resize((panel_w, panel_h)), (x0, 48))
            draw.rectangle([x0, 48, x0 + panel_w, 68], fill=(0, 0, 0))
            draw.text((x0 + 6, 51), lab, fill=(0, 255, 255))
        canvas.save("/content/" + fname, format="JPEG", quality=88)
        rlog("Panel %s:" % fname)
        display(canvas)

    if not IM_KEEP_PARQUET:
        try:
            os.remove(parquet_path)
            rlog("Cleaned up %s from Colab disk (preview JPEGs kept in /content/)." % parquet_path)
        except Exception as e:
            rlog("Note: could not delete parquet: %s" % e)
    else:
        rlog("Kept %s on Colab disk because IM_KEEP_PARQUET=True." % parquet_path)

    report_text = "\n".join(lines)
    print("\n\n================ REPORT START (copy from here) ================")
    print(report_text)
    print("================ REPORT END (to here) ================")
    return report_text


_ish_report = _ish_run()
