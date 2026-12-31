# -*- coding: utf-8 -*-
"""
colab_enable_photometric_aug.py
===============================
Idempotent Colab helper: run AFTER Step 4 (which writes /content/train_carla_cnn_colab.py)
and BEFORE Step 5 (training). Works on Colab (Python 3.10+) and local Python 3.7+.

It patches TWO things in train_carla_cnn_colab.py:
  1. preprocess(): training-only photometric augmentation (brightness/contrast/gamma
     inside [0,1], then back to [-1,1]) plus existing horizontal flip. Validation
     (preprocess_val) is untouched, so val MAE stays comparable and leak-free.
  2. cfg dict: adds cam_x/cam_y/cam_z/cam_pitch read from carla_data.h5 attributes into
     carla_cnn_config.json so local run_my_model.py spawns the camera at the exact
     canonical pose (1.5, 0.0, 2.4 m, pitch -15 deg).

Safe to run multiple times (marker 'photometric_aug_v1' and 'cam_pitch' prevent double work).
Does NOT change model architecture -> exported H5 / ONNX have no preprocessing layers.
"""
import ast
import json
import os
import re
import sys

PREPROCESS_SRC = r'''def preprocess(x, y):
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
    return x, y'''

CAM_LINES = [
    '    "cam_x": float(attrs.get("cam_x", 1.5)),',
    '    "cam_y": float(attrs.get("cam_y", 0.0)),',
    '    "cam_z": float(attrs.get("cam_z", 2.4)),',
    '    "cam_pitch": float(attrs.get("cam_pitch", -15.0)),',
]


def _fn_span(lines, fn_node, tree):
    start = fn_node.lineno
    for d in getattr(fn_node, "decorator_list", []):
        start = min(start, d.lineno)
    if hasattr(fn_node, "end_lineno"):
        return start, int(fn_node.end_lineno)
    nxt = len(lines) + 1
    for sib in tree.body:
        if sib.lineno > fn_node.lineno:
            nxt = min(nxt, sib.lineno)
    end = nxt - 1
    while end > start and lines[end - 1].strip() == "":
        end -= 1
    return start, end


def patch_trainer(path="/content/train_carla_cnn_colab.py"):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            "Trainer file not found: %s. Run notebook Step 4 (%%writefile) first!" % path)
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    text = raw.replace("\r\n", "\n")
    tree = ast.parse(text)
    pre_node = None
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "preprocess":
            pre_node = n
            break
    if pre_node is None:
        raise RuntimeError("Could not find top-level preprocess() in %s" % path)

    lines = text.split("\n")
    s, e = _fn_span(lines, pre_node, tree)
    old_seg = "\n".join(lines[s - 1:e])
    changed_pre = "photometric_aug_v1" not in old_seg
    if changed_pre:
        lines[s - 1:e] = PREPROCESS_SRC.splitlines()

    text2 = "\n".join(lines)
    tlines = text2.split("\n")
    cfg_start = None
    for i, l in enumerate(tlines):
        if re.match(r"^cfg\s*=\s*\{", l):
            cfg_start = i
            break
    changed_cfg = False
    if cfg_start is not None:
        cfg_end = None
        for j in range(cfg_start + 1, len(tlines)):
            if tlines[j].rstrip() == "}":
                cfg_end = j
                break
        if cfg_end is not None:
            block = "\n".join(tlines[cfg_start:cfg_end + 1])
            if '"cam_pitch"' not in block and "'cam_pitch'" not in block:
                anchor = None
                for j in range(cfg_start, cfg_end):
                    if "steer_convention" in tlines[j]:
                        anchor = j
                        break
                if anchor is None:
                    anchor = cfg_end
                tlines[anchor:anchor] = CAM_LINES
                changed_cfg = True

    new_text = "\n".join(tlines)
    if not new_text.endswith("\n"):
        new_text += "\n"
    # Verify syntax AND that preprocess_val is still the clean normalization only
    t_new = ast.parse(new_text)
    for n in t_new.body:
        if isinstance(n, ast.FunctionDef) and n.name == "preprocess_val":
            vsrc = ast.get_source_segment(new_text, n) if hasattr(ast, "get_source_segment") else ""
            if vsrc and "photometric" in vsrc.lower():
                raise AssertionError("preprocess_val must NOT be modified")

    if changed_pre or changed_cfg:
        out_text = new_text.replace("\n", "\r\n") if "\r\n" in raw else new_text
        tmp = path + ".tmp_photo_patch"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            f.write(out_text)
        os.replace(tmp, path)

    summary = {
        "path": os.path.abspath(path),
        "preprocess_patched_now": bool(changed_pre),
        "cfg_cam_added_now": bool(changed_cfg),
        "ok": True,
    }
    print("[photometric_aug] %s" % json.dumps(summary), flush=True)
    print("[photometric_aug] preprocess: %s | cfg cam_*: %s" % (
        "patched" if changed_pre else "already patched (no-op)",
        "added" if changed_cfg else "already present (no-op)"), flush=True)
    return summary


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "/content/train_carla_cnn_colab.py"
    patch_trainer(p)
