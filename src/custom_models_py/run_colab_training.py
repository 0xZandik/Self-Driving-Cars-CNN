r"""Orchestrate Colab GPU training from Windows using official google-colab-cli.

Features:
- Uses isolated venv at C:\Users\YourUserName\.colab-cli-venv (never touches CARLA's Python 3.7).
- Hard wall-clock timeouts on every CLI subprocess (stdin closed so it can never hang on a prompt).
- Chunked parallel dataset upload (16 MiB parts -> ~21 MiB base64 JSON body, safely under
  Google's frontend ~32 MB HTTP body limit that breaks single-shot large uploads), with
  byte-exact size verification and automatic cleanup of parts on both sides.
- Stops any stale same-name VM before allocating a new one, and stops the VM on exit
  (unless --keep-vm) so you never burn Colab GPU quota by accident.
- Verifies downloaded .onnx and .h5 locally on Python 3.7 (--dry-run, no CARLA needed).

Run with the isolated Python 3.13 venv:
  & "C:\Users\YourUserName\.colab-cli-venv\Scripts\python.exe" "C:\CARLA_Root\PY_MY_MODEL\run_colab_training.py" --data "C:\CARLA_Root\PY_MY_MODEL\dataset\carla_data.h5"

Prerequisite (one-time): log in to Google via BAT\8_Login_Colab_CLI.bat
"""
import argparse
import concurrent.futures
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VENV_SCRIPTS = r"C:\Users\YourUserName\.colab-cli-venv\Scripts"
COLAB_EXE = os.path.join(VENV_SCRIPTS, "colab.exe")
PY37 = r"C:\Users\YourUserName\AppData\Local\Programs\Python\Python37\python.exe"

DEFAULT_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB -> ~21.3 MiB after base64 in JSON body


def run_cmd(args, timeout=600, check=True, stream=True, quiet=False):
    """Run a subprocess with a REAL hard wall-clock timeout and closed stdin.

    Returns (returncode, combined_stdout_stderr_text).
    """
    if not quiet:
        print("\n$ " + " ".join('"%s"' % a if " " in a else a for a in args), flush=True)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    p = subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )

    q = queue.Queue()
    chunks = []

    def reader():
        try:
            for line in p.stdout:
                q.put(line)
        except Exception:
            pass
        finally:
            q.put(None)

    t = threading.Thread(target=reader, daemon=True)
    t.start()

    deadline = time.time() + float(timeout) if timeout else None
    timed_out = False
    while True:
        if deadline is not None:
            rem = deadline - time.time()
            if rem <= 0:
                timed_out = True
                break
            wait_s = min(0.5, rem)
        else:
            wait_s = 0.5
        try:
            item = q.get(timeout=wait_s)
        except queue.Empty:
            if p.poll() is not None:
                # Drain remaining lines already in pipe
                while True:
                    try:
                        item = q.get_nowait()
                    except queue.Empty:
                        break
                    if item is None:
                        break
                    chunks.append(item)
                    if stream and not quiet:
                        print(item, end="", flush=True)
                break
            continue
        if item is None:
            break
        chunks.append(item)
        if stream and not quiet:
            print(item, end="", flush=True)

    if timed_out:
        try:
            p.kill()
        except Exception:
            pass
        p.wait(timeout=10)
        raise RuntimeError("Command timed out after %s seconds: %s" % (timeout, args[:4]))

    rc = p.wait(timeout=30)
    out = "".join(chunks)
    if check and rc != 0:
        raise RuntimeError("Command failed (exit %d):\n%s" % (rc, out[-4000:]))
    return rc, out


_PUBLIC_API = None  # None = CLI default, True = force Public API, False = force Tunnel API


def colab_base():
    if not os.path.exists(COLAB_EXE):
        raise RuntimeError("colab.exe not found at %s" % COLAB_EXE)
    if _PUBLIC_API is True:
        return [COLAB_EXE, "--public-api"]
    if _PUBLIC_API is False:
        return [COLAB_EXE, "--no-public-api"]
    return [COLAB_EXE]


def check_login():
    global _PUBLIC_API
    print("Checking Google Colab login status...", flush=True)
    try:
        rc, out = run_cmd(colab_base() + ["whoami"], timeout=60, check=False, stream=False)
    except Exception as e:
        print("Could not run 'colab whoami': %s" % e)
        return False
    if rc != 0 or "Enter the authorization code" in out or "Scopes:" not in out:
        return False

    # Verify the OAuth consent actually granted Colab scopes (users often miss Google's
    # permission checkboxes on the unverified-app screen -> token has only openid/email/profile
    # and every Colab API call returns 401 Unauthorized).
    if "colaboratory" not in out and "cloud-platform" not in out:
        print("Token exists, but MISSING Colab permissions (scopes only cover email/profile).")
        print("whoami output:\n%s" % out[-1200:])
        print("\nGoogle's consent screen has checkboxes for extra permissions; they were left unticked.")
        print("Fix: run BAT\\8_Login_Colab_CLI.bat again - it clears the cached token and re-opens consent.")
        print("On Google's 'Select what...' screen, click 'Select all' / tick EVERY checkbox, then Continue.")
        return False

    # Probe which API endpoint this account/token can reach (also refreshes cached settings flags).
    try:
        rc_api, api_out = run_cmd(colab_base() + ["test-public-api"], timeout=120, check=False, stream=False)
    except Exception as e:
        print("Could not run 'colab test-public-api': %s" % e)
        return False
    pub_ok = bool(re.search(r"Public API[^\n]*:\s*OK", api_out))
    tun_ok = bool(re.search(r"Tunnel API[^\n]*:\s*OK", api_out))
    if tun_ok:
        _PUBLIC_API = False
    elif pub_ok:
        _PUBLIC_API = True
    else:
        print("Token scopes look OK, but Colab API access failed on BOTH endpoints:")
        print(api_out[-1500:])
        print("If you have never used Colab on this Google account, open https://colab.research.google.com/ once,")
        print("click 'New notebook', accept Terms of Service and let a runtime connect, then try again.")
        print("Otherwise re-run BAT\\8_Login_Colab_CLI.bat to re-authorize.")
        return False

    try:
        rc, out = run_cmd(colab_base() + ["sessions"], timeout=60, check=False, stream=False)
    except Exception as e:
        print("Could not run 'colab sessions': %s" % e)
        return False
    if rc != 0:
        print("colab sessions returned non-zero:\n%s" % out[-1500:])
        return False
    print("Colab CLI is authenticated (%s API reachable)." % ("Tunnel" if tun_ok else "Public"))
    return True


def run_remote_snippet(session, code, env_vars=None, timeout=600, check=True, stream=True):
    """Write a temporary local .py file and execute it on the Colab VM via colab exec -f."""
    fd, tmp_path = tempfile.mkstemp(suffix=".py", prefix="colab_snippet_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(code)
        args = colab_base() + ["exec", "-s", session, "-f", tmp_path, "--timeout", str(timeout)]
        for k, v in (env_vars or {}).items():
            args += ["--env", "%s=%s" % (k, v)]
        return run_cmd(args, timeout=timeout + 180, check=check, stream=stream)
    finally:
        try:
            os.remove(tmp_path)
        except Exception:
            pass


PART_PREFIX = "carla_data_part_"
# NOTE on paths: ContentsClient talks to Jupyter's /api/contents/<path> endpoint whose
# root on Colab is "/" (so "content/foo" = /content/foo on the VM filesystem). Proven by
# colab_cli's own install command uploading to f"content/{name}" and reading "/content/{name}".
# Always pass "content/<name>" to colab upload/download, and "/content/<name>" inside VM Python.
CHUNK_CLEAN_CODE = (
    "import glob, os\n"
    "paths = glob.glob('/content/" + PART_PREFIX + "*.bin') + glob.glob('/" + PART_PREFIX + "*.bin') + glob.glob('" + PART_PREFIX + "*.bin')\n"
    "for p in set(paths):\n"
    "    try: os.remove(p)\n"
    "    except Exception: pass\n"
    "print('Cleaned stale upload parts on VM.')\n"
)

CONCAT_CODE = (
    "import glob, os\n"
    "parts = sorted(glob.glob('/content/" + PART_PREFIX + "*.bin'))\n"
    "if not parts:\n"
    "    parts = sorted(glob.glob('" + PART_PREFIX + "*.bin'))\n"
    "if not parts:\n"
    "    parts = sorted(glob.glob('/" + PART_PREFIX + "*.bin'))\n"
    "expected_parts = int(os.environ['EXPECTED_PARTS'])\n"
    "expected_size = int(os.environ['EXPECTED_SIZE'])\n"
    "assert len(parts) == expected_parts, 'Expected %d parts, found %d: %s' % (expected_parts, len(parts), parts)\n"
    "total = 0\n"
    "dest = '/content/carla_data.h5'\n"
    "with open(dest, 'wb') as out:\n"
    "    for p in parts:\n"
    "        with open(p, 'rb') as inp:\n"
    "            while True:\n"
    "                b = inp.read(4 * 1024 * 1024)\n"
    "                if not b: break\n"
    "                out.write(b)\n"
    "                total += len(b)\n"
    "        print('Merged %s (%d bytes so far)' % (os.path.basename(p), total), flush=True)\n"
    "assert total == expected_size, 'Size mismatch: got %d expected %d' % (total, expected_size)\n"
    "with open(dest, 'rb') as chk:\n"
    "    sig = chk.read(8)\n"
    "assert sig == b'\\x89HDF\\r\\n\\x1a\\n', 'Reassembled file is not valid HDF5!'\n"
    "for p in parts:\n"
    "    os.remove(p)\n"
    "print('SUCCESS: /content/carla_data.h5 assembled, %.1f MB, parts cleaned up.' % (total / 1048576.0), flush=True)\n"
)


def upload_dataset_chunked(session, local_path, chunk_bytes=DEFAULT_CHUNK_BYTES, workers=4):
    file_size = os.path.getsize(local_path)
    n_parts = (file_size + chunk_bytes - 1) // chunk_bytes
    print("Dataset size: %.1f MB -> %d chunks of %.0f MiB (uploading with %d parallel workers)" % (
        file_size / 1048576.0, n_parts, chunk_bytes / 1048576.0, workers), flush=True)

    # Remove any leftover parts from previous interrupted uploads on VM
    run_remote_snippet(session, CHUNK_CLEAN_CODE, timeout=120, check=False, stream=True)

    tmp_dir = tempfile.mkdtemp(prefix="carla_h5_parts_")
    part_paths = []
    try:
        # Slice locally into fixed-size part files
        with open(local_path, "rb") as f:
            for i in range(n_parts):
                data = f.read(chunk_bytes)
                ppath = os.path.join(tmp_dir, "%s%05d.bin" % (PART_PREFIX, i))
                with open(ppath, "wb") as pf:
                    pf.write(data)
                part_paths.append(ppath)

        completed = [0]
        lock = threading.Lock()
        t_up = time.time()

        def upload_one(idx_pp):
            idx, pp = idx_pp
            remote_name = "content/" + PART_PREFIX + "%05d.bin" % idx
            rc, out = run_cmd(
                colab_base() + ["upload", "-s", session, pp, remote_name],
                timeout=900, check=False, stream=False,
            )
            if rc != 0:
                # One retry after short pause (transient network hiccup)
                time.sleep(3.0)
                rc, out = run_cmd(
                    colab_base() + ["upload", "-s", session, pp, remote_name],
                    timeout=900, check=False, stream=False,
                )
            if rc != 0:
                raise RuntimeError("Failed uploading chunk %d/%d:\n%s" % (idx + 1, n_parts, out[-1500:]))
            with lock:
                completed[0] += 1
                done = completed[0]
            elapsed = time.time() - t_up
            mb_done = min(done * chunk_bytes, file_size) / 1048576.0
            mb_total = file_size / 1048576.0
            print("  Uploaded chunk %d/%d (%d/%d done, %.0f/%.0f MB, %.1f min elapsed)" % (
                idx + 1, n_parts, done, n_parts, mb_done, mb_total, elapsed / 60.0), flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(upload_one, item) for item in enumerate(part_paths)]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()  # propagate any exception

        # Reassemble on Colab VM and verify byte size + HDF5 signature
        run_remote_snippet(
            session,
            CONCAT_CODE,
            env_vars={"EXPECTED_PARTS": str(n_parts), "EXPECTED_SIZE": str(file_size)},
            timeout=600,
            check=True,
            stream=True,
        )
    finally:
        # Remove local temp part files
        for pp in part_paths:
            try:
                if os.path.exists(pp):
                    os.remove(pp)
            except Exception:
                pass
        try:
            os.rmdir(tmp_dir)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description="Train CARLA CNN on Google Colab GPU via google-colab-cli")
    ap.add_argument("--data", default=os.path.join(HERE, "dataset", "carla_data.h5"), help="Local carla_data.h5 path")
    ap.add_argument("--gpu", default="T4", help="GPU type: T4 (default), L4, G4, A100, H100, or 'cpu' for CPU runtime")
    ap.add_argument("--session", default="carla_cnn", help="Colab session name (default carla_cnn)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.0002)
    ap.add_argument("--turn-balance", type=float, default=0.5)
    ap.add_argument("--steer-correction", type=float, default=None, help="Override per-camera labels with steer +/- corr")
    ap.add_argument("--no-flip-aug", action="store_true")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "models"), help="Local folder to save downloaded model + config")
    ap.add_argument("--upload-workers", type=int, default=4, help="Parallel chunk upload threads (default 4; lower to 1-2 on slow internet)")
    ap.add_argument("--chunk-mb", type=int, default=16, help="Chunk size in MiB (default 16, must stay well below 24 MB)")
    ap.add_argument("--reuse-vm", action="store_true", help="Reuse existing --session VM (skip colab new)")
    ap.add_argument("--skip-upload", action="store_true", help="Skip uploading dataset (carla_data.h5 already on VM)")
    ap.add_argument("--keep-vm", action="store_true", help="Do NOT stop the Colab VM when done (for fast follow-up runs)")
    ap.add_argument("--stop", action="store_true", help="Only stop the named --session VM and exit")
    args = ap.parse_args()

    if args.stop:
        run_cmd(colab_base() + ["stop", "-s", args.session], timeout=120, check=False)
        return 0

    if not check_login():
        print("\n" + "=" * 72)
        print("Google Colab login is not ready yet (see message above).")
        print("Do this once: double-click BAT\\8_Login_Colab_CLI.bat (it clears incomplete tokens")
        print("and walks you through consent), or paste in PowerShell:")
        print('  & "%s" logout' % COLAB_EXE)
        print('  & "%s" sessions' % COLAB_EXE)
        print("Open the URL it prints, sign in, and TICK EVERY PERMISSION CHECKBOX ('Select all')")
        print("before clicking Continue. Then copy Google's code and paste it at the prompt.")
        print("If it's your first time using Colab on this Google account, also open")
        print("https://colab.research.google.com/ once in your browser to accept the terms.")
        print("=" * 72)
        return 2

    # Validate local dataset HDF5 magic bytes
    if not args.skip_upload:
        if not os.path.exists(args.data):
            print("ERROR: Dataset not found:", args.data)
            print("Collect data first with collect_carla_data.py")
            return 2
        with open(args.data, "rb") as f:
            sig = f.read(8)
        if sig != b"\x89HDF\r\n\x1a\n":
            print("ERROR: File does not look like an HDF5 file:", args.data)
            return 2
        print("Dataset OK: %s (%.1f MB)" % (args.data, os.path.getsize(args.data) / (1024.0 * 1024.0)))

    os.makedirs(args.out_dir, exist_ok=True)
    vm_created = False
    overall_ok = False

    try:
        if not args.reuse_vm:
            # Stop any stale session with the same name so GPU assignments never leak
            run_cmd(colab_base() + ["stop", "-s", args.session], timeout=60, check=False, stream=False)
            new_args = colab_base() + ["new", "-s", args.session]
            if args.gpu.lower() not in ("cpu", "none"):
                new_args += ["--gpu", args.gpu.upper()]
            run_cmd(new_args, timeout=600, check=True)
            vm_created = True
            time.sleep(3)
        else:
            vm_created = True

        # Install packages on Colab VM (non-fatal here because training script also ensures them)
        try:
            run_cmd(
                colab_base() + ["install", "-s", args.session, "tf-keras", "tf2onnx", "onnx==1.15.0", "onnxruntime"],
                timeout=900, check=False,
            )
        except Exception as e:
            print("Note: colab install step warning (training script will retry via pip): %s" % e)

        if not args.skip_upload:
            chunk_mb = max(2, min(int(args.chunk_mb), 20))
            upload_dataset_chunked(
                args.session, os.path.abspath(args.data),
                chunk_bytes=chunk_mb * 1024 * 1024, workers=max(1, min(int(args.upload_workers), 8)),
            )

        env_flags = [
            "--env", "EPOCHS=%d" % args.epochs,
            "--env", "BATCH_SIZE=%d" % args.batch_size,
            "--env", "LR=%s" % args.lr,
            "--env", "TURN_BALANCE=%s" % args.turn_balance,
            "--env", "DATA_PATH=/content/carla_data.h5",
            "--env", "OUT_DIR=/content",
            "--env", "FLIP_AUG=%s" % ("0" if args.no_flip_aug else "1"),
        ]
        if args.steer_correction is not None:
            env_flags += ["--env", "STEER_CORRECTION=%s" % args.steer_correction]

        train_script = os.path.join(HERE, "train_carla_cnn_colab.py")
        run_cmd(
            colab_base() + ["exec", "-s", args.session, "-f", train_script, "--timeout", "3600"] + env_flags,
            timeout=7200, check=True,
        )

        # Download artifacts
        want = ["carla_cnn_steering.onnx", "carla_cnn_steering.h5", "carla_cnn_config.json", "carla_cnn_history.json"]
        downloaded = []
        for fname in want:
            local_dest = os.path.join(args.out_dir, fname)
            rc, out = run_cmd(colab_base() + ["download", "-s", args.session, "content/" + fname, local_dest], timeout=600, check=False)
            if rc != 0:
                # Fallback in case a custom runtime maps Contents root differently
                rc, out = run_cmd(colab_base() + ["download", "-s", args.session, fname, local_dest], timeout=600, check=False)
            if rc == 0 and os.path.exists(local_dest) and os.path.getsize(local_dest) > 0:
                downloaded.append(local_dest)
                print("Downloaded: %s (%.2f MB)" % (local_dest, os.path.getsize(local_dest) / (1024.0 * 1024.0)))
            else:
                print("Note: could not download %s (may not exist)." % fname)

        if not any(p.endswith(".h5") for p in downloaded):
            raise RuntimeError("Training finished but no model (.h5) was downloaded! Check output above.")

        # Verify locally on THIS PC's Python 3.7 (real onnxruntime 1.14.1 + h5py + numpy)
        runner = os.path.join(HERE, "run_model_carla_generic.py")
        cfg_local = os.path.join(args.out_dir, "carla_cnn_config.json")
        for p in downloaded:
            if p.endswith(".onnx"):
                run_cmd([PY37, "-B", runner, "--model", p, "--backend", "onnx", "--config", cfg_local, "--dry-run"], timeout=120, check=True)
            elif p.endswith(".h5"):
                run_cmd([PY37, "-B", runner, "--model", p, "--backend", "numpy-h5-sequential", "--config", cfg_local, "--dry-run"], timeout=120, check=True)

        # Save local run helper command to text file with full PowerShell one-liners
        help_txt = os.path.join(args.out_dir, "HOW_TO_RUN_TRAINED_MODEL.txt")
        onnx_local = os.path.join(args.out_dir, "carla_cnn_steering.onnx")
        h5_local = os.path.join(args.out_dir, "carla_cnn_steering.h5")
        lines = [
            "Trained CARLA CNN model downloaded and verified locally!",
            "",
            "Model uses your car's steering directly (NOT autopilot).",
            "carla_cnn_config.json in this folder is auto-detected by run_model_carla_generic.py",
            "for exact RGB / crop / normalization / FOV matching.",
            "",
            "1) Start CARLA: double-click BAT\\1_Start_CARLA.bat",
            "2) Optional NPC traffic: double-click BAT\\2_Spawn_Traffic.bat",
            "",
            "Run model (no NPC script -> default sync mode, omit --no-sync):",
            "",
        ]
        if os.path.exists(onnx_local):
            lines.append('& "$env:LOCALAPPDATA\\Programs\\Python\\Python37\\python.exe" "%s" --model "%s" --backend onnx' % (runner, onnx_local))
            lines.append("")
            lines.append("If 2_Spawn_Traffic.bat is running (add --no-sync):")
            lines.append('& "$env:LOCALAPPDATA\\Programs\\Python\\Python37\\python.exe" "%s" --model "%s" --backend onnx --no-sync' % (runner, onnx_local))
            lines.append("")
            lines.append("Or double-click BAT\\11_Run_Trained_CNN_Model.bat")
        lines.append("")
        lines.append("Using Keras H5 via NumPy backend (no TensorFlow needed):")
        lines.append('& "$env:LOCALAPPDATA\\Programs\\Python\\Python37\\python.exe" "%s" --model "%s" --backend numpy-h5-sequential --no-sync' % (runner, h5_local))
        with open(help_txt, "w", encoding="utf-8") as hf:
            hf.write("\n".join(lines) + "\n")

        print("\n" + "=" * 72)
        print("SUCCESS! Trained model is ready locally in:", args.out_dir)
        print(help_txt + " has copy-paste run commands.")
        print("=" * 72)
        overall_ok = True
        return 0

    finally:
        if vm_created and not args.keep_vm:
            print("\nStopping Colab VM session '%s' to release GPU quota..." % args.session)
            try:
                run_cmd(colab_base() + ["stop", "-s", args.session], timeout=120, check=False)
            except Exception as stop_err:
                print("WARNING: could not stop VM automatically (%s). Run --stop manually!" % stop_err)
            if not overall_ok:
                print("(Attempted VM stop. Fix the issue above and re-run; use --keep-vm next time if you want to keep debugging on the same VM.)")


if __name__ == "__main__":
    _rc = 0
    try:
        _rc = main()
    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C).")
        _rc = 130
    sys.exit(_rc)
