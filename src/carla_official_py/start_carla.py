"""Start ONLY the CARLA 0.9.8 server (Python version of 1_Start_CARLA.bat - no .bat needed).

Does just this:
  1. Starts CarlaUE4.exe if it is not already running (never opens a duplicate server).
  2. Waits until the map is fully loaded and ticking, then exits cleanly so you know
     it is safe to run manual_control.py, camera_pygame.py, etc. right away.
  3. Does NOT spawn NPC traffic and does NOT spawn a self-driving car.

Usage (PowerShell):
  & "$env:LOCALAPPDATA\\Programs\\Python\\Python37\\python.exe" "C:\\Users\\YourUserName\\Desktop\\CARLA 0.9.8\\PY\\start_carla.py"

Optional flags:
  --no-wait            Launch CARLA and exit immediately (like the old .bat file)
  --map Town05         Load a specific town after the server is up (Town01-Town05 installed)
  --res 960x540        Server window resolution (default: 1280x720)
  --quality Low        Server graphics quality: Low or Epic (default: server default)
  --port 2002          RPC port (default: 2000; keep 2000 for scripts that hardcode it)
  --startup-timeout N  Max seconds to wait for CARLA to become ready (default: 300)
"""
import argparse
import os
import re
import socket
import subprocess
import sys
import time

import carla

WN = r"D:\bachelor final year\capstone\CARLA_0.9.8\WindowsNoEditor"
SERVER_EXE = os.path.join(WN, "CarlaUE4.exe")
HOST = "127.0.0.1"


def log(msg):
    print(msg, flush=True)


def parse_res(text):
    m = re.match(r"^(\d+)x(\d+)$", text.strip().lower())
    if not m:
        raise argparse.ArgumentTypeError("Resolution must look like 1280x720 (got %r)" % text)
    w, h = int(m.group(1)), int(m.group(2))
    if w < 320 or h < 200:
        raise argparse.ArgumentTypeError("Resolution too small: %r" % text)
    return "%dx%d" % (w, h)


def port_open(host, port):
    try:
        s = socket.create_connection((host, port), timeout=1.0)
        s.close()
        return True
    except OSError:
        return False


def server_process_running():
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq CarlaUE4.exe"],
            stderr=subprocess.DEVNULL,
        )
        return b"CarlaUE4.exe" in out
    except Exception:
        return False


def ensure_server_running(res, port, quality):
    """Start CarlaUE4.exe only if no server process exists yet. Returns True if we started it."""
    if port_open(HOST, port) or server_process_running():
        log("CARLA server is already running (or still starting) - reusing it, no duplicate window.")
        return False

    if not os.path.isfile(SERVER_EXE):
        log("ERROR: Could not find CARLA executable at:\n  %s" % SERVER_EXE)
        sys.stdout.flush()
        sys.exit(1)

    cmd = [SERVER_EXE, "-windowed", "-ResX=%s" % res.split("x")[0], "-ResY=%s" % res.split("x")[1]]
    if port != 2000:
        cmd.append("-carla-port=%d" % port)
    if quality:
        cmd.append("-quality-level=%s" % quality)

    log("Starting CARLA 0.9.8 server...")
    log("  Command: %s" % " ".join('"%s"' % c if " " in c else c for c in cmd))
    subprocess.Popen(
        cmd,
        cwd=WN,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS,
    )
    return True


def get_ready_world(host, port, timeout_s, label="Waiting for CARLA map to load"):
    """Wait until world is loaded and ticking. Returns (client, world) or exits with code 1.

    Uses a FRESH carla.Client on every attempt because in CARLA 0.9.8 a client whose
    get_world() timed out once stays permanently broken and times out forever after.
    """
    log("%s (timeout %ds)..." % (label, int(timeout_s)))
    deadline = time.time() + timeout_s
    last_msg = 0.0

    while time.time() < deadline:
        client = carla.Client(host, port)
        client.set_timeout(8.0)
        try:
            world = client.get_world()
            world.wait_for_tick(10.0)  # make sure the simulator clock is advancing
            return client, world
        except Exception as exc:
            now = time.time()
            if now - last_msg >= 8.0:
                log("  Still loading... (%s)" % str(exc).split("\n")[0][:90])
                last_msg = now
            time.sleep(3.0)

    log("ERROR: CARLA server did not become ready within %d seconds." % int(timeout_s))
    log("Check the CarlaUE4 window for an error dialog. If it crashed, close it and run this script again.")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)


def switch_map_if_needed(world, map_name, host, port, timeout_s):
    current = world.get_map().name
    if current.lower() == map_name.lower() or current.lower().endswith("/" + map_name.lower()):
        log("Already on map '%s' - no map switch needed." % current)
        return world

    log("Switching map '%s' -> '%s' (takes ~15-60s)..." % (current, map_name))
    # Fresh client with a generous timeout just for the blocking load_world RPC
    load_client = carla.Client(host, port)
    load_client.set_timeout(max(180.0, timeout_s))
    try:
        load_client.load_world(map_name)
    except Exception as exc:
        log("ERROR: Failed to load map %r: %s" % (map_name, str(exc).split("\n")[0]))
        log("Tip: run config.py --list to see exact map names installed on this PC.")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)

    # Confirm new map is actually ticking (fresh client, fresh timeout budget)
    _, world = get_ready_world(host, port, timeout_s, label="Waiting for new map '%s' to finish loading" % map_name)
    return world


def main():
    parser = argparse.ArgumentParser(description="Start CARLA 0.9.8 server only (no traffic, no self-driving)")
    parser.add_argument("--no-wait", action="store_true",
                        help="Launch CARLA and exit immediately without waiting for the map to finish loading")
    parser.add_argument("--map", default=None,
                        help="Town/map name to load once ready, e.g. Town01, Town02, Town03, Town04, Town05 (default: Town03)")
    parser.add_argument("--res", default="1280x720", type=parse_res,
                        help="Server window resolution WIDTHxHEIGHT (default: 1280x720)")
    parser.add_argument("--quality", choices=["Low", "Epic"], default=None,
                        help="Graphics quality preset for the server window (default: server setting)")
    parser.add_argument("--port", type=int, default=2000,
                        help="CARLA RPC port (default: 2000). Scripts using default settings expect 2000.")
    parser.add_argument("--startup-timeout", type=float, default=300.0,
                        help="Max seconds to wait for CARLA to become ready (default: 300)")
    args = parser.parse_args()

    t0 = time.time()
    try:
        started_by_us = ensure_server_running(args.res, args.port, args.quality)
    except KeyboardInterrupt:
        log("\nCancelled.")
        sys.stdout.flush()
        os._exit(1)

    if args.no_wait:
        if started_by_us:
            log("CARLA window launched! It needs ~15-60s to load the map before scripts can connect.")
        log("Exiting now because of --no-wait. CARLA keeps running in its own window.")
        log("Tip: omit --no-wait next time to have this script wait until CARLA is actually ready.")
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    try:
        client, world = get_ready_world(HOST, args.port, args.startup_timeout)
        if args.map:
            world = switch_map_if_needed(world, args.map, HOST, args.port, args.startup_timeout)

        settings = world.get_settings()
        map_name = world.get_map().name
        try:
            ver = client.get_server_version()
        except Exception:
            ver = "0.9.8"

        elapsed = time.time() - t0
        log("")
        log("==============================================================")
        log("CARLA server is READY! (%.1f seconds)" % elapsed)
        log("  Map            : %s" % map_name)
        log("  Address        : %s:%d" % (HOST, args.port))
        log("  CARLA version  : %s" % ver)
        log("  Synchronous    : %s" % settings.synchronous_mode)
        log("You can now run manual_control.py, camera_pygame.py,")
        log("automatic_control.py, tutorial.py, etc.")
        log("This script is done - CARLA keeps running in its own window.")
        log("To stop CARLA: close the CarlaUE4 window.")
        log("==============================================================")
    except KeyboardInterrupt:
        log("\nStopped waiting by user (Ctrl+C). CARLA server was left running.")

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
