"""One-click starter for CARLA 0.9.8 (run directly with Python 3.7 - no .bat needed).

Does all of this in order:
  1. Starts CARLA server (Town03) if it is not already running (never opens a duplicate).
  2. Waits until Town03 is fully loaded and ticking (default timeout 300s).
  3. If a previous crashed script left CARLA in synchronous mode, resets it to normal mode.
  4. Launches NPC traffic (spawn_npc.py) in its own console window.
  5. Launches autonomous driving (automatic_control.py -a Roaming) in its own window.

Usage (PowerShell):
  & "$env:LOCALAPPDATA\\Programs\\Python\\Python37\\python.exe" "C:\\Users\\YourUserName\\Desktop\\CARLA 0.9.8\\PY\\start_everything_one_click.py"

Optional flags:
  --vehicles 30 --walkers 40     Traffic amounts (default: 25 cars, 40 walkers)
  --agent Roaming|Basic          Self-driving agent (default: Roaming = drives forever)
  --res 1280x720                 Self-driving window resolution (default: 1280x720)
  --no-traffic                   Skip NPC traffic
  --no-auto                      Skip the autonomous car (just CARLA + traffic)
"""
import argparse
import os
import socket
import subprocess
import sys
import time

import carla

HERE = os.path.dirname(os.path.abspath(__file__))
WN = r"D:\bachelor final year\capstone\CARLA_0.9.8\WindowsNoEditor"
SERVER_EXE = os.path.join(WN, "CarlaUE4.exe")
SPAWN_NPC = os.path.join(HERE, "spawn_npc.py")
AUTO_CONTROL = os.path.join(HERE, "automatic_control.py")
PY = sys.executable
HOST = "127.0.0.1"
PORT = 2000


def log(msg):
    print(msg, flush=True)


def port_open():
    try:
        s = socket.create_connection((HOST, PORT), timeout=1.0)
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


def ensure_server_running(res):
    if server_process_running() or port_open():
        log("[1/4] CARLA server is already running/starting - reusing it (no duplicate opened).")
        return

    log("[1/4] Starting CARLA server (Town03, windowed %s)... first load takes ~1-2 min." % res)
    subprocess.Popen(
        [SERVER_EXE, "-windowed", "-ResX=1280", "-ResY=720"],
        cwd=WN,
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS,
    )


def wait_for_world(timeout_s=300.0):
    log("[2/4] Waiting for CARLA map to finish loading and become ready...")
    deadline = time.time() + timeout_s
    last_msg = 0.0

    while time.time() < deadline:
        # CARLA 0.9.8 quirk: if get_world() times out once on a carla.Client object,
        # that client NEVER recovers and every later call on it times out too.
        # Always use a FRESH carla.Client per retry attempt.
        client = carla.Client(HOST, PORT)
        client.set_timeout(8.0)
        try:
            world = client.get_world()
            settings = world.get_settings()
            if settings.synchronous_mode:
                log("      Found leftover synchronous mode - resetting to normal (async) mode...")
                settings.synchronous_mode = False
                settings.fixed_delta_seconds = None
                world.apply_settings(settings)
            # Confirm the simulator clock is actually advancing
            world.wait_for_tick(10.0)
            map_name = world.get_map().name
            try:
                srv_ver = client.get_server_version()
            except Exception:
                srv_ver = "unknown"
            log("      CARLA is ready! Map: %s (server %s)" % (map_name, srv_ver))
            return client, world
        except Exception as exc:
            now = time.time()
            if now - last_msg >= 8.0:
                log("      Still loading... (%s)" % str(exc).split("\n")[0][:90])
                last_msg = now
            time.sleep(3.0)

    log("ERROR: CARLA server did not become ready within %d seconds." % int(timeout_s))
    log("Check that the CARLA window opened and is not showing an error dialog.")
    sys.stdout.flush()
    os._exit(1)


def launch_in_new_console(label, script_path, args):
    log("      Launching %s -> %s %s" % (label, os.path.basename(script_path), " ".join(args)))
    return subprocess.Popen(
        [PY, "-u", script_path] + list(args),
        cwd=os.path.dirname(script_path),
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )


def main():
    parser = argparse.ArgumentParser(description="One-click CARLA starter (server + NPC traffic + self-driving)")
    parser.add_argument("--vehicles", type=int, default=25, help="Number of NPC vehicles (default: 25)")
    parser.add_argument("--walkers", type=int, default=40, help="Number of walkers (default: 40)")
    parser.add_argument("--agent", choices=["Roaming", "Basic"], default="Roaming",
                        help="Autonomous agent type (default: Roaming = keeps driving around town)")
    parser.add_argument("--res", default="1280x720", help="Autonomous car window resolution (default: 1280x720)")
    parser.add_argument("--no-traffic", action="store_true", help="Do not spawn NPC traffic")
    parser.add_argument("--no-auto", action="store_true", help="Do not launch autonomous driving car")
    parser.add_argument("--startup-timeout", type=float, default=300.0, help="Max seconds to wait for map load")
    args = parser.parse_args()

    t0 = time.time()
    try:
        ensure_server_running(args.res)
        client, world = wait_for_world(args.startup_timeout)

        if not args.no_traffic:
            log("[3/4] Starting NPC traffic (%d vehicles, %d walkers)..." % (args.vehicles, args.walkers))
            launch_in_new_console(
                "NPC Traffic",
                SPAWN_NPC,
                ["-n", str(args.vehicles), "-w", str(args.walkers)],
            )
            log("      Giving traffic 8 seconds to spawn before starting self-driving...")
            time.sleep(8.0)
        else:
            log("[3/4] Skipping NPC traffic (--no-traffic).")

        if not args.no_auto:
            log("[4/4] Starting autonomous driving (agent=%s, res=%s)..." % (args.agent, args.res))
            launch_in_new_console(
                "Autonomous Drive",
                AUTO_CONTROL,
                ["-a", args.agent, "--res", args.res],
            )
        else:
            log("[4/4] Skipping autonomous driving (--no-auto).")

        elapsed = time.time() - t0
        log("")
        log("======================================================================")
        log("Everything is launched! (Took %.0f seconds.)" % elapsed)
        log("- CARLA simulator window : Town03 running (fly spectator with mouse/WASD).")
        if not args.no_traffic:
            log("- NPC Traffic console    : press Ctrl+C in THAT console to stop/remove NPCs.")
        if not args.no_auto:
            log("- Autonomous Drive window: press ESC inside that window to quit the car.")
        log("You can close this launcher window now; the demos keep running.")
        log("======================================================================")
    except KeyboardInterrupt:
        log("\nLauncher cancelled by user (Ctrl+C). CARLA server was left running.")

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
