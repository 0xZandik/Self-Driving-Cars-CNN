"""Start CARLA server (if needed), wait until it is ready, then launch traffic and a self-driving demo."""
import os
import socket
import subprocess
import sys
import time

import carla

WN = r"D:\bachelor final year\capstone\CARLA_0.9.8\WindowsNoEditor"
SERVER_EXE = os.path.join(WN, "CarlaUE4.exe")
PY = sys.executable
SPAWN_NPC = os.path.join(WN, "PythonAPI", "examples", "spawn_npc.py")
AUTO_CONTROL = os.path.join(WN, "PythonAPI", "code", "automatic_control.py")


def port_open():
    try:
        s = socket.create_connection(("127.0.0.1", 2000), timeout=1.0)
        s.close()
        return True
    except OSError:
        return False


def server_process_running():
    out = subprocess.check_output(["tasklist", "/FI", "IMAGENAME eq CarlaUE4.exe"], stderr=subprocess.DEVNULL)
    return b"CarlaUE4.exe" in out


def main():
    if not port_open() and not server_process_running():
        print("Starting CARLA 0.9.8 server window...")
        subprocess.Popen(
            [SERVER_EXE, "-windowed", "-ResX=1280", "-ResY=720"],
            cwd=WN,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS,
        )
    else:
        print("CARLA server process is already starting or running...")

    deadline = time.time() + 300
    world = None
    while time.time() < deadline:
        if port_open():
            try:
                client = carla.Client("127.0.0.1", 2000)
                client.set_timeout(10.0)
                world = client.get_world()
                break
            except RuntimeError:
                pass
        print("Waiting for CARLA map to load (first load can take ~1-2 min)...", flush=True)
        time.sleep(3.0)

    if world is None:
        print("ERROR: CARLA server did not become ready within 300s.")
        sys.stdout.flush()
        sys.exit(1)

    print("CARLA is ready! Map:", world.get_map().name, flush=True)

    print("Launching NPC traffic (25 vehicles, 40 walkers)...", flush=True)
    subprocess.Popen(
        [PY, SPAWN_NPC, "-n", "25", "-w", "40"],
        cwd=os.path.dirname(SPAWN_NPC),
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )

    time.sleep(8)

    print("Launching Autonomous Drive (BasicAgent HUD)...", flush=True)
    subprocess.Popen(
        [PY, AUTO_CONTROL, "--res", "1280x720"],
        cwd=os.path.dirname(AUTO_CONTROL),
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )

    print("All demos launched! You can close this supervisor window.", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
