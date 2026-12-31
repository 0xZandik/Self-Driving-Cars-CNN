"""Run an unmodified official CARLA Python script without editing it.

Handles two CARLA 0.9.8 Windows quirks:
1. 'localhost' resolves to IPv6 ::1 first (~2.0s delay), tripping scripts with a
   hardcoded 2.0s timeout. Rewrites carla.Client('localhost', ...) to 127.0.0.1.
2. Interpreter shutdown can print 'PyEval_SaveThread: NULL tstate' AFTER cleanup.
   Uses os._exit() after scripts finish so clean runs report exit code 0.

Works both from CARLA's PythonAPI folder and from Desktop\\CARLA 0.9.8.

Usage:
  python run_official_demo.py tutorial.py
  python run_official_demo.py synchronous_mode.py
  python run_official_demo.py manual_control.py --res 800x600
  python run_official_demo.py test_connection.py
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY_API = r"D:\bachelor final year\capstone\CARLA_0.9.8\WindowsNoEditor\PythonAPI"
EXAMPLES = os.path.join(PY_API, "examples")
CARLA_AGENTS_PARENT = os.path.join(PY_API, "carla")
for p in (HERE, EXAMPLES, CARLA_AGENTS_PARENT):
    if p not in sys.path:
        sys.path.insert(0, p)


def resolve_script(name):
    name_norm = name.replace("/", os.sep).replace("\\", os.sep)
    bare = os.path.basename(name_norm)
    candidates = [
        name_norm,
        os.path.join(HERE, name_norm),
        os.path.join(HERE, bare),
        os.path.join(os.getcwd(), name_norm),
        os.path.join(PY_API, name_norm),
        os.path.join(EXAMPLES, name_norm),
        os.path.join(EXAMPLES, bare),
        os.path.join(PY_API, "util", name_norm),
        os.path.join(PY_API, "util", bare),
        os.path.join(PY_API, "code", name_norm),
        os.path.join(PY_API, "code", bare),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    raise IOError("Could not find demo script: %s" % name)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.stdout.flush()
        os._exit(1)

    script_path = resolve_script(sys.argv[1])
    extra_args = sys.argv[2:]
    if "--host" not in extra_args and os.path.basename(script_path) in (
        "manual_control.py", "dynamic_weather.py", "spawn_npc.py",
        "automatic_control.py", "client_bounding_boxes.py",
    ):
        extra_args = ["--host", "127.0.0.1"] + extra_args

    script_dir = os.path.dirname(script_path)
    os.chdir(script_dir)
    os.makedirs(os.path.join(script_dir, "_out"), exist_ok=True)

    sys.argv = [script_path] + extra_args

    import carla
    real_client = carla.Client

    def client_factory(*args, **kwargs):
        args = list(args)
        if args and args[0] == "localhost":
            args[0] = "127.0.0.1"
        if kwargs.get("host") == "localhost":
            kwargs["host"] = "127.0.0.1"
        return real_client(*args, **kwargs)

    carla.Client = client_factory

    rc = 0
    try:
        runpy.run_path(script_path, run_name="__main__")
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except KeyboardInterrupt:
        print("\nCancelled by user (Ctrl+C).")
        rc = 0
    finally:
        # Safety net: if a demo crashed or was force-closed while in synchronous
        # mode, never leave the shared simulator stuck in synchronous mode.
        try:
            cli = real_client("127.0.0.1", 2000)
            cli.set_timeout(3.0)
            world = cli.get_world()
            st = world.get_settings()
            if st.synchronous_mode:
                st.synchronous_mode = False
                st.fixed_delta_seconds = None
                world.apply_settings(st)
                print("[run_official_demo] Restored simulator to asynchronous mode.")
        except Exception:
            pass

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)


if __name__ == "__main__":
    main()
