r"""run_my_model.py - Watch YOUR trained CNN model drive live in CARLA 0.9.8.

Runs models/carla_cnn_steering.onnx (or .h5) with steering predicted ONLY by the model
(autopilot OFF). Uses carla_cnn_config.json next to the model automatically so the
camera FOV, resolution, crop, RGB color and normalization match training.

What you see on screen:
  1. CARLA server window: spectator camera automatically follows your car from behind.
  2. This viewer window ("CARLA - run_my_model.py"):
     - Main view: third-person chase camera.
     - Top-right inset: the exact front-camera image fed to your CNN.
     - HUD: speed, steer / throttle / brake, steer_scale, distance, lane offset,
       collisions, and why/when an automatic reset happens.

Default settings are tuned from local Town03 benchmarks for the mini_carla model:
  --steer-scale 3.0 (raw model outputs are very gentle; 3.0 turns corners much better)
  --spawn-index 12  (spawn 50 drives into a wall quickly)

Keys (click the "CARLA - run_my_model.py" window first):
  ESC          Quit and clean up car + cameras
  R            Teleport car to the next spawn point now
  SPACE        Toggle auto-reset after crash / off-road / stuck
  + / -        Increase / decrease steer_scale by 0.25 (or Up/Down arrows)
  Left / Right Change target speed by +-3 km/h

Usage (PowerShell) - start CARLA first (1_Start_CARLA.bat or start_carla.py):
  & "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" -B "C:\CARLA_Root\PY_MY_MODEL\run_my_model.py"
"""
import argparse
import ctypes
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WN = r"D:\bachelor final year\capstone\CARLA_0.9.8\WindowsNoEditor"
CARLA_EGG = os.path.join(WN, "PythonAPI", "carla", "dist", "carla-0.9.8-py3.7-win-amd64.egg")
AGENTS_PATH = os.path.join(WN, "PythonAPI", "carla")
for _p in (CARLA_EGG, AGENTS_PATH, HERE):
    if _p not in sys.path:
        sys.path.append(_p)

import numpy as np
import pygame
import carla

from run_model_carla_generic import load_any_model, preprocess_frame

# Spawn points that performed best for this model in our Town03 tests (followed by others).
GOOD_SPAWNS = [12, 75, 110, 30, 220, 145, 185, 95, 40, 260]


def wrap180(deg):
    return (deg + 180.0) % 360.0 - 180.0


def build_preprocess_args(model_path, args):
    """Mirror run_model_carla_generic.py config resolution so preprocessing is identical."""
    ns = argparse.Namespace(
        steer_scale=1.0, output_index=0, output_tanh_clip=False,
        source_width=320, source_height=160, crop="60:25",
        input_width=200, input_height=66, input_channels=3,
        color="yuv", normalize="udacity", layout="nhwc",
        model_camera_width=None, model_camera_height=None, fov=100.0,
    )
    cfg_path = args.config
    if cfg_path is None:
        mdir = os.path.dirname(model_path)
        for cand in (
            os.path.join(mdir, "carla_cnn_config.json"),
            os.path.join(mdir, os.path.splitext(os.path.basename(model_path))[0] + "_config.json"),
        ):
            if os.path.exists(cand):
                cfg_path = cand
                break
    cfg = {}
    if cfg_path and os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        print("Loaded config JSON:", cfg_path, flush=True)
    flag_map = {
        "steer_scale": ("--steer-scale", 1.0),
        "output_index": ("--output-index", 0),
        "source_width": ("--source-width", 320),
        "source_height": ("--source-height", 160),
        "crop": ("--crop", "60:25"),
        "color": ("--color", "yuv"),
        "normalize": ("--normalize", "udacity"),
        "layout": ("--layout", "nhwc"),
        "model_camera_width": ("--model-camera-width", None),
        "model_camera_height": ("--model-camera-height", None),
        "fov": ("--fov", 100.0),
    }
    for attr, (flag, fallback) in flag_map.items():
        cli_val = getattr(args, attr, None)
        if cli_val is not None:
            setattr(ns, attr, cli_val)
        elif flag not in sys.argv and attr in cfg:
            setattr(ns, attr, cfg[attr])
        else:
            setattr(ns, attr, fallback)
    if ns.model_camera_width is None:
        ns.model_camera_width = ns.source_width
    if ns.model_camera_height is None:
        ns.model_camera_height = ns.source_height
    return ns, cfg


def lane_offset(carla_map, loc):
    try:
        wp = carla_map.get_waypoint(loc, project_to_road=True)
        if wp is None:
            return None, False
        yaw = math.radians(wp.transform.rotation.yaw)
        rx, ry = -math.sin(yaw), math.cos(yaw)
        lat = (loc.x - wp.transform.location.x) * rx + (loc.y - wp.transform.location.y) * ry
        is_off = (abs(lat) > 2.75) or ("Driving" not in str(wp.lane_type))
        return float(lat), bool(is_off)
    except Exception:
        return None, False


class CarRig(object):
    """Owns one ego vehicle and its attached sensors; cleans them up deterministically."""

    def __init__(self, world, bp_lib, pp_args, args):
        self.world = world
        self.bp_lib = bp_lib
        self.pp_args = pp_args
        self.args = args
        self.vehicle = None
        self.sensors = []
        self.latest_model = {"rgb": None}
        self.latest_view = {"rgb": None}
        self.collisions = []
        self.lane_invasions = 0

    def spawn(self, spawn_tf, spawn_index):
        self.destroy()
        self.collisions = []
        self.lane_invasions = 0
        self.latest_model = {"rgb": None}
        self.latest_view = {"rgb": None}

        vbp = self.bp_lib.filter("vehicle.tesla.model3")[0]
        vbp.set_attribute("role_name", "hero")
        veh = self.world.try_spawn_actor(vbp, spawn_tf)
        if veh is None:
            raise RuntimeError("Could not spawn vehicle at spawn index %d (occupied?)" % spawn_index)
        self.vehicle = veh
        veh.set_autopilot(False)

        cbp = self.bp_lib.find("sensor.camera.rgb")
        cbp.set_attribute("image_size_x", str(int(self.pp_args.model_camera_width)))
        cbp.set_attribute("image_size_y", str(int(self.pp_args.model_camera_height)))
        cbp.set_attribute("fov", str(float(self.pp_args.fov)))
        ctf = carla.Transform(
            carla.Location(x=self.args.cam_x, y=self.args.cam_y, z=self.args.cam_z),
            carla.Rotation(pitch=self.args.cam_pitch),
        )
        m_cam = self.world.spawn_actor(cbp, ctf, attach_to=veh)
        self.sensors.append(m_cam)
        m_cam.listen(lambda im: self.latest_model.__setitem__(
            "rgb",
            np.frombuffer(im.raw_data, dtype=np.uint8).reshape((im.height, im.width, 4))[:, :, :3][:, :, ::-1].copy(),
        ))

        vbp_cam = self.bp_lib.find("sensor.camera.rgb")
        vbp_cam.set_attribute("image_size_x", str(self.args.width))
        vbp_cam.set_attribute("image_size_y", str(self.args.height))
        vbp_cam.set_attribute("fov", "90")
        vtf = carla.Transform(carla.Location(x=-5.5, z=2.8), carla.Rotation(pitch=-15.0))
        v_cam = self.world.spawn_actor(vbp_cam, vtf, attach_to=veh, attachment_type=carla.AttachmentType.SpringArm)
        self.sensors.append(v_cam)
        v_cam.listen(lambda im: self.latest_view.__setitem__(
            "rgb",
            np.frombuffer(im.raw_data, dtype=np.uint8).reshape((im.height, im.width, 4))[:, :, :3][:, :, ::-1].copy(),
        ))

        col_s = self.world.spawn_actor(self.bp_lib.find("sensor.other.collision"), carla.Transform(), attach_to=veh)
        self.sensors.append(col_s)

        def on_col(ev):
            imp = math.sqrt(ev.normal_impulse.x ** 2 + ev.normal_impulse.y ** 2 + ev.normal_impulse.z ** 2)
            other = ev.other_actor.type_id if ev.other_actor is not None else "unknown"
            if len(self.collisions) < 100:
                self.collisions.append({"impulse": float(imp), "other": other})

        col_s.listen(on_col)

        li_s = self.world.spawn_actor(self.bp_lib.find("sensor.other.lane_invasion"), carla.Transform(), attach_to=veh)
        self.sensors.append(li_s)

        def on_li(ev):
            self.lane_invasions += 1

        li_s.listen(on_li)

        # Settle physics briefly while holding brake, then reset cleanly at spawn point.
        veh.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
        for _ in range(5):
            self.world.wait_for_tick(2.0) if not self.args.sync else self.world.tick()
        veh.set_transform(spawn_tf)
        veh.set_velocity(carla.Vector3D())
        veh.set_angular_velocity(carla.Vector3D())
        veh.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
        for _ in range(3):
            self.world.wait_for_tick(2.0) if not self.args.sync else self.world.tick()

    def destroy(self):
        for s in self.sensors:
            try:
                s.stop()
            except Exception:
                pass
        for s in reversed(self.sensors):
            try:
                s.destroy()
            except Exception:
                pass
        self.sensors = []
        if self.vehicle is not None:
            try:
                self.vehicle.destroy()
            except Exception:
                pass
            self.vehicle = None


# Global cleanup hook so closing the console window also removes the car from CARLA.
_ACTIVE_RIG = None
_CLEANED = False


def _cleanup_global():
    global _CLEANED
    if _CLEANED:
        return
    _CLEANED = True
    rig = _ACTIVE_RIG
    if rig is not None:
        try:
            rig.destroy()
        except Exception:
            pass
    world = getattr(_cleanup_global, "world", None)
    if world is not None:
        try:
            if getattr(_cleanup_global, "original_weather", None) is not None:
                world.set_weather(_cleanup_global.original_weather)
        except Exception:
            pass
        if getattr(_cleanup_global, "changed_sync", False):
            try:
                orig = _cleanup_global.original_settings
                s = world.get_settings()
                s.synchronous_mode = False
                s.fixed_delta_seconds = None
                world.apply_settings(s)
                world.apply_settings(orig)
            except Exception:
                pass
        for _ in range(3):
            try:
                if getattr(_cleanup_global, "changed_sync", False):
                    world.tick()
                else:
                    world.wait_for_tick(1.0)
            except Exception:
                break
    try:
        pygame.quit()
    except Exception:
        pass


def _win_console_handler(ctrl_type):
    # CTRL_C_EVENT=0, CTRL_BREAK_EVENT=1, CTRL_CLOSE_EVENT=2
    _cleanup_global()
    sys.stdout.flush()
    sys.stderr.flush()
    ctypes.windll.kernel32.TerminateProcess(ctypes.windll.kernel32.GetCurrentProcess(), 0)
    return True


HANDLER_TYPE = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_ulong)
_console_cb = HANDLER_TYPE(_win_console_handler)


def main():
    global _ACTIVE_RIG
    ap = argparse.ArgumentParser(description="Drive CARLA with your trained CNN model (autopilot OFF)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--model", default=None, help="Default: models/carla_cnn_steering.onnx (or .h5 fallback)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--steer-scale", type=float, default=3.0, help="Steering gain multiplier (default: 3.0)")
    ap.add_argument("--spawn-index", type=int, default=12, help="Starting spawn index (default: 12)")
    ap.add_argument("--target-speed", type=float, default=25.0, help="Target speed in km/h (default: 25)")
    ap.add_argument("--control", choices=["smooth", "bat11"], default="smooth",
                    help="'smooth' = PI speed controller; 'bat11' = exact 11_Run_Trained_CNN_Model.bat controller")
    ap.add_argument("--max-speed", type=float, default=30.0, help="Used by --control bat11")
    ap.add_argument("--min-speed", type=float, default=10.0, help="Used by --control bat11")
    ap.add_argument("--cam-x", type=float, default=None, help="Model camera x (default: config cam_x or 1.6)")
    ap.add_argument("--cam-y", type=float, default=None, help="Model camera y (default: config cam_y or 0.0)")
    ap.add_argument("--cam-z", type=float, default=None, help="Model camera z (default: config cam_z or 1.7)")
    ap.add_argument("--cam-pitch", type=float, default=None, help="Model camera pitch deg (default: config cam_pitch or 0.0)")
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--height", type=int, default=506)
    ap.add_argument("--win-pos", default="995,25", help="Pygame window position X,Y on desktop")
    ap.add_argument("--sync", action="store_true", help="Use synchronous mode fixed_delta=0.05 (default is async)")
    ap.add_argument("--fixed-delta", type=float, default=0.05)
    ap.add_argument("--weather", default="ClearNoon", help="Weather preset (default ClearNoon, matches training)")
    ap.add_argument("--no-auto-reset", action="store_true", help="Do not auto-reset after crashes/off-road")
    ap.add_argument("--no-spectator-follow", action="store_true", help="Do not move the CARLA spectator camera")
    ap.add_argument("--dry-run", action="store_true", help="Load model + run dummy inference only (no CARLA)")

    # Config override passthrough (same flags as run_model_carla_generic.py)
    ap.add_argument("--source-width", type=int, default=None)
    ap.add_argument("--source-height", type=int, default=None)
    ap.add_argument("--model-camera-width", type=int, default=None)
    ap.add_argument("--model-camera-height", type=int, default=None)
    ap.add_argument("--fov", type=float, default=None)
    ap.add_argument("--crop", default=None)
    ap.add_argument("--color", default=None)
    ap.add_argument("--normalize", default=None)
    ap.add_argument("--output-index", type=int, default=None)
    ap.add_argument("--layout", default=None)
    args = ap.parse_args()

    if args.model is None:
        onnx_p = os.path.join(HERE, "models", "carla_cnn_steering.onnx")
        h5_p = os.path.join(HERE, "models", "carla_cnn_steering.h5")
        args.model = onnx_p if os.path.isfile(onnx_p) else h5_p
    model_path = os.path.abspath(args.model)
    if not os.path.isfile(model_path):
        print("ERROR: Model not found:", model_path, flush=True)
        return 2

    pp_args, cfg = build_preprocess_args(model_path, args)
    for _ck, _cd in (("cam_x", 1.6), ("cam_y", 0.0), ("cam_z", 1.7), ("cam_pitch", 0.0)):
        if getattr(args, _ck, None) is None:
            setattr(args, _ck, float(cfg.get(_ck, _cd)))
    model, backend_name, model_input_shape, test_out = load_any_model(model_path, args.backend, layout=pp_args.layout or "nhwc")
    if not model_input_shape:
        model_input_shape = (pp_args.input_height, pp_args.input_width, pp_args.input_channels)
    model_input_shape = tuple(int(x) for x in model_input_shape[:3])

    print("=" * 72, flush=True)
    print("run_my_model.py - driving with YOUR trained CNN (autopilot OFF)", flush=True)
    print("Model      :", model_path, flush=True)
    print("Backend    :", backend_name, "| input shape:", model_input_shape, flush=True)
    print("Preprocess : color=%s norm=%s crop=%s src=%sx%s fov=%s cam=%sx%s" % (
        pp_args.color, pp_args.normalize, pp_args.crop, pp_args.source_width, pp_args.source_height,
        pp_args.fov, pp_args.model_camera_width, pp_args.model_camera_height), flush=True)
    print("steer_scale:", args.steer_scale, "| spawn:", args.spawn_index, "| control:", args.control, flush=True)
    print("cam_pose   : x=%.2f y=%.2f z=%.2f pitch=%.2f" % (args.cam_x, args.cam_y, args.cam_z, args.cam_pitch), flush=True)

    if args.dry_run:
        dummy = np.zeros((int(pp_args.model_camera_height), int(pp_args.model_camera_width), 3), dtype=np.uint8)
        inp = preprocess_frame(dummy, pp_args, model_input_shape)
        pred = model.predict(inp)
        print("Dry-run input:", inp.shape, inp.dtype, "min/max", float(inp.min()), float(inp.max()), flush=True)
        print("Dry-run prediction:", pred, flush=True)
        print("DRY RUN OK", flush=True)
        return 0

    # Position pygame viewer window neatly on the right half of a 1920x1080 screen.
    if args.win_pos:
        os.environ["SDL_VIDEO_WINDOW_POS"] = args.win_pos
    pygame.init()
    pygame.font.init()
    display = pygame.display.set_mode((args.width, args.height), pygame.HWSURFACE | pygame.DOUBLEBUF)
    pygame.display.set_caption("CARLA - run_my_model.py (your CNN driving)")
    font = pygame.font.Font(pygame.font.get_default_font(), 18)
    font_small = pygame.font.Font(pygame.font.get_default_font(), 15)
    font_big = pygame.font.Font(pygame.font.get_default_font(), 30)
    clock = pygame.time.Clock()

    # Connect to CARLA (retry while CARLA finishes loading).
    world = None
    deadline = time.time() + 120.0
    while time.time() < deadline:
        try:
            c = carla.Client(args.host, args.port)
            c.set_timeout(8.0)
            w = c.get_world()
            w.wait_for_tick(10.0)
            world = w
            break
        except Exception as e:
            print("Waiting for CARLA server at %s:%d (%s)..." % (args.host, args.port, str(e).split("\n")[0][:60]), flush=True)
            time.sleep(3.0)
    if world is None:
        raise RuntimeError("Could not connect to CARLA server within 120 seconds.")

    carla_map = world.get_map()
    print("Connected. Map:", carla_map.name, "| weather set to:", args.weather, flush=True)

    original_weather = world.get_weather()
    original_settings = world.get_settings()
    changed_sync = False
    _cleanup_global.world = world
    _cleanup_global.original_weather = original_weather
    _cleanup_global.original_settings = original_settings
    _cleanup_global.changed_sync = False

    try:
        ctypes.windll.kernel32.SetConsoleCtrlHandler(_console_cb, True)
    except Exception:
        pass

    rig = CarRig(world, world.get_blueprint_library(), pp_args, args)
    _ACTIVE_RIG = rig
    spectator = world.get_spectator() if not args.no_spectator_follow else None
    spawns = carla_map.get_spawn_points()
    if not spawns:
        raise RuntimeError("Map has no spawn points.")

    try:
        if args.weather and hasattr(carla.WeatherParameters, args.weather):
            world.set_weather(getattr(carla.WeatherParameters, args.weather))
        if args.sync:
            s = world.get_settings()
            s.synchronous_mode = True
            s.fixed_delta_seconds = float(args.fixed_delta)
            world.apply_settings(s)
            changed_sync = True
            _cleanup_global.changed_sync = True

        # Spawn rotation starts with user-requested index, then our tested good spawns.
        spawn_order = [args.spawn_index] + [s for s in GOOD_SPAWNS if s != args.spawn_index]
        spawn_pos = 0
        auto_reset = not args.no_auto_reset
        steer_scale = float(args.steer_scale)
        target_speed = float(args.target_speed)
        total_resets = 0

        spec_yaw = None

        def set_spectator_behind(veh, snap_yaw=False):
            nonlocal spec_yaw
            if spectator is None or veh is None:
                return
            tf = veh.get_transform()
            vyaw = tf.rotation.yaw
            if spec_yaw is None or snap_yaw:
                spec_yaw = vyaw
            else:
                spec_yaw = wrap180(spec_yaw + 0.20 * wrap180(vyaw - spec_yaw))
            rad = math.radians(spec_yaw)
            fx, fy = math.cos(rad), math.sin(rad)
            loc = carla.Location(
                x=tf.location.x - 8.5 * fx,
                y=tf.location.y - 8.5 * fy,
                z=tf.location.z + 3.4,
            )
            spectator.set_transform(carla.Transform(loc, carla.Rotation(pitch=-17.0, yaw=spec_yaw, roll=0.0)))

        def spawn_episode(sp_idx):
            nonlocal spec_yaw
            sp_idx = int(sp_idx) % len(spawns)
            spec_yaw = None
            rig.spawn(spawns[sp_idx], sp_idx)
            set_spectator_behind(rig.vehicle, snap_yaw=True)
            return sp_idx

        cur_spawn_idx = spawn_order[0] % len(spawns)
        cur_spawn_idx = spawn_episode(cur_spawn_idx)
        ep_sim_t0 = float(world.get_snapshot().timestamp.elapsed_seconds)
        prev_loc = rig.vehicle.get_location()
        dist_m = 0.0
        steer_smoothed = 0.0
        speed_limit = float(args.max_speed)
        offroad_sim = 0.0
        slow_sim = 0.0
        pending_reset = None       # (reason, reset_at_wall_time)
        last_banner = ""
        banner_until = 0.0
        total_frames = 0
        run_wall0 = time.time()

        def request_reset(reason):
            nonlocal total_resets, pending_reset
            total_resets += 1
            print("[episode end] spawn=%d reason=%s dist=%.1fm col=%d li=%d" % (
                cur_spawn_idx, reason, dist_m, len([c for c in rig.collisions if c["impulse"] >= 150.0]), rig.lane_invasions), flush=True)
            pending_reset = (reason, time.time() + 1.3)
            # Hold car still while showing the crash banner so user can see what happened.
            try:
                rig.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
            except Exception:
                pass

        print("Running! ESC quits, R = next spawn, SPACE = toggle auto-reset, +/- = steer scale.", flush=True)

        running = True
        while running:
            if args.sync:
                world.tick()
            else:
                try:
                    world.wait_for_tick(1.0)
                except Exception:
                    pass

            now_wall = time.time()
            snap = world.get_snapshot()
            sim_now = float(snap.timestamp.elapsed_seconds)
            sim_elapsed = sim_now - ep_sim_t0

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r and pending_reset is None:
                        request_reset("manual R")
                    elif event.key == pygame.K_SPACE:
                        auto_reset = not auto_reset
                        last_banner = "Auto-reset: %s" % ("ON" if auto_reset else "OFF")
                        banner_until = now_wall + 1.5
                    elif event.key in (pygame.K_EQUALS, pygame.K_KP_PLUS):
                        steer_scale = round(steer_scale + 0.25, 2)
                    elif event.key == pygame.K_MINUS or event.key == pygame.K_KP_MINUS:
                        steer_scale = max(0.0, round(steer_scale - 0.25, 2))
                    elif event.key == pygame.K_UP:
                        target_speed = min(60.0, target_speed + 3.0)
                    elif event.key == pygame.K_DOWN:
                        target_speed = max(5.0, target_speed - 3.0)

            if not running:
                break

            if pending_reset is not None and now_wall >= pending_reset[1]:
                spawn_order_idx = 0
                if cur_spawn_idx in spawn_order:
                    spawn_order_idx = (spawn_order.index(cur_spawn_idx) + 1) % len(spawn_order)
                elif len(spawn_order) > 1:
                    spawn_order_idx = 1
                next_sp = spawn_order[spawn_order_idx]
                cur_spawn_idx = spawn_episode(next_sp)
                ep_sim_t0 = float(world.get_snapshot().timestamp.elapsed_seconds)
                prev_loc = rig.vehicle.get_location()
                dist_m = 0.0
                steer_smoothed = 0.0
                speed_limit = float(args.max_speed)
                offroad_sim = 0.0
                slow_sim = 0.0
                pending_reset = None
                last_banner = "New spawn #%d" % cur_spawn_idx
                banner_until = time.time() + 1.5
                continue

            # If pending reset, just hold brake and redraw so user sees the crash state.
            if pending_reset is None:
                v = rig.vehicle.get_velocity()
                speed_kmh = 3.6 * math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
                loc = rig.vehicle.get_location()
                dist_m += float(prev_loc.distance(loc))
                prev_loc = loc

                lat, is_off = lane_offset(carla_map, loc)
                dt_sim = max(0.001, min(0.5, float(snap.timestamp.delta_seconds)))

                rgb = rig.latest_model["rgb"]
                view_rgb = rig.latest_view["rgb"]
                raw_steer = 0.0
                if rgb is not None:
                    inp = preprocess_frame(rgb, pp_args, model_input_shape)
                    pred = model.predict(inp)
                    arr = np.asarray(pred).reshape(-1)
                    idx = int(pp_args.output_index or 0)
                    if idx < 0 or idx >= len(arr):
                        idx = 0
                    raw_steer = float(np.clip(arr[idx] * steer_scale, -1.0, 1.0))

                if args.control == "bat11":
                    raw_steer_now = raw_steer
                    steer_smoothed = 0.7 * steer_smoothed + 0.3 * raw_steer_now
                    if speed_kmh > speed_limit:
                        speed_limit = float(args.min_speed)
                    else:
                        speed_limit = float(args.max_speed)
                    throttle = 1.0 - (steer_smoothed ** 2) - (speed_kmh / max(speed_limit, 1.0)) ** 2
                    throttle = float(np.clip(throttle, 0.0, 1.0))
                    brake = 0.0
                    if throttle < 0.05 and speed_kmh > speed_limit:
                        brake = float(np.clip((speed_kmh - speed_limit) / max(speed_limit, 1.0), 0.0, 0.5))
                        throttle = 0.0
                else:
                    # Smooth PI-like controller used in the best benchmark runs
                    steer_smoothed = 0.5 * steer_smoothed + 0.5 * raw_steer
                    err = target_speed - speed_kmh
                    speed_limit = target_speed
                    if err >= 0.0:
                        throttle = float(np.clip(0.15 + 0.05 * err, 0.0, 0.7))
                        brake = 0.0
                    else:
                        throttle = 0.0
                        brake = float(np.clip(0.06 * (-err), 0.0, 0.4))

                rig.vehicle.apply_control(carla.VehicleControl(
                    throttle=throttle, steer=float(np.clip(steer_smoothed, -1.0, 1.0)), brake=brake))

                # Track real distance cleanly (avoid float jitter)
                # (prev_loc already updated above, so accumulate separately)
                if is_off:
                    offroad_sim += dt_sim
                else:
                    offroad_sim = 0.0
                if sim_elapsed > 6.0 and speed_kmh < 2.0:
                    slow_sim += dt_sim
                else:
                    slow_sim = 0.0

                if auto_reset:
                    big_hits = [c for c in rig.collisions if c["impulse"] >= 150.0]
                    if sim_elapsed > 1.5 and big_hits:
                        request_reset("crash: %s" % big_hits[-1]["other"])
                    elif sim_elapsed > 2.0 and offroad_sim >= 2.5:
                        request_reset("off road")
                    elif slow_sim >= 6.0:
                        request_reset("stuck")
            else:
                throttle = brake = 0.0
                steer_smoothed = rig.vehicle.get_control().steer if rig.vehicle is not None else 0.0
                rgb = rig.latest_model["rgb"]
                view_rgb = rig.latest_view["rgb"]
                v = rig.vehicle.get_velocity() if rig.vehicle is not None else None
                speed_kmh = 3.6 * math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z) if v is not None else 0.0
                lat = None

            if rig.vehicle is not None and spectator is not None and pending_reset is None:
                set_spectator_behind(rig.vehicle, snap_yaw=False)

            # ---------------- Render window ----------------
            if view_rgb is not None:
                surf = pygame.surfarray.make_surface(view_rgb.swapaxes(0, 1))
                display.blit(surf, (0, 0))
            else:
                display.fill((25, 25, 30))

            # Picture-in-picture of exact CNN camera image (top-right)
            if rgb is not None:
                m_surf = pygame.surfarray.make_surface(rgb.swapaxes(0, 1))
                pw, ph = 270, int(270 * rgb.shape[0] / float(rgb.shape[1]))
                m_surf = pygame.transform.scale(m_surf, (pw, ph))
                mx, my = args.width - pw - 12, 12
                pygame.draw.rect(display, (20, 20, 20), (mx - 3, my - 3, pw + 6, ph + 26))
                display.blit(m_surf, (mx, my + 22))
                lbl = font_small.render("CNN input camera %dx%d FOV %g" % (rgb.shape[1], rgb.shape[0], pp_args.fov), True, (255, 230, 80))
                display.blit(lbl, (mx + 2, my + 2))

            def draw_line(text, y, color=(255, 255, 255), small=False):
                f = font_small if small else font
                s = f.render(text, True, color, (0, 0, 0))
                display.blit(s, (10, y))

            col_cnt = len([c for c in rig.collisions if c["impulse"] >= 150.0])
            lat_txt = "%.2f m" % lat if lat is not None else "n/a"
            draw_line("YOUR CNN MODEL driving (autopilot OFF) | %s" % backend_name, 8, (120, 255, 140))
            draw_line("Spawn #%d | Time: %.1fs | Distance: %.0f m | Speed: %.1f km/h" % (
                cur_spawn_idx, sim_elapsed, dist_m, speed_kmh), 34)
            draw_line("Steer: %+.3f (scale %.2f)  Throttle: %.2f  Brake: %.2f" % (
                steer_smoothed, steer_scale, throttle, brake), 58)
            draw_line("Lane offset: %s | Collisions: %d | Lane lines: %d | Resets: %d" % (
                lat_txt, col_cnt, rig.lane_invasions, total_resets), 82)

            # Steering bar
            bx, by, bw = 12, args.height - 92, 320
            pygame.draw.rect(display, (0, 0, 0), (bx - 6, by - 20, bw + 12, 44))
            pygame.draw.rect(display, (90, 90, 90), (bx, by, bw, 12))
            pygame.draw.line(display, (255, 255, 255), (bx + bw // 2, by - 4), (bx + bw // 2, by + 16), 2)
            sx = int(bx + (np.clip(steer_smoothed, -1.0, 1.0) + 1.0) * 0.5 * bw)
            pygame.draw.circle(display, (0, 255, 120), (sx, by + 6), 8)
            lbl = font_small.render("< L      steering       R >", True, (220, 220, 220))
            display.blit(lbl, (bx + 35, by - 21))

            draw_line("ESC quit | R next spawn | SPACE auto-reset:%s | +/- steer scale | Up/Dn speed" % (
                "ON" if auto_reset else "OFF"), args.height - 36, (200, 220, 255), small=True)
            draw_line("Weather: %s | %s control | Mode: %s" % (
                args.weather, args.control, "ASYNC" if not args.sync else "SYNC %.2fs" % args.fixed_delta),
                args.height - 18, (180, 180, 180), small=True)

            # Banner overlay for resets / events
            banner_text = None
            banner_color = (255, 220, 60)
            if pending_reset is not None:
                banner_text = "RESET: %s -> next spawn..." % pending_reset[0]
                banner_color = (255, 110, 90)
            elif now_wall < banner_until:
                banner_text = last_banner
            if banner_text:
                bs = font_big.render(banner_text[:58], True, banner_color, (15, 15, 15))
                display.blit(bs, (max(10, (args.width - bs.get_width()) // 2), args.height // 2 - 24))

            pygame.display.flip()
            clock.tick(40)
            total_frames += 1

    except KeyboardInterrupt:
        print("\nInterrupted by user.", flush=True)
    finally:
        print("\nCleaning up car and sensors, restoring CARLA weather/settings...", flush=True)
        _cleanup_global()
        print("Done. Removed all spawned actors and restored settings.", flush=True)
    return 0


if __name__ == "__main__":
    _rc = 0
    try:
        _rc = main() or 0
    except SystemExit as _se:
        _rc = int(_se.code or 0) if isinstance(_se.code, int) else 1
    except Exception:
        import traceback
        traceback.print_exc()
        _rc = 1
    finally:
        try:
            _cleanup_global()
        except Exception:
            pass
    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == "win32":
        ctypes.windll.kernel32.TerminateProcess(ctypes.windll.kernel32.GetCurrentProcess(), int(_rc) & 0xFFFFFFFF)
        while True:
            time.sleep(3600)
    else:
        os._exit(_rc)
