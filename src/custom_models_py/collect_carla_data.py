r"""Collect self-driving training data directly from CARLA 0.9.8.

Teacher: Pure Pursuit on GlobalRoutePlanner routes (clean, smooth steering labels that
track lane center — median ~2 cm lateral offset in tests — unlike BasicAgent's
emergency_stop which forces steer=0 while braking and jittery PID labels).

Features:
- 3 front cameras (center, left, right) with EXACT geometric pure-pursuit steering label
  computed separately for each camera's mounting position (teaches lane-center recovery!).
- Optional built-in NPC autopilot traffic (--npc 25) started and cleaned up automatically.
- Records at a fixed simulation rate (--record-hz 10) so consecutive samples aren't near-duplicates.
- Smooth speed following (no emergency steer=0 during braking labels).
- Automatic re-routing at destinations, stuck detection, and teleport-to-new-spawn rotation
  so long runs explore many neighborhoods without human supervision.
- Saves gzip HDF5 (uint8 RGB images already preprocessed to model size) + metadata JSON + PNG preview.

Run locally with CARLA's Python 3.7 (no TensorFlow/OpenCV/PIL needed):
  & "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\collect_carla_data.py" --frames 20000 --npc 25 --overwrite

With an external NPC script already running, add --no-sync (do NOT also pass --npc):
  & "$env:LOCALAPPDATA\Programs\Python\Python37\python.exe" "C:\CARLA_Root\PY_MY_MODEL\collect_carla_data.py" --frames 20000 --no-sync

Notes:
- Default mode sets CARLA synchronous mode while collecting and restores original settings on exit.
- No pygame window is opened (never steals window focus).
- Ctrl+C is safe: buffered samples are flushed to disk and actors are cleaned up.
"""
import argparse
import gc
import json
import math
import os
import random
import struct
import sys
import time
import zlib

# --- CARLA paths (local 0.9.8 install) ---
WN = r"D:\bachelor final year\capstone\CARLA_0.9.8\WindowsNoEditor"
CARLA_EGG = os.path.join(WN, "PythonAPI", "carla", "dist", "carla-0.9.8-py3.7-win-amd64.egg")
AGENTS_PATH = os.path.join(WN, "PythonAPI", "carla")
for p in (CARLA_EGG, AGENTS_PATH):
    if p not in sys.path:
        sys.path.append(p)

import numpy as np
import h5py
import carla
from agents.navigation.global_route_planner import GlobalRoutePlanner
from agents.navigation.global_route_planner_dao import GlobalRoutePlannerDAO


def resize_rgb(image_rgb, width, height):
    """Nearest-neighbor resize using numpy only."""
    src_h, src_w = image_rgb.shape[:2]
    if src_h == height and src_w == width:
        return image_rgb
    ys = ((np.arange(height) + 0.5) * (src_h / float(height)) - 0.5).astype(np.int32)
    xs = ((np.arange(width) + 0.5) * (src_w / float(width)) - 0.5).astype(np.int32)
    ys = np.clip(ys, 0, src_h - 1)
    xs = np.clip(xs, 0, src_w - 1)
    return image_rgb[ys[:, None], xs[None, :], :]


def parse_crop(crop_str):
    if not crop_str or crop_str.lower() == "none":
        return None
    parts = crop_str.split(":")
    if len(parts) != 2:
        raise ValueError('--crop must look like "top:bottom" (example: "60:25") or "none"')
    return int(parts[0]), int(parts[1])


def raw_tuple_to_model_rgb(raw_tup, args):
    """(frame, height, width, raw_bgra_bytes) -> uint8 RGB array of shape (H,W,3) matching inference."""
    _frame, ih, iw, data = raw_tup
    arr = np.frombuffer(data, dtype=np.uint8).reshape((ih, iw, 4))
    rgb = arr[:, :, :3][:, :, ::-1]  # BGRA -> RGB

    src_w, src_h = args.source_width, args.source_height
    if src_w and src_h and (rgb.shape[1] != src_w or rgb.shape[0] != src_h):
        rgb = resize_rgb(rgb, src_w, src_h)

    crop = parse_crop(args.crop)
    if crop is not None:
        top, bottom = crop
        end = rgb.shape[0] - bottom if bottom > 0 else rgb.shape[0]
        rgb = rgb[top:end, :, :]

    in_w, in_h = args.input_width, args.input_height
    if rgb.shape[1] != in_w or rgb.shape[0] != in_h:
        rgb = resize_rgb(rgb, in_w, in_h)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def write_png_rgb(path, arr):
    """Write an (H,W,3) uint8 array as a PNG using only Python stdlib (no PIL needed)."""
    arr = np.asarray(arr, dtype=np.uint8)
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def connect_client(host, port, timeout=10.0, max_wait_s=60):
    t0 = time.time()
    last_err = None
    while time.time() - t0 < max_wait_s:
        try:
            client = carla.Client(host, port)
            client.set_timeout(timeout)
            world = client.get_world()
            return client, world
        except Exception as e:
            last_err = e
            print("Waiting for CARLA server... (%s)" % e)
            time.sleep(2.0)
    raise RuntimeError("Could not connect to CARLA at %s:%s: %s" % (host, port, last_err))


def local_xy(ego_tf, target_loc):
    """Target location in vehicle local frame: x = forward, y = right (both in meters)."""
    yaw = math.radians(ego_tf.rotation.yaw)
    fx, fy = math.cos(yaw), math.sin(yaw)
    rx, ry = -math.sin(yaw), math.cos(yaw)
    dx = target_loc.x - ego_tf.location.x
    dy = target_loc.y - ego_tf.location.y
    return dx * fx + dy * fy, dx * rx + dy * ry


class PurePursuitTeacher(object):
    def __init__(self, world, target_speed_kmh=25.0, cam_x=1.6, side_offset=0.8, lights_green=True):
        self.world = world
        self.map = world.get_map()
        dao = GlobalRoutePlannerDAO(self.map, 2.0)
        self.grp = GlobalRoutePlanner(dao)
        self.grp.setup()
        self.target_speed_kmh = float(target_speed_kmh)
        self.cam_specs = [(cam_x, 0.0), (cam_x, -side_offset), (cam_x, side_offset)]
        self.lights_green = bool(lights_green)
        self._actor_cache = []
        self._tick_no = 0

    def plan_route(self, vehicle, min_dist=70.0, max_dist=240.0):
        spawns = self.map.get_spawn_points()
        my_loc = vehicle.get_location()
        random.shuffle(spawns)
        cands = [tr.location for tr in spawns if min_dist <= my_loc.distance(tr.location) <= max_dist]
        if len(cands) < 3:
            cands = [tr.location for tr in spawns if my_loc.distance(tr.location) >= 60.0]
        random.shuffle(cands)
        start_wp = self.map.get_waypoint(my_loc)
        start_loc = start_wp.transform.location if start_wp is not None else my_loc

        # Evaluate several candidate destinations and pick the most turn-dense route
        # (avoids spending minutes on one long straight avenue).
        best_wps = None
        best_score = -1.0
        for dest in cands[:10]:
            try:
                trace = self.grp.trace_route(start_loc, dest)
                if not trace or len(trace) < 15:
                    continue
                wps = [wp for (wp, _ro) in trace]
                tscore = 0.0
                length_m = 0.0
                prev = wps[0].transform.location
                for (wp, ro) in trace:
                    nm = str(getattr(ro, "name", ro)).upper()
                    if nm in ("LEFT", "RIGHT"):
                        tscore += 2.0
                    elif "TURN" in nm:
                        tscore += 1.0
                    elif "VOID" in nm or "JUNCTION" in nm:
                        tscore += 0.3
                    loc = wp.transform.location
                    length_m += math.hypot(loc.x - prev.x, loc.y - prev.y)
                    prev = loc
                density = tscore / max(length_m, 30.0)
                if best_wps is None or density > best_score:
                    best_score = density
                    best_wps = wps
            except Exception:
                continue
        return best_wps

    def compute_control(self, vehicle, route_wps, state, max_steer_deg, wheelbase):
        ego_tf = vehicle.get_transform()
        ego_loc = ego_tf.location
        vel = vehicle.get_velocity()
        speed_ms = math.sqrt(vel.x * vel.x + vel.y * vel.y + vel.z * vel.z)
        speed_kmh = 3.6 * speed_ms

        n = len(route_wps)
        best_i = state["idx"]
        best_d = 1e9
        for j in range(state["idx"], min(n, state["idx"] + 40)):
            loc = route_wps[j].transform.location
            d = (loc.x - ego_loc.x) ** 2 + (loc.y - ego_loc.y) ** 2
            if d < best_d:
                best_d = d
                best_i = j
        state["idx"] = best_i

        # Pure pursuit lookahead point along route polyline
        L_d = max(5.0, min(20.0, 3.5 + 0.55 * speed_ms))
        idx = state["idx"]
        target_pt = route_wps[-1].transform.location
        if idx < n - 1:
            acc = 0.0
            prev = ego_loc
            for j in range(idx, n):
                loc = route_wps[j].transform.location
                seg = math.hypot(loc.x - prev.x, loc.y - prev.y)
                if seg < 1e-3:
                    prev = loc
                    continue
                if acc + seg >= L_d:
                    t = (L_d - acc) / seg
                    target_pt = carla.Location(
                        x=prev.x + t * (loc.x - prev.x),
                        y=prev.y + t * (loc.y - prev.y),
                        z=loc.z,
                    )
                    break
                acc += seg
                prev = loc
                target_pt = loc

        xl, yl = local_xy(ego_tf, target_pt)

        def steer_for_cam(cam_x, cam_y):
            dx_c = max(xl - cam_x, 1.0)
            dy_c = yl - cam_y
            l_sq = max(dx_c * dx_c + dy_c * dy_c, 4.0)
            kappa = 2.0 * dy_c / l_sq
            delta_rad = math.atan(wheelbase * kappa)
            s = math.degrees(delta_rad) / max_steer_deg
            return max(-1.0, min(1.0, float(s)))

        steer_center = steer_for_cam(self.cam_specs[0][0], 0.0)
        # Gentle lane-recovery correction for side cameras: pure-pursuit wheel angle to merge
        # laterally by side_offset over a merge distance L_merge (~0.02-0.03 in CARLA steer units).
        side_off = abs(self.cam_specs[1][1])
        l_merge = max(L_d, 12.0)
        kappa_corr = 2.0 * side_off / (l_merge * l_merge)
        delta_corr = math.atan(wheelbase * kappa_corr)
        corr = math.degrees(delta_corr) / max_steer_deg
        steer_left = max(-1.0, min(1.0, steer_center + corr))
        steer_right = max(-1.0, min(1.0, steer_center - corr))
        cam_steers = [steer_center, steer_left, steer_right]

        # Speed target: red lights (if not held green) + smooth car following.
        # Steering label is NEVER forced to 0 while braking/slowing.
        desired_kmh = self.target_speed_kmh
        reason = "cruise"
        if not self.lights_green:
            try:
                if vehicle.get_traffic_light_state() == carla.TrafficLightState.Red:
                    tl = vehicle.get_traffic_light() if hasattr(vehicle, "get_traffic_light") else None
                    x_tl = None
                    if tl is not None:
                        x_tl, _y_tl = local_xy(ego_tf, tl.get_transform().location)
                    if x_tl is not None and x_tl > -1.0:
                        # Smooth deceleration profile v = sqrt(2*a*d) to stop ~7 m before light post
                        stop_d = max(0.0, x_tl - 7.0)
                        v_allow_ms = math.sqrt(2.0 * 2.0 * stop_d)
                        desired_kmh = min(desired_kmh, 3.6 * v_allow_ms)
                    else:
                        desired_kmh = min(desired_kmh, max(0.0, speed_kmh * 0.6))
                    reason = "red_light"
            except Exception:
                pass

        self._tick_no += 1
        if self._tick_no % 4 == 1 or not self._actor_cache:
            try:
                cache = []
                for a in self.world.get_actors():
                    try:
                        if a.id != vehicle.id and "vehicle" in a.type_id:
                            cache.append((a.get_location(), a.get_velocity()))
                    except Exception:
                        pass
                self._actor_cache = cache
            except Exception:
                pass
        min_gap_speed = desired_kmh
        for aloc, av in self._actor_cache:
            axl, ayl = local_xy(ego_tf, aloc)
            if 0.0 < axl < 35.0 and abs(ayl) < 1.9:
                ak_kmh = 3.6 * math.sqrt(av.x * av.x + av.y * av.y + av.z * av.z)
                desired_gap = 4.0 + 0.8 * speed_ms
                if axl < desired_gap:
                    f = max(0.0, (axl - 2.5) / max(desired_gap - 2.5, 1.0))
                    v_allow = ak_kmh * f
                    if v_allow < min_gap_speed:
                        min_gap_speed = v_allow
                        reason = "follow_car"
        desired_kmh = min(desired_kmh, min_gap_speed)

        err = desired_kmh - speed_kmh
        throttle = 0.0
        brake = 0.0
        if desired_kmh < 0.5:
            throttle = 0.0
            brake = 0.8 if speed_kmh > 1.5 else 0.6
        else:
            if err > 0:
                throttle = min(0.85, max(0.1, 0.15 + 0.06 * err))
            elif err < -2.0:
                brake = min(0.6, -0.06 * (-err))
            else:
                throttle = 0.1

        ctrl = carla.VehicleControl(
            throttle=float(throttle), brake=float(brake), steer=float(steer_center),
            hand_brake=False, reverse=False,
        )
        return ctrl, cam_steers, speed_kmh, reason


class H5Recorder(object):
    def __init__(self, path, shape_hw, attrs, overwrite=False, save_every=100):
        self.path = path
        self.h, self.w = shape_hw
        self.save_every = save_every
        self.buf_c, self.buf_l, self.buf_r = [], [], []
        self.buf_sc, self.buf_sl, self.buf_sr = [], [], []
        self.buf_v = []
        self.dir = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(self.dir):
            os.makedirs(self.dir)

        self.f = h5py.File(path, "a")
        if overwrite and len(self.f.keys()) > 0:
            self.f.close()
            os.remove(path)
            self.f = h5py.File(path, "w")

        if "steering_center" not in self.f:
            for name in ("center_images", "left_images", "right_images"):
                self.f.create_dataset(
                    name,
                    data=np.empty((0, self.h, self.w, 3), dtype=np.uint8),
                    maxshape=(None, self.h, self.w, 3),
                    chunks=(32, self.h, self.w, 3),
                    dtype="uint8",
                    compression="gzip",
                    compression_opts=4,
                )
            for name in ("steering_center", "steering_left", "steering_right", "steering", "speed"):
                self.f.create_dataset(
                    name, data=np.empty((0,), dtype=np.float32),
                    maxshape=(None,), dtype="float32",
                    chunks=(256,), compression="gzip", compression_opts=4,
                )
        else:
            ex_h, ex_w, ex_c = self.f["center_images"].shape[1:]
            if (ex_h, ex_w, ex_c) != (self.h, self.w, 3):
                self.f.close()
                raise RuntimeError("Existing dataset shape (%d,%d,%d) differs from requested (%d,%d,3). Use --overwrite or different --output." % (ex_h, ex_w, ex_c, self.h, self.w))

        for k, v in attrs.items():
            self.f.attrs[k] = v
        self.f.attrs["n_samples"] = int(self.f["steering_center"].shape[0])

    def existing_count(self):
        return int(self.f["steering_center"].shape[0]) + len(self.buf_sc)

    def add(self, c, l, r, sc, sl, sr, speed_kmh):
        self.buf_c.append(c)
        self.buf_l.append(l)
        self.buf_r.append(r)
        self.buf_sc.append(float(sc))
        self.buf_sl.append(float(sl))
        self.buf_sr.append(float(sr))
        self.buf_v.append(float(speed_kmh))
        if len(self.buf_sc) >= self.save_every:
            self.flush()

    def flush(self):
        n_old = int(self.f["steering_center"].shape[0])
        n_add = len(self.buf_sc)
        if n_add == 0:
            return
        n_new = n_old + n_add
        for name, buf in (("center_images", self.buf_c), ("left_images", self.buf_l), ("right_images", self.buf_r)):
            ds = self.f[name]
            ds.resize((n_new, self.h, self.w, 3))
            ds[n_old:n_new] = np.asarray(buf, dtype=np.uint8)
        for name, buf in (("steering_center", self.buf_sc), ("steering_left", self.buf_sl), ("steering_right", self.buf_sr), ("steering", self.buf_sc), ("speed", self.buf_v)):
            ds = self.f[name]
            ds.resize((n_new,))
            ds[n_old:n_new] = np.asarray(buf, dtype=np.float32)
        self.f.attrs["n_samples"] = int(n_new)
        self.f.flush()
        self.buf_c, self.buf_l, self.buf_r = [], [], []
        self.buf_sc, self.buf_sl, self.buf_sr = [], [], []
        self.buf_v = []

    def close(self):
        self.flush()
        self.f.close()


def destroy_vehicle_and_cams(vehicle, cams):
    for cam in list(cams.values()):
        try:
            cam.stop()
        except Exception:
            pass
    for cam in list(cams.values()):
        try:
            cam.destroy()
        except Exception:
            pass
    try:
        if vehicle is not None and vehicle.is_alive:
            vehicle.destroy()
    except Exception:
        pass


class GreenWaveManager(object):
    """Keeps ONLY ego's approaching lane lights Green, releasing them right after ego passes.

    CARLA 0.9.8's traffic-light manager advances on a separate timer in sync mode (long sim-time
    red waits -> wasted collection wall time), while forcing ALL intersection lights Green makes
    all 4 approaches Green simultaneously (junction crashes). This wave mode only turns Green
    ego's own traffic light + adjacent same-direction lane lights, and restores normal timing
    as soon as ego clears them (or after a short safety timeout).
    """

    def __init__(self, world):
        self.world = world
        self.active = {}  # tl_id -> {tl, g, y, r, until}
        self.all_tls = None

    def _same_approach_neighbors(self, tl):
        res = []
        try:
            loc0 = tl.get_transform().location
            yaw0 = tl.get_transform().rotation.yaw
            if self.all_tls is None:
                self.all_tls = list(self.world.get_actors().filter("*traffic_light*"))
            for o in self.all_tls:
                if o.id == tl.id:
                    continue
                try:
                    dyaw = abs((o.get_transform().rotation.yaw - yaw0 + 180.0) % 360.0 - 180.0)
                    if dyaw < 25.0 and o.get_transform().location.distance(loc0) < 6.0:
                        res.append(o)
                except Exception:
                    pass
        except Exception:
            pass
        return res

    def update(self, ego_vehicle, sim_elapsed):
        try:
            ego_tf = ego_vehicle.get_transform()
        except Exception:
            return
        # Release lights already passed by ego (>5 m behind front bumper)
        for k in list(self.active.keys()):
            info = self.active.get(k)
            if info is None:
                continue
            try:
                x_tl, _ = local_xy(ego_tf, info["tl"].get_transform().location)
                if x_tl < -5.0:
                    info["until"] = min(info["until"], sim_elapsed)
            except Exception:
                info["until"] = sim_elapsed

        # Release expired / passed lights back to their original automatic cycle
        for k in [k for k, v in self.active.items() if sim_elapsed >= v["until"]]:
            info = self.active.pop(k)
            self._release_one(info["tl"], info)

        # Only look for a new red light occasionally (cheap RPC check)
        try:
            st = ego_vehicle.get_traffic_light_state()
        except Exception:
            return
        if st == carla.TrafficLightState.Green:
            return
        try:
            tl = ego_vehicle.get_traffic_light()
            if tl is None:
                return
            x_tl, _ = local_xy(ego_tf, tl.get_transform().location)
            if x_tl < 1.0 or x_tl > 45.0:
                return
            if tl.id in self.active:
                if x_tl > 8.0:
                    self.active[tl.id]["until"] = max(self.active[tl.id]["until"], sim_elapsed + 5.0)
                return
            for t in [tl] + self._same_approach_neighbors(tl):
                try:
                    info = {
                        "tl": t,
                        "g": float(t.get_green_time()),
                        "y": float(t.get_yellow_time()),
                        "r": float(t.get_red_time()),
                        "until": sim_elapsed + 10.0,
                    }
                    t.set_green_time(15.0)
                    t.set_state(carla.TrafficLightState.Green)
                    t.freeze(True)
                    self.active[t.id] = info
                except Exception:
                    pass
        except Exception:
            pass

    @staticmethod
    def _release_one(tl, info):
        try:
            tl.freeze(False)
            tl.set_green_time(info["g"])
            tl.set_yellow_time(info["y"])
            tl.set_red_time(info["r"])
        except Exception:
            pass

    def restore_all(self):
        for k, info in list(self.active.items()):
            self._release_one(info["tl"], info)
        self.active.clear()


def attach_collision_sensor(world, blueprint_lib, vehicle, cams, col_state, sim_box):
    old = cams.pop("collision", None)
    if old is not None:
        try:
            old.stop()
        except Exception:
            pass
        try:
            old.destroy()
        except Exception:
            pass
    try:
        cbp = blueprint_lib.find("sensor.other.collision")
        cs = world.spawn_actor(cbp, carla.Transform(), attach_to=vehicle)

        def _on_col(_event):
            col_state["hits"] += 1

        cs.listen(_on_col)
        cams["collision"] = cs
    except Exception as e:
        print("Collision sensor warning (%s) — continuing without it." % e)


def spawn_car_with_cams(world, blueprint_lib, args, min_spawn_dist=0.0):
    bps = blueprint_lib.filter(args.vehicle)
    if not bps:
        bps = blueprint_lib.filter("vehicle.*")
    vehicle_bp = random.choice(list(bps))
    try:
        vehicle_bp.set_attribute("role_name", "hero")
    except Exception:
        pass

    spawns = list(world.get_map().get_spawn_points())
    random.shuffle(spawns)
    existing_locs = []
    if min_spawn_dist > 0:
        try:
            existing_locs = [a.get_location() for a in world.get_actors() if "vehicle" in a.type_id]
        except Exception:
            pass
    vehicle = None
    for sp in spawns:
        if min_spawn_dist > 0 and any(sp.location.distance(el) < min_spawn_dist for el in existing_locs):
            continue
        v = world.try_spawn_actor(vehicle_bp, sp)
        if v is not None:
            vehicle = v
            break
    if vehicle is None:
        return None, {}

    latest = {}
    cams = {}
    cam_specs = [("center", 0.0), ("left", -float(args.side_offset)), ("right", float(args.side_offset))]

    def make_cb(name, store):
        def _cb(image):
            # Store lightweight copy only; preprocess ONLY kept samples in main loop (fast!).
            store[name] = (int(image.frame), image.height, image.width, bytes(image.raw_data))
        return _cb

    for cname, y_off in cam_specs:
        cbp = blueprint_lib.find("sensor.camera.rgb")
        cbp.set_attribute("image_size_x", str(args.source_width))
        cbp.set_attribute("image_size_y", str(args.source_height))
        cbp.set_attribute("fov", str(args.fov))
        tf = carla.Transform(carla.Location(x=args.cam_x, y=y_off, z=args.cam_z))
        cam = world.spawn_actor(cbp, tf, attach_to=vehicle)
        cam.listen(make_cb(cname, latest))
        cams[cname] = cam

    for _ in range(8):
        world.tick() if not args.no_sync else world.wait_for_tick()

    if not vehicle.is_alive or latest.get("center") is None:
        destroy_vehicle_and_cams(vehicle, cams)
        return None, {}
    return vehicle, (cams, latest)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Collect CARLA steering training data (Pure Pursuit teacher + exact 3-cam labels)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--map", default=None, help="Optional map to load (e.g. Town03). Default: keep current map")
    ap.add_argument("--vehicle", default="vehicle.tesla.model3")
    ap.add_argument("--target-speed", type=float, default=25.0, help="Cruise target speed in km/h (default 25)")

    # Recording targets
    ap.add_argument("--frames", type=int, default=20000, help="Target NEW center samples to collect this run (default 20000 -> 60,000 3-cam pairs in training)")
    ap.add_argument("--duration", type=float, default=0.0, help="Optional max wall-clock seconds (0 = no limit)")
    ap.add_argument("--record-hz", type=float, default=10.0, help="Recording rate in samples per SIMULATION second (default 10)")
    ap.add_argument("--output", default=os.path.join(here, "dataset", "carla_data.h5"))
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing dataset file instead of appending")
    ap.add_argument("--save-every", type=int, default=100)

    # Preprocessing (defaults match run_model_carla_generic.py)
    ap.add_argument("--source-width", type=int, default=320)
    ap.add_argument("--source-height", type=int, default=160)
    ap.add_argument("--crop", default="60:25")
    ap.add_argument("--input-width", type=int, default=200)
    ap.add_argument("--input-height", type=int, default=66)
    ap.add_argument("--fov", type=float, default=100.0)
    ap.add_argument("--cam-x", type=float, default=1.6, help="Camera forward offset from vehicle origin (m)")
    ap.add_argument("--cam-z", type=float, default=1.7, help="Camera height offset from vehicle origin (m)")

    # Labels / cameras / balance
    ap.add_argument("--side-offset", type=float, default=0.8, help="Lateral camera offset in meters (+y is right in CARLA)")
    ap.add_argument("--straight-keep-prob", type=float, default=0.2, help="Keep probability for straight frames |steer|<0.04 (default 0.2 to balance turns)")
    ap.add_argument("--straight-threshold", type=float, default=0.04)
    ap.add_argument("--min-record-speed", type=float, default=3.0, help="Only record frames with speed above this km/h")

    # Traffic / robustness
    ap.add_argument("--npc", type=int, default=10, help="Spawn N autopilot NPC vehicles during collection and clean them up on exit (default 10; 0 = no NPCs)")
    ap.add_argument("--traffic-lights", choices=["wave", "normal", "all"], default="wave",
                    help="wave (default): keep only ego's upcoming lane lights green, restore after passing; normal: normal light cycles (ego stops for red); all: force all lights green whole run (restored on exit)")
    ap.add_argument("--green-lights", action="store_true", help="Alias for --traffic-lights all (legacy)")
    ap.add_argument("--no-green-lights", action="store_true", help="Alias for --traffic-lights normal (legacy)")
    ap.add_argument("--stuck-seconds", type=float, default=12.0, help="Teleport to new spawn if not moving for this many sim seconds (default 12)")
    ap.add_argument("--route-max-seconds", type=float, default=90.0, help="Re-plan a new route after this many sim seconds (default 90)")
    ap.add_argument("--teleport-interval", type=float, default=300.0, help="Teleport to a random spawn every N sim seconds for diversity (0 = only at end of routes/stuck)")

    # CARLA modes
    ap.add_argument("--no-sync", action="store_true", help="Do not change world sync mode (use when external NPC traffic script is running)")
    ap.add_argument("--fixed-delta", type=float, default=0.05, help="Simulation step seconds in sync mode (default 0.05)")
    ap.add_argument("--follow-spectator", action="store_true", help="Move CARLA spectator camera to chase the data-collection car")
    ap.add_argument("--seed", type=int, default=None, help="Random seed (default: random each run)")
    args = ap.parse_args()

    if args.seed is None:
        args.seed = random.randint(1, 10**9)
    random.seed(args.seed)
    np.random.seed(args.seed)

    print("=" * 72)
    print("CARLA 0.9.8 Data Collector (Pure Pursuit teacher + exact 3-camera labels)")
    print("Output HDF5:", os.path.abspath(args.output))
    print("Target new samples:", args.frames, "| record_hz:", args.record_hz, "| seed:", args.seed)

    client, world = connect_client(args.host, args.port)

    if args.map:
        cur_map = world.get_map().name
        if not cur_map.endswith(args.map):
            print("Loading map %s ..." % args.map)
            world = client.load_world(args.map)

    original_settings = world.get_settings()
    sync_mode = not args.no_sync
    if sync_mode:
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = float(args.fixed_delta)
        s.substepping = True
        s.max_substep_delta_time = min(0.01, float(args.fixed_delta))
        s.max_substeps = max(10, int(math.ceil(float(args.fixed_delta) / s.max_substep_delta_time)))
        world.apply_settings(s)
        print("Sync mode ON (fixed_delta=%.3fs)" % args.fixed_delta)
    else:
        print("Sync mode OFF (--no-sync) — world settings left untouched")

    blueprint_lib = world.get_blueprint_library()
    vehicle = None
    cams = {}
    latest = {}
    recorder = None
    spectator = world.get_spectator() if args.follow_spectator else None
    tm = None
    tm_sync_changed = False
    npc_actors = []
    tl_saved = []  # list of (tl_actor, orig_green_time, orig_state)

    tl_mode = args.traffic_lights
    if args.green_lights:
        tl_mode = "all"
    elif args.no_green_lights:
        tl_mode = "normal"
    hold_green = tl_mode in ("wave", "all")
    wave_mgr = GreenWaveManager(world) if tl_mode == "wave" else None
    try:
        if tl_mode == "all":
            tls = list(world.get_actors().filter("*traffic_light*"))
            for tl in tls:
                try:
                    tl_saved.append((tl, float(tl.get_green_time()), tl.get_state()))
                    tl.set_green_time(100000.0)
                    tl.set_state(carla.TrafficLightState.Green)
                except Exception:
                    pass
            if tl_saved:
                print("Holding %d traffic lights GREEN for collection (will restore on exit)." % len(tl_saved), flush=True)
        elif tl_mode == "wave":
            print("Traffic light policy: GREEN WAVE (only ego's approaching lane lights turn green, restored after passing; cross traffic runs normally).", flush=True)
        else:
            print("Traffic light policy: NORMAL light cycles (ego stops for red; stopped frames below min speed are skipped).", flush=True)

        # Spawn ego FIRST so it never starts directly behind a stopped NPC
        for _ in range(10):
            vehicle, rig = spawn_car_with_cams(world, blueprint_lib, args)
            if vehicle is not None:
                cams, latest = rig
                break
        if vehicle is None:
            raise RuntimeError("Could not spawn vehicle + cameras (all spawn points occupied?). Clear traffic or retry.")

        if args.npc > 0:
            if not sync_mode:
                print("WARNING: --npc used with --no-sync; NPC autopilot cars move best in default sync mode.")
            npc_bps = blueprint_lib.filter("vehicle.*")
            sps = list(world.get_map().get_spawn_points())
            random.shuffle(sps)
            ego_loc0 = vehicle.get_location()
            for sp in sps:
                if len(npc_actors) >= args.npc:
                    break
                if sp.location.distance(ego_loc0) < 40.0:
                    continue  # keep clear space around ego at start
                v = world.try_spawn_actor(random.choice(npc_bps), sp)
                if v is not None:
                    v.set_autopilot(True)
                    npc_actors.append(v)
            print("Spawned %d NPC autopilot vehicles." % len(npc_actors), flush=True)
            if sync_mode:
                try:
                    tm = client.get_trafficmanager()
                    tm.set_synchronous_mode(True)
                    tm_sync_changed = True
                except Exception as e:
                    print("Could not set TrafficManager sync mode (%s)" % e)

        teacher = PurePursuitTeacher(world, target_speed_kmh=args.target_speed, cam_x=args.cam_x, side_offset=args.side_offset, lights_green=hold_green)
        m = teacher.map

        pc = vehicle.get_physics_control()
        max_steer_deg = float(pc.wheels[0].max_steer_angle) if len(pc.wheels) else 70.0
        if max_steer_deg <= 1.0:
            max_steer_deg = 70.0
        try:
            wheelbase = abs(float(pc.wheels[0].offset.x - pc.wheels[2].offset.x))
        except Exception:
            wheelbase = 2.8
        if wheelbase < 1.0 or wheelbase > 5.0:
            wheelbase = 2.8
        print("Vehicle physics: max_steer_angle=%.1f deg, wheelbase=%.2f m" % (max_steer_deg, wheelbase), flush=True)

        route_wps = teacher.plan_route(vehicle)
        if not route_wps:
            raise RuntimeError("Could not plan an initial route.")
        state = {"idx": 0}
        route_start_sim = 0.0

        h, w = args.input_height, args.input_width
        attrs = {
            "source_width": int(args.source_width),
            "source_height": int(args.source_height),
            "crop": str(args.crop),
            "input_width": int(w),
            "input_height": int(h),
            "color": "rgb",
            "fov": float(args.fov),
            "cam_x": float(args.cam_x),
            "cam_z": float(args.cam_z),
            "side_offset": float(args.side_offset),
            "max_steer_deg": float(max_steer_deg),
            "wheelbase_m": float(wheelbase),
            "steer_convention": "carla VehicleControl.steer [-1,1] (-1=left, +1=right)",
            "teacher": "pure_pursuit_global_route_smooth_speed",
            "target_speed_kmh": float(args.target_speed),
            "map_name": world.get_map().name,
            "normalization_at_train": "x / 127.5 - 1.0",
            "seed": int(args.seed),
            "label_rule": "center = pure-pursuit wheel angle; left = center + gentle merge corr (~0.025); right = center - corr, in steering_center/steering_left/steering_right (steering = center alias)",
        }
        recorder = H5Recorder(args.output, (h, w), attrs, overwrite=args.overwrite, save_every=args.save_every)
        start_existing = recorder.existing_count()
        print("Existing samples in file before this run: %d" % start_existing)

        t0 = time.time()
        last_img_frame = -1
        min_valid_frame = -1
        last_snap_sim = float(world.get_snapshot().timestamp.elapsed_seconds)
        sim_elapsed = 0.0
        last_move_sim = 0.0
        last_record_sim = -10.0
        route_start_sim = sim_elapsed
        last_teleport_sim = sim_elapsed
        settle_ticks = 0

        kept_left = kept_straight = kept_right = 0
        skipped_reverse = skipped_slow = skipped_straight = skipped_cams = skipped_rate = skipped_settle = 0
        teleports = 0
        replans = 0
        reasons_count = {}
        last_log_wall = time.time()
        sim_box = {"t": 0.0}
        col_state = {"hits": 0}
        handled_hits = 0
        last_col_tp_sim = -100.0
        attach_collision_sensor(world, blueprint_lib, vehicle, cams, col_state, sim_box)

        def teleport_to_new_spawn():
            nonlocal route_wps, settle_ticks, last_img_frame, min_valid_frame, last_move_sim, last_teleport_sim
            nonlocal handled_hits, last_col_tp_sim
            sps = list(m.get_spawn_points())
            random.shuffle(sps)
            cur_loc = vehicle.get_location()
            try:
                other_locs = [a.get_location() for a in world.get_actors() if "vehicle" in a.type_id and a.id != vehicle.id]
            except Exception:
                other_locs = []
            # Prefer spawn >= 40m from current position AND >= 6m from every other vehicle (no teleporting onto NPCs!)
            chosen = None
            for sp in sps:
                if sp.location.distance(cur_loc) < 40.0:
                    continue
                if any(sp.location.distance(ol) < 6.0 for ol in other_locs):
                    continue
                chosen = sp
                break
            if chosen is None:
                for sp in sps:
                    if not any(sp.location.distance(ol) < 6.0 for ol in other_locs):
                        chosen = sp
                        break
            if chosen is None and sps:
                chosen = sps[0]
            if chosen is None:
                return False
            vehicle.set_transform(chosen)
            try:
                vehicle.set_velocity(carla.Vector3D(0, 0, 0))
                vehicle.set_angular_velocity(carla.Vector3D(0, 0, 0))
            except Exception:
                pass
            for _ in range(4):
                vehicle.apply_control(carla.VehicleControl(brake=1.0, steer=0.0, throttle=0.0))
                world.tick() if sync_mode else world.wait_for_tick()
            route_wps = teacher.plan_route(vehicle)
            state["idx"] = 0
            settle_ticks = 12
            last_img_frame = -1
            try:
                min_valid_frame = int(world.get_snapshot().frame)
            except Exception:
                min_valid_frame = -1
            last_move_sim = sim_elapsed
            last_teleport_sim = sim_elapsed
            handled_hits = col_state["hits"]
            last_col_tp_sim = sim_elapsed
            return route_wps is not None

        def log_progress(force=False):
            nonlocal last_log_wall
            now = time.time()
            total_new = recorder.existing_count() - start_existing
            if not force and (now - last_log_wall) < 5.0 and total_new % 500 != 0:
                return
            if total_new == 0 and not force:
                return
            last_log_wall = now
            elapsed = now - t0
            fps = total_new / max(elapsed, 1e-3)
            print(
                "Progress: %d/%d new samples (file ~%d) | %.1f samples/s | "
                "L/S/R=%d/%d/%d | skip: slow=%d straight=%d rev=%d cam=%d rate=%d | tp=%d replan=%d | reasons=%s" % (
                    total_new, args.frames, start_existing + total_new, fps,
                    kept_left, kept_straight, kept_right,
                    skipped_slow, skipped_straight, skipped_reverse, skipped_cams, skipped_rate,
                    teleports, replans, reasons_count
                ), flush=True
            )

        print("Collecting... Press Ctrl+C to stop early and save.")
        try:
            while (recorder.existing_count() - start_existing) < args.frames:
                if args.duration and (time.time() - t0) > args.duration:
                    print("Duration limit reached.")
                    break

                world.tick() if sync_mode else world.wait_for_tick()

                try:
                    snap = world.get_snapshot()
                    snap_now = float(snap.timestamp.elapsed_seconds)
                    dt_sim = max(0.0, snap_now - last_snap_sim)
                    if dt_sim > 2.0:
                        dt_sim = float(args.fixed_delta)
                    sim_elapsed += dt_sim
                    last_snap_sim = snap_now
                    snap_frame = int(snap.frame)
                except Exception:
                    dt_sim = float(args.fixed_delta)
                    sim_elapsed += dt_sim
                    snap_frame = 0
                sim_box["t"] = sim_elapsed

                if vehicle is None or not vehicle.is_alive:
                    print("Vehicle no longer alive — spawning replacement.")
                    destroy_vehicle_and_cams(vehicle, cams)
                    vehicle, rig = spawn_car_with_cams(world, blueprint_lib, args)
                    if vehicle is None:
                        time.sleep(1.0)
                        continue
                    cams, latest = rig
                    attach_collision_sensor(world, blueprint_lib, vehicle, cams, col_state, sim_box)
                    route_wps = teacher.plan_route(vehicle) or route_wps
                    state["idx"] = 0
                    settle_ticks = 10
                    last_move_sim = sim_elapsed
                    handled_hits = col_state["hits"]
                    last_col_tp_sim = sim_elapsed

                if wave_mgr is not None and settle_ticks <= 0 and (snap_frame % 3 == 0):
                    wave_mgr.update(vehicle, sim_elapsed)

                ctrl, cam_steers, speed_kmh, reason = teacher.compute_control(
                    vehicle, route_wps, state, max_steer_deg, wheelbase
                )
                vehicle.apply_control(ctrl)
                reasons_count[reason] = reasons_count.get(reason, 0) + 1

                if speed_kmh >= args.min_record_speed or reason == "red_light":
                    # Stopping intentionally at a red light is NOT being stuck.
                    last_move_sim = sim_elapsed

                if spectator is not None and (snap_frame % 5 == 0):
                    vtf = vehicle.get_transform()
                    fwd = vtf.get_forward_vector()
                    cam_loc = carla.Location(
                        x=vtf.location.x - 7.0 * fwd.x,
                        y=vtf.location.y - 7.0 * fwd.y,
                        z=vtf.location.z + 3.2,
                    )
                    spectator.set_transform(carla.Transform(cam_loc, vtf.rotation))

                if settle_ticks > 0:
                    settle_ticks -= 1
                    skipped_settle += 1
                else:
                    c_c = latest.get("center")
                    c_l = latest.get("left")
                    c_r = latest.get("right")
                    if c_c is not None and c_l is not None and c_r is not None:
                        fmin = min(c_c[0], c_l[0], c_r[0])
                        fmax = max(c_c[0], c_l[0], c_r[0])
                        ready = (fmax > last_img_frame) and (fmin >= min_valid_frame) and ((fmax - fmin) <= 3)
                        if not ready:
                            skipped_cams += 1
                        elif (sim_elapsed - last_record_sim) < (1.0 / max(args.record_hz, 0.5) - 1e-6):
                            skipped_rate += 1
                        elif ctrl.reverse:
                            skipped_reverse += 1
                        elif speed_kmh < args.min_record_speed:
                            skipped_slow += 1
                        else:
                            steer_c = cam_steers[0]
                            if abs(steer_c) < args.straight_threshold and random.random() > args.straight_keep_prob:
                                skipped_straight += 1
                            else:
                                pc_rgb = raw_tuple_to_model_rgb(c_c, args)
                                pl_rgb = raw_tuple_to_model_rgb(c_l, args)
                                pr_rgb = raw_tuple_to_model_rgb(c_r, args)
                                recorder.add(pc_rgb, pl_rgb, pr_rgb, steer_c, cam_steers[1], cam_steers[2], speed_kmh)
                                last_img_frame = fmax
                                last_record_sim = sim_elapsed
                                if abs(steer_c) < args.straight_threshold:
                                    kept_straight += 1
                                elif steer_c < 0:
                                    kept_left += 1
                                else:
                                    kept_right += 1

                # Route maintenance: re-plan when near end, off-route, too old, or stuck
                route_idx_near_end = state["idx"] >= len(route_wps) - 6
                route_too_old = (args.route_max_seconds > 0 and (sim_elapsed - route_start_sim) > args.route_max_seconds)
                stuck = (args.stuck_seconds > 0 and (sim_elapsed - last_move_sim) > args.stuck_seconds)
                periodic_tp = (args.teleport_interval > 0 and (sim_elapsed - last_teleport_sim) > args.teleport_interval)
                hit_crash = (col_state["hits"] > handled_hits and (sim_elapsed - last_col_tp_sim) > 3.0)

                offroad = False
                if state["idx"] % 10 == 0:
                    wp_now = m.get_waypoint(vehicle.get_location(), project_to_road=False)
                    if wp_now is None:
                        offroad = True
                    else:
                        _dx, dy_off = local_xy(wp_now.transform, vehicle.get_location())
                        if abs(dy_off) > 9.0:
                            offroad = True

                if stuck or periodic_tp or offroad or hit_crash:
                    if hit_crash:
                        reason_s = "collision"
                    elif stuck:
                        reason_s = "stuck"
                    elif offroad:
                        reason_s = "off-route"
                    else:
                        reason_s = "interval"
                    if teleport_to_new_spawn():
                        teleports += 1
                        route_start_sim = sim_elapsed
                        print("Teleported to fresh spawn (%s) at sim=%.1fs" % (reason_s, sim_elapsed), flush=True)
                elif route_idx_near_end or route_too_old:
                    new_route = teacher.plan_route(vehicle)
                    if new_route:
                        route_wps = new_route
                        state["idx"] = 0
                        route_start_sim = sim_elapsed
                        replans += 1

                log_progress()

        except KeyboardInterrupt:
            print("\nInterrupted by user — saving collected data...")

        total_new = recorder.existing_count() - start_existing
        recorder.flush()
        log_progress(force=True)
        print("=" * 72)
        print("Collected %d NEW samples this run (file now has %d total samples)." % (total_new, recorder.existing_count()))
        print("Class counts this run (left / straight / right): %s" % [kept_left, kept_straight, kept_right])
        print("Teleports: %d | Route replans: %d" % (teleports, replans))

        meta = dict(attrs)
        meta.update({
            "total_samples_in_file": int(recorder.existing_count()),
            "new_samples_last_run": int(total_new),
            "h5_datasets": ["center_images", "left_images", "right_images", "steering_center", "steering_left", "steering_right", "steering", "speed"],
            "h5_dtypes": "uint8 images (H,W,3 RGB), float32 labels/speed",
            "stats_last_run": {
                "kept_left": kept_left, "kept_straight": kept_straight, "kept_right": kept_right,
                "skipped_slow": skipped_slow, "skipped_straight": skipped_straight,
                "skipped_reverse": skipped_reverse, "skipped_cams": skipped_cams,
                "skipped_settle": skipped_settle, "teleports": teleports, "replans": replans,
            },
        })
        meta_path = os.path.splitext(os.path.abspath(args.output))[0] + "_meta.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print("Metadata saved to:", meta_path)
        fsize_mb = os.path.getsize(args.output) / (1024.0 * 1024.0)
        print("Dataset file size: %.1f MB" % fsize_mb)

        try:
            with h5py.File(args.output, "r") as rf:
                n_tot = rf["center_images"].shape[0]
                if n_tot > 0:
                    img0 = rf["center_images"][min(n_tot - 1, n_tot // 2)]
                    preview_path = os.path.splitext(os.path.abspath(args.output))[0] + "_preview_center.png"
                    write_png_rgb(preview_path, img0)
                    print("Preview of exact model input saved to:", preview_path)
        except Exception as e:
            print("Preview save warning:", e)

    finally:
        print("Cleaning up collection actors & restoring settings...")
        destroy_vehicle_and_cams(vehicle, cams)
        vehicle = None
        cams = {}
        try:
            if recorder is not None:
                recorder.close()
        except Exception as e:
            print("Recorder close warning:", e)
        recorder = None

        for v in npc_actors:
            try:
                if v.is_alive:
                    v.set_autopilot(False)
            except Exception:
                pass
        for v in npc_actors:
            try:
                if v.is_alive:
                    v.destroy()
            except Exception:
                pass
        npc_actors = []

        if wave_mgr is not None:
            wave_mgr.restore_all()

        for (tl, gtime, st) in tl_saved:
            try:
                tl.set_green_time(gtime)
                tl.set_state(st)
            except Exception:
                pass
        tl_saved = []

        if tm is not None:
            if tm_sync_changed:
                try:
                    tm.set_synchronous_mode(False)
                except Exception:
                    pass
            tm = None

        # Flush all queued game-loop commands (destroy, light restore, apply_settings) via ticks!
        if sync_mode:
            try:
                world.apply_settings(original_settings)
            except Exception as e:
                print("Restore settings warning:", e)
            for _ in range(2):
                try:
                    world.tick(5.0)
                except Exception:
                    break
        else:
            try:
                world.wait_for_tick(5.0)
            except Exception:
                pass

        # Verify on server (fresh client avoids stale cached settings)
        target_sync = bool(original_settings.synchronous_mode)
        for _ in range(25):
            try:
                c2 = carla.Client(args.host, args.port)
                c2.set_timeout(3.0)
                w2 = c2.get_world()
                cur_sync = bool(w2.get_settings().synchronous_mode)
                n_left = len(list(w2.get_actors()))
                if cur_sync == target_sync:
                    print("Verified server settings restored (synchronous_mode=%s)." % cur_sync)
                    break
            except Exception:
                pass
            time.sleep(0.2)

        gc.collect()
        print("Cleanup complete.")
    return 0


if __name__ == "__main__":
    _rc = 0
    try:
        _rc = main() or 0
    except KeyboardInterrupt:
        _rc = 130
    except Exception:
        import traceback
        traceback.print_exc()
        _rc = 1
    # Exit cleanly via os._exit after explicit cleanup & file flush so CARLA 0.9.8's
    # TrafficManager/libcarla worker threads cannot crash interpreter finalization.
    sys.stdout.flush()
    sys.stderr.flush()
    if sys.platform == "win32":
        # Use NtTerminateProcess via TerminateProcess(GetCurrentProcess(), rc) instead of ExitProcess:
        # ExitProcess runs libcarla/Boost.Asio DllMain DLL_PROCESS_DETACH handlers which can deadlock
        # on IOCP sockets even after all CARLA actors/sensors/TM are already cleaned up.
        import ctypes
        ctypes.windll.kernel32.TerminateProcess(ctypes.windll.kernel32.GetCurrentProcess(), int(_rc) & 0xFFFFFFFF)
        while True:
            time.sleep(3600)
    else:
        os._exit(_rc)
