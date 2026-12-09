import time
import cv2 as cv
import numpy as np
import drone_core

drone = drone_core.create_drone()

ALT_TARGET = 5.0
KALT = 0.25
KALT_D = 0.18
THROTTLE_MAX = 0.50
CRUISE_READY = 3.5

RED   = (((0, 80, 80), (10, 255, 255)), ((170, 80, 80), (179, 255, 255)))
GREEN = ((42, 70, 70), (85, 255, 255))
BLUE  = ((90, 80, 80), (130, 255, 255))
MIN_AREA = 150
RED_FOLLOW_AREA = 1500
GREEN_FOLLOW_AREA = 900
TRUSS_AREA = 50000
TRUSS_COV = 0.45

YELLOW_LOW = (22, 70, 120)
YELLOW_HIGH = (45, 255, 255)
YELLOW_PRESENT = 0.04
YELLOW_STOP_DIST = 4.5
FINISH_GREEN_AREA = 15000
RIGHT_TURN_DELAY = 50
RIGHT_TURN_FRAMES = 16

KP_ROLL = 0.45
KD_ROLL = 1.5
ROLL_MAX = 0.50
KP_YAW = 0.90
KD_YAW = 1.0
YAW_MAX = 0.60
POS_DEAD = 0.05
HEAD_DEAD = 0.12

V_STRAIGHT = 7.5
V_CURVE = 4.0
V_CLIMB = 2.0
WALL_MARGIN = 3.0
KV = 0.50
PITCH_MAX = 1.0

HOLD_SECONDS = 6.0
LOST_COAST = 15

S = {
    "mode": "CLIMB",
    "pos": 0.0,
    "head": 0.0,
    "prev_pos": 0.0,
    "prev_head": 0.0,
    "lost": 0,
    "seen": False,
    "hold_t": None,
}

_n = [0]
_dbg = open("grand_prix_debug.log", "w", buffering=1)
def L(*a):
    print(*a, file=_dbg)

def mask_for(hsv, rng):
    """Build a binary mask for a color. Handles the two-range red case."""
    if isinstance(rng[0][0], tuple):
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in rng:
            m = cv.bitwise_or(m, cv.inRange(hsv, np.array(lo), np.array(hi)))
        return m
    return cv.inRange(hsv, np.array(rng[0]), np.array(rng[1]))

def band_center(mask, row_lo, row_hi, width):
    """Horizontal center (centroid) of the line within a band of rows,
    or None if the line is not present there."""
    band = mask[row_lo:row_hi, :]
    cols = band.sum(axis=0).astype(np.float64)
    if cols.sum() < MIN_AREA * 255:
        return None
    return float((cols * np.arange(width)).sum() / cols.sum())

def start():
    drone.flight.takeoff()
    print(">> Grand Prix line follower started")

def update():
    img = drone.camera.get_downward_image()
    if img is None or img.size == 0:
        drone.flight.stop()
        return

    h, w = img.shape[:2]
    cx = w / 2.0
    alt = drone.physics.get_altitude()

    vz_up = drone.physics.get_linear_velocity()[1]
    throttle = KALT * (ALT_TARGET - alt) - KALT_D * vz_up
    throttle = max(-THROTTLE_MAX, min(THROTTLE_MAX, throttle))

    if alt > 4.0:
        S["was_cruise"] = True
    if alt < 1.5 and S.get("was_cruise"):
        S["was_cruise"] = False
        S["green_used"] = False
        S["green_frames"] = 0
        S["on_green"] = False
        S["right_turn_at"] = None
        S["right_done"] = False
        S["push_fwd"] = 0
        S["ywait"] = False
        S["mode"] = "CLIMB"

    if S["mode"] == "CLIMB":
        if alt >= CRUISE_READY:
            S["mode"] = "FOLLOW"
        else:
            drone.flight.send_pcmd(0.0, 0.0, 0.0, throttle)
            return

    if S["mode"] == "HOLD":
        v = drone.physics.get_linear_velocity()
        spd = float(np.hypot(v[0], v[2]))
        pitch = 0.0 if spd > 0.4 else 0.0
        drone.flight.send_pcmd(pitch, 0.0, 0.0, throttle)
        return

    _n[0] += 1

    wall_dist = 99.0
    depth = drone.camera.get_depth_image()
    if depth is not None and depth.size:
        dh, dw = depth.shape[:2]
        ahead = depth[int(dh * 0.10):int(dh * 0.75), int(dw * 0.35):int(dw * 0.65)]
        valid = ahead[ahead > 0]
        if valid.size:
            wall_dist = float(np.percentile(valid, 15)) / 10.0

    fwd = drone.camera.get_color_image()
    if fwd is not None and fwd.size:
        fhsv = cv.cvtColor(fwd, cv.COLOR_BGR2HSV)
        ywall = cv.inRange(fhsv, np.array(YELLOW_LOW), np.array(YELLOW_HIGH))
        yfrac = cv.countNonZero(ywall) / float(fwd.shape[0] * fwd.shape[1])
        if yfrac > YELLOW_PRESENT and wall_dist < YELLOW_STOP_DIST:
            S["ywait"] = True
            drone.flight.send_pcmd(0.0, 0.0, 0.0, throttle)
            L(_n[0], "YELLOW-WAIT", "yfrac", round(yfrac, 2), "wall", round(wall_dist, 1))
            return

    if S.get("ywait"):
        S["ywait"] = False
        S["push_fwd"] = _n[0] + 30

    if _n[0] < S.get("push_fwd", 0) and wall_dist > 3.0:
        v = drone.physics.get_linear_velocity()
        spd = float(np.hypot(v[0], v[2]))
        pitch = max(0.0, min(PITCH_MAX, KV * (V_STRAIGHT - spd)))
        drone.flight.send_pcmd(pitch, 0.0, 0.0, throttle)
        L(_n[0], "PUSH-FWD", "wall", round(wall_dist, 1))
        return

    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    bottom = int(h * 0.70)
    red_mask = mask_for(hsv, RED);      red_mask[bottom:, :] = 0
    green_mask = mask_for(hsv, GREEN);  green_mask[bottom:, :] = 0
    blue_mask = mask_for(hsv, BLUE);    blue_mask[bottom:, :] = 0

    gcnts = cv.findContours(green_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    if gcnts:
        gc = max(gcnts, key=cv.contourArea)
        ga = cv.contourArea(gc)
        gx, gy, gbw, gbh = cv.boundingRect(gc)
        boxish = ga > FINISH_GREEN_AREA and 0.5 < gbw / max(1, gbh) < 2.0 and ga / float(gbw * gbh + 1) > 0.6
        if boxish:
            S["mode"] = "HOLD"
            S["hold_t"] = time.time()
            drone.flight.send_pcmd(0.0, 0.0, 0.0, throttle)
            L(_n[0], "FINISH-GREEN", "area", int(ga))
            return

    green_ok = (not S.get("green_used")) and cv.countNonZero(green_mask) > GREEN_FOLLOW_AREA
    if cv.countNonZero(red_mask) > RED_FOLLOW_AREA:
        mask, color = red_mask, "RED"
    elif green_ok:
        mask, color = green_mask, "GREEN"
    else:
        mask, color = blue_mask, "BLUE"

    if color == "GREEN":
        S["on_green"] = True
        S["green_frames"] = S.get("green_frames", 0) + 1
        if wall_dist < 4.5 and not S.get("right_done") and not S.get("right_turn_at"):
            S["right_turn_at"] = _n[0]
    elif S.get("on_green"):
        S["on_green"] = False
        if S.get("green_frames", 0) >= 4:
            S["green_used"] = True
        S["green_frames"] = 0

    rt = S.get("right_turn_at")
    if rt and not S.get("right_done") and _n[0] >= rt:
        if _n[0] < rt + RIGHT_TURN_FRAMES:
            v = drone.physics.get_linear_velocity()
            spd = float(np.hypot(v[0], v[2]))
            pitch = max(0.0, min(PITCH_MAX, KV * (V_CURVE - spd)))
            drone.flight.send_pcmd(pitch, 0.22, 0.45, throttle)
            L(_n[0], "GO-RIGHT", "f", _n[0] - rt)
            return
        S["right_done"] = True

    region = mask[:bottom, :]
    truss_area = cv.countNonZero(region)
    col_cov = np.count_nonzero(region.any(axis=0)) / float(w)
    is_truss = color == "BLUE" and truss_area > TRUSS_AREA and col_cov > TRUSS_COV
    if is_truss:
        S["truss_until"] = _n[0] + 6
    if _n[0] < S.get("truss_until", 0):
        v = drone.physics.get_linear_velocity()
        spd = float(np.hypot(v[0], v[2]))
        ys, xs = np.nonzero(region)
        cpos = (xs.mean() - w / 2.0) / (w / 2.0) if xs.size else 0.0
        roll = max(-0.12, min(0.12, 0.12 * cpos))
        pitch = KV * (V_CURVE - spd)
        pitch = max(0.0, min(PITCH_MAX, pitch))
        drone.flight.send_pcmd(pitch, roll, 0.0, throttle)
        return

    near = band_center(mask, int(h * 0.45), int(h * 0.70), w)
    far = band_center(mask, int(h * 0.08), int(h * 0.33), w)

    if near is None and far is None:
        S["lost"] += 1
        if S.get("right_done") and S["seen"] and S["lost"] > LOST_COAST:
            S["mode"] = "HOLD"
            S["hold_t"] = time.time()
            drone.flight.send_pcmd(0.0, 0.0, 0.0, throttle)
            print(">> Line ended: braking and holding")
        elif wall_dist < 2.0:
            drone.flight.send_pcmd(0.0, 0.0, 0.0, throttle)
        else:
            drone.flight.send_pcmd(0.12, 0.0, 0.0, throttle)
        L(_n[0], "NOLINE", S["lost"])
        return
    S["lost"] = 0
    S["seen"] = True

    near_x = near if near is not None else cx
    far_x = far if far is not None else near_x

    pos = (near_x - cx) / cx
    head = (far_x - cx) / cx
    S["pos"], S["head"] = pos, head

    v = drone.physics.get_linear_velocity()
    spd = float(np.hypot(v[0], v[2]))

    if abs(pos) < POS_DEAD:
        roll = 0.0
    else:
        roll = KP_ROLL * pos + KD_ROLL * (pos - S["prev_pos"])
    roll = max(-ROLL_MAX, min(ROLL_MAX, roll))

    if abs(head) < HEAD_DEAD:
        yaw = 0.0
    else:
        yaw = KP_YAW * head / (1.0 + spd / 3.0) + KD_YAW * (head - S["prev_head"])
    yaw = max(-YAW_MAX, min(YAW_MAX, yaw))

    S["prev_pos"], S["prev_head"] = pos, head

    target = V_CURVE if abs(head) > 0.20 else V_STRAIGHT
    target *= max(0.6, 1.0 - abs(pos))
    if alt < 4.0:
        target = min(target, V_CLIMB)

    if wall_dist < 2.2:
        target = 0.0
    elif wall_dist < WALL_MARGIN:
        target = min(target, 2.5)

    pitch = KV * (target - spd)
    pitch = max(0.0, min(PITCH_MAX, pitch))

    drone.flight.send_pcmd(pitch, roll, yaw, throttle)
    L(_n[0], color, "pos", round(pos, 2), "head", round(head, 2), "spd", round(spd, 2),
      "tgt", round(target, 2), "wall", round(wall_dist, 1), "alt", round(alt, 2))

def update_slow():
    print("mode", S["mode"], "pos", round(S["pos"], 2), "head", round(S["head"], 2))

if __name__ == "__main__":
    drone.set_start_update(start, update, update_slow)
    drone.go()
