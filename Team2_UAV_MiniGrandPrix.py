import cv2 as cv
import numpy as np
import drone_core

drone = drone_core.create_drone()

ALT_TARGET = 5.0
KALT = 0.25
KALT_D = 0.18
THROTTLE_MAX = 0.50
CRUISE_READY = 3.5

BLUE = ((90, 80, 80), (130, 255, 255))
MIN_AREA = 150

YELLOW = ((22, 70, 120), (45, 255, 255))
YELLOW_PRESENT = 0.25
YELLOW_STOP_DIST = 4.5
PUSH_FRAMES = 30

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
WALL_STOP = 2.2
KV = 0.50
PITCH_MAX = 1.0

S = {"mode": "CLIMB", "prev_pos": 0.0, "prev_head": 0.0,
     "lost": 0, "ywait": False, "push": 0, "cruised": False}

_n = [0]
_dbg = open("grand_prix_debug.log", "w", buffering=1)


def L(*a):
    print(*a, file=_dbg)


def band_center(mask, row_lo, row_hi, width):
    band = mask[row_lo:row_hi, :]
    cols = band.sum(axis=0).astype(np.float64)
    if cols.sum() < MIN_AREA * 255:
        return None
    return float((cols * np.arange(width)).sum() / cols.sum())


def start():
    drone.flight.takeoff()


def update():
    img = drone.camera.get_downward_image()
    if img is None or img.size == 0:
        drone.flight.stop()
        return

    h, w = img.shape[:2]
    cx = w / 2.0
    alt = drone.physics.get_altitude()
    vz = drone.physics.get_linear_velocity()[1]
    throttle = KALT * (ALT_TARGET - alt) - KALT_D * vz
    throttle = max(-THROTTLE_MAX, min(THROTTLE_MAX, throttle))

    if alt > 4.0:
        S["cruised"] = True
    if alt < 1.5 and S["cruised"]:
        S["cruised"] = False
        S["ywait"] = False
        S["push"] = 0
        S["lost"] = 0
        S["mode"] = "CLIMB"

    if S["mode"] == "CLIMB":
        if alt >= CRUISE_READY:
            S["mode"] = "FOLLOW"
        else:
            drone.flight.send_pcmd(0.0, 0.0, 0.0, throttle)
            return

    _n[0] += 1

    wall = 99.0
    depth = drone.camera.get_depth_image()
    if depth is not None and depth.size:
        dh, dw = depth.shape[:2]
        ahead = depth[int(dh * 0.10):int(dh * 0.75), int(dw * 0.35):int(dw * 0.65)]
        valid = ahead[ahead > 0]
        if valid.size:
            wall = float(np.percentile(valid, 15)) / 10.0

    yfrac = 0.0
    fwd = drone.camera.get_color_image()
    if fwd is not None and fwd.size:
        fhsv = cv.cvtColor(fwd, cv.COLOR_BGR2HSV)
        ymask = cv.inRange(fhsv, np.array(YELLOW[0]), np.array(YELLOW[1]))
        yfrac = cv.countNonZero(ymask) / float(fwd.shape[0] * fwd.shape[1])
        if yfrac > YELLOW_PRESENT and (wall < YELLOW_STOP_DIST or yfrac > 0.70):
            S["ywait"] = True
            drone.flight.send_pcmd(0.0, 0.0, 0.0, throttle)
            L(_n[0], "YWAIT", "y", round(yfrac, 2), "wall", round(wall, 1))
            return

    if S["ywait"]:
        S["ywait"] = False
        S["push"] = _n[0] + PUSH_FRAMES

    if _n[0] < S["push"] and wall > 1.6:
        v = drone.physics.get_linear_velocity()
        spd = float(np.hypot(v[0], v[2]))
        pitch = max(0.0, min(PITCH_MAX, KV * (7.5 - spd)))
        drone.flight.send_pcmd(pitch, 0.0, 0.0, throttle)
        L(_n[0], "PUSH", "wall", round(wall, 1))
        return

    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    bottom = int(h * 0.70)
    mask = cv.inRange(hsv, np.array(BLUE[0]), np.array(BLUE[1]))
    mask[bottom:, :] = 0

    near = band_center(mask, int(h * 0.45), bottom, w)
    far = band_center(mask, int(h * 0.08), int(h * 0.33), w)

    if near is None and far is None:
        S["lost"] += 1
        drone.flight.send_pcmd(0.12, 0.0, 0.0, throttle)
        L(_n[0], "NOLINE", S["lost"])
        return
    S["lost"] = 0

    near_x = near if near is not None else cx
    far_x = far if far is not None else near_x
    pos = (near_x - cx) / cx
    head = (far_x - cx) / cx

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
    if yfrac > 0.08 and wall < 12.0:
        target = min(target, 3.0)
    if wall < WALL_STOP:
        target = 0.0
    elif wall < WALL_MARGIN:
        target = min(target, 2.5)

    pitch = max(0.0, min(PITCH_MAX, KV * (target - spd)))
    drone.flight.send_pcmd(pitch, roll, yaw, throttle)
    L(_n[0], "BLUE", "pos", round(pos, 2), "head", round(head, 2),
      "spd", round(spd, 2), "tgt", round(target, 2),
      "wall", round(wall, 1), "alt", round(alt, 2), "y", round(yfrac, 2))


def update_slow():
    pass


if __name__ == "__main__":
    drone.set_start_update(start, update, update_slow)
    drone.go()
