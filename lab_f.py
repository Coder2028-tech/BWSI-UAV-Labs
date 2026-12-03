import time
import cv2 as cv
import numpy as np
import drone_core

drone = drone_core.create_drone()

import os
os.makedirs("f_frames", exist_ok=True)
_logf = open("linefollow_debug.log", "w", buffering=1)
def log(*a):
    print(*a, file=_logf)
_f = [0]

RED   = (((0, 80, 80), (10, 255, 255)), ((170, 80, 80), (179, 255, 255)))
GREEN = ((35, 60, 60), (85, 255, 255))
BLUE  = ((95, 200, 200), (125, 255, 255))
COLORS = (("RED", RED), ("GREEN", GREEN), ("BLUE", BLUE))

MIN_AREA = 150
MAX_AREA = 120000       
SWITCH_AREA = 500       

ALT_LOW, ALT_HIGH = 4.5, 5.5
DESCEND, ASCEND = 0.60, 0.50

KP_ROLL = 0.45
ROLL_MAX = 0.50
KP_YAW = 0.90
YAW_MAX = 0.60
FWD = 0.13
POS_DEAD = 0.05
HEAD_DEAD = 0.12
TRACK_WIN = 150
COAST_FRAMES = 15
V_FAST = 8.0 
V_CURVE = 5.0          
V_SLOW = 3.0           
KV = 0.50               
PITCH_MAX = 1.0       
BRAKE_MAX = 0.6         
WALL_MARGIN = 6.0      
WALL_DECEL = 3.0    
HOLD_SECONDS = 6.0     
BRAKE_FRAMES = 45      
BRAKE_PITCH = 0.60      
HOLD_ROW = 0.40         
STOP_ROW = 0.28         
                       
                       

S = {"alt_ok": False, "color": None, "track_x": 320,
     "pos": 0.0, "head": 0.0, "lost": 0,
     "done": {}, "odo": 0.0, "seen_far": False, "hold_t": None, "brake": 0, "spd": 0.0, "turn": None}

def mask_for(hsv, color):
    if isinstance(color[0][0], tuple):
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in color:
            m = cv.bitwise_or(m, cv.inRange(hsv, np.array(lo), np.array(hi)))
        return m
    return cv.inRange(hsv, np.array(color[0]), np.array(color[1]))

def line_x(one, r0, r1, center, w, fallback):
    col = one[r0:r1, :].sum(axis=0).astype(np.float64)
    lo, hi = max(0, center - TRACK_WIN), min(w, center + TRACK_WIN)
    seg = col[lo:hi]
    if seg.sum() > 0:
        return int((seg * np.arange(lo, hi)).sum() / seg.sum())
    if col.sum() > 0:
        return int((col * np.arange(w)).sum() / col.sum())
    return fallback

def line_angle(mask):
    ys, xs = np.nonzero(mask)
    if xs.size < 150:
        return None
    if xs.size > 3000:
        pick_i = np.linspace(0, xs.size - 1, 3000).astype(int)
        ys, xs = ys[pick_i], xs[pick_i]
    pts = np.stack([xs - xs.mean(), ys - ys.mean()]).astype(np.float64)
    w_, v_ = np.linalg.eigh(np.cov(pts))
    vx, vy = v_[:, int(np.argmax(w_))]
    return float(np.degrees(np.arctan2(abs(vx), abs(vy))))


def start():
    drone.flight.takeoff()
    print(">> Lab F line following started (RED > GREEN > BLUE)")

def update():
    img = drone.camera.get_downward_image()
    if img is None or img.size == 0:
        drone.flight.stop()
        return

    alt = drone.physics.get_altitude()
    throttle = -DESCEND if alt > ALT_HIGH else (ASCEND if alt < ALT_LOW else 0.0)
    if alt > 3.0:
        S["was_up"] = True
    if alt < 1.5 and S.get("was_up"):
        S["was_up"] = False
        S["trial"] = S.get("trial", 1) + 1
        S["hold_t"] = None
        S["turn"] = None
        S["color"] = None
        S["alt_ok"] = False
        S["jd"] = None
        S["ld"] = None
        S["multi"] = False
        S["straight"] = 0
        S["pitch"] = 0.0
        S["seen_far"] = False
        S["done"].clear()
        print(">> Trial", S["trial"])
    if not S["alt_ok"]:
        if alt >= 1.3:
            S["alt_ok"] = True
        else:
            drone.flight.send_pcmd(0.0, 0.0, 0.0, throttle)
            log("WAIT alt", round(alt, 2))
            return

    S["n"] = S.get("n", 0) + 1
    if S["n"] % 10 == 0 and S["n"] <= 6000:
        cv.imwrite("f_frames/%05d.jpg" % S["n"], cv.resize(img, (320, 240)))
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    cxi = w // 2

    present = {}
    ahead = {}
    close = {}
    top = {}
    masks = {}
    for name, color in COLORS:
        mask = mask_for(hsv, color)
        mask[int(h * 0.70):, :] = 0
        cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        big = []
        for c in cnts:
            a = cv.contourArea(c)
            if not (MIN_AREA <= a <= MAX_AREA):
                continue
            _, rad = cv.minEnclosingCircle(c)
            if rad > 0 and a / (3.1416 * rad * rad) > 0.55:
                continue
            big.append(c)
        if big:
            mask = np.zeros_like(mask)
            cv.drawContours(mask, big, -1, 255, -1)
            present[name] = big
            ahead[name] = int(cv.countNonZero(mask[:h // 2, :]))
            close[name] = int(cv.countNonZero(mask[int(h * 0.30):h // 2, :]))
            top[name] = int(cv.countNonZero(mask[:int(h * STOP_ROW), :]))
            masks[name] = mask

    if S["hold_t"] is not None:
        waited = time.time() - S["hold_t"]
        if any(v >= MIN_AREA for v in top.values()):
            S["top_n"] = S.get("top_n", 0) + 1
        else:
            S["top_n"] = 0
        if waited >= 2.0 and (alt < 3.0 or S["top_n"] >= 10):
            S["hold_t"] = None
            S["top_n"] = 0
            S["turn"] = None
            S["jd"] = None
            S["ld"] = None
            S["alt_ok"] = False
            S.pop("hold_err", None)
            S["color"] = None
            S["dbg"] = False
            S["straight"] = 0
            S["pitch"] = 0.0
            S["done"].clear()
            print(">> New line ahead, following again")
        else:
            v = drone.physics.get_linear_velocity()
            spd = float(np.hypot(v[0], v[2]))
            if S["brake"] > 0 and (spd < 0.4 or
                                   (S["brake"] < BRAKE_FRAMES - 3 and spd > S["spd"])):
                S["brake"] = 0
            S["spd"] = spd
            cmd_p = cmd_r = 0.0
            tip = -1.0
            if S["brake"] > 0:
                cmd_p = -BRAKE_PITCH
                S["brake"] -= 1
            else:
                m = masks.get(S.get("hold_color"))
                rows = np.where(m.any(axis=1))[0] if m is not None else np.array([])
                if rows.size and rows[0] > 2:
                    tip = rows[0] / float(h)
            drone.flight.send_pcmd(cmd_p, cmd_r, 0.0, throttle)
            _f[0] += 1
            log(_f[0], "HOLD", round(waited, 1), "tip", round(tip, 2), "spd", round(spd, 2),
                "pitch", round(cmd_p, 2), "alt", round(alt, 1))
            cv.imshow("Downward Line Tracker", img)
            cv.waitKey(1)
            return

    if S.get("turn"):
        T = S["turn"]
        full = mask_for(hsv, dict(COLORS)[S["color"]])
        fr0, fr1 = int(h * 0.08), int(h * 0.33)
        rows_in = np.where(full[fr0:fr1, cxi - 90:cxi + 90].any(axis=1))[0]
        ahead_ok = rows_in.size >= 0.6 * (fr1 - fr0)
        under_ok = cv.countNonZero(full[int(h * 0.40):int(h * 0.62), cxi - 70:cxi + 70]) >= MIN_AREA
        waited = time.time() - T["t"]
        ang_t = line_angle(full[:int(h * 0.70), :])
        lined_up = ang_t is not None and ang_t < 20.0 and ahead_ok and under_ok
        if lined_up or waited > 5.0:
            S["turn"] = None
            S["settle_t"] = time.time()
            S["pos"] = 0.0
            S["head"] = 0.0
            S["track_x"] = cxi
            S["straight"] = 0
            S["pitch"] = 0.0
            S["seen_far"] = bool(ahead_ok)
        else:
            v = drone.physics.get_linear_velocity()
            spd = float(np.hypot(v[0], v[2]))
            ysf, xsf = np.nonzero(full)
            if xsf.size < MIN_AREA:
                tp, tr, ty_yaw = 0.0, 0.0, -0.5 * T["side"]
            else:
                d2 = (xsf - cxi) ** 2 + (ysf - h / 2.0) ** 2
                over = int((d2 < (0.20 * h) ** 2).sum()) >= 120
                if not over:
                    k = np.argsort(d2)[:max(50, xsf.size // 10)]
                    tx, ty = float(xsf[k].mean()), float(ysf[k].mean())
                    tp = max(-0.3, min(0.3, -0.5 * (ty - h / 2.0) / (h / 2.0)))
                    tr = max(-0.3, min(0.3, 0.5 * (tx - cxi) / float(cxi)))
                    if spd > 2.0:
                        tp = min(tp, -0.2)
                    ty_yaw = 0.0
                else:
                    inner = d2 < (0.30 * h) ** 2
                    tx, ty = float(xsf[inner].mean()), float(ysf[inner].mean())
                    tp = max(-0.2, min(0.2, -0.35 * (ty - h / 2.0) / (h / 2.0)))
                    tr = max(-0.2, min(0.2, 0.35 * (tx - cxi) / float(cxi)))
                    ty_yaw = 0.0 if (ang_t is not None and ang_t < 12.0 and ahead_ok) else 0.55 * T["side"]
            drone.flight.send_pcmd(tp, tr, ty_yaw, throttle)
            _f[0] += 1
            log(_f[0], "TURN", S["color"], "side", T["side"], "t", round(waited, 1), "spd", round(spd, 2),
                "ahead", ahead_ok, "under", under_ok, "img", S.get("n", 0))
            cv.imshow("Downward Line Tracker", img)
            cv.waitKey(1)
            return

    order = [n for n, _ in COLORS]
    cur = S["color"]
    now_o = time.time()
    dt_o = min(0.2, now_o - S.get("t_odo", now_o))
    S["t_odo"] = now_o
    v_o = drone.physics.get_linear_velocity()
    S["odo"] += float(np.hypot(v_o[0], v_o[2])) * dt_o
    done = S["done"]
    for k in list(done):
        if S["odo"] - done[k] > 5.0:
            del done[k]

    if cur in present and S["seen_far"] and top.get(cur, 0) < MIN_AREA:
        m = masks[cur]
        cols = np.where(m.any(axis=0))[0]
        rows = np.where(m.any(axis=1))[0]
        if cols.size and rows.size and (cols[-1] - cols[0]) < 130:
            tip_r = int(rows[0])
            tip_c = int(np.where(m[tip_r])[0].mean())
            r0, r1 = max(0, tip_r - 70), min(h, tip_r + 25)
            c0, c1 = max(0, tip_c - 130), min(w, tip_c + 130)
            joined = any(cv.countNonZero(masks[n][r0:r1, c0:c1]) >= MIN_AREA
                         for n in masks if n != cur)
            if not S.get("dbg"):
                S["dbg"] = True
                cv.imwrite("end_debug.png", img)
                log("ENDCHECK tip", tip_r, tip_c, "joined", joined, "present", list(present))
            S["tip_n"] = S.get("tip_n", 0) + 1 if not joined else 0
            if not joined and S["tip_n"] >= 3:
                S["tip_n"] = 0
                S["hold_t"] = time.time()
                S["brake"] = BRAKE_FRAMES
                S["hold_color"] = cur
                done.clear()
                print(">> End of line ahead: stopping and holding for %.0f s" % HOLD_SECONDS)
                drone.flight.send_pcmd(-BRAKE_PITCH, 0.0, 0.0, throttle)
                return

    ended = cur not in present
    if cur is not None and (ended or (S["seen_far"] and ahead.get(cur, 0) < MIN_AREA)):
        full_cur = mask_for(hsv, dict(COLORS)[cur])
        rest = full_cur[int(h * 0.42):, :]
        cols_r = np.where(rest.any(axis=0))[0]
        if cols_r.size == 0:
            ended = True
        else:
            narrow = (cols_r[-1] - cols_r[0]) < 130
            centered = abs(float(cols_r.mean()) - cxi) < 110
            ended = narrow and centered
            if not ended and cur not in present:
                S["turn"] = {"side": 1.0 if float(cols_r.mean()) > cxi else -1.0, "t": time.time()}
                print(">> Turning back onto", cur)
                drone.flight.send_pcmd(0.0, 0.0, 0.0, throttle)
                return

    if not ended:
        for n in order[:order.index(cur)]:
            if n not in done and close.get(n, 0) >= SWITCH_AREA:
                cur = n
                break
    else:
        if cur is not None:
            done[cur] = S["odo"]

        def pick(pool):
            for zone in (close, ahead):
                c = next((n for n in pool if zone.get(n, 0) >= MIN_AREA), None)
                if c is not None:
                    return c
            return next((n for n in pool if n in present), None)

        new = pick([n for n in order if n not in done])
        if new is None:
            new = pick([n for n in order if n != cur])
            if new is not None:
                done.pop(new, None)
        if new is None and cur in present:
            stub = mask_for(hsv, dict(COLORS)[cur])[h // 2:int(h * 0.70), :]
            cols = np.where(stub.any(axis=0))[0]
            if S["seen_far"] and cols.size and (cols[-1] - cols[0]) < 130:
                S["hold_t"] = time.time()
                S["brake"] = BRAKE_FRAMES
                S["hold_color"] = cur
                done.clear()
                print(">> End of line: holding for %.0f s" % HOLD_SECONDS)
                drone.flight.send_pcmd(-BRAKE_PITCH, 0.0, 0.0, throttle)
                return
            new = cur
            done.pop(cur, None)
        if new is None:
            done.clear()
            new = pick(order)
        cur = new

    if cur is None:
        S["color"] = None
        S["lost"] += 1
        if S["lost"] > COAST_FRAMES:
            S["done"].clear()
        drone.flight.send_pcmd(FWD if S["lost"] <= COAST_FRAMES else 0.0,
                               0.0, 0.0, throttle)
        _f[0] += 1
        log(_f[0], "NOLINE", S["lost"])
        cv.imshow("Downward Line Tracker", img)
        cv.waitKey(1)
        return
    S["lost"] = 0

    if cur != S["color"]:
        prev = S["color"]
        S["color"] = cur
        S["track_x"] = cxi
        S["seen_far"] = False
        S["jd"] = None
        S["ld"] = None
        S["switch_t"] = time.time()
        print(">> Following:", cur)
        m = masks[cur]
        ang = line_angle(m)
        ys_m, xs_m = np.nonzero(m)
        if prev is not None and ang is not None and ang > 50.0:
            fwd_part = xs_m[ys_m < h * 0.5]
            off = float((fwd_part if fwd_part.size >= 50 else xs_m).mean()) - cxi
            if abs(off) > 25:
                S["turn"] = {"side": 1.0 if off > 0 else -1.0, "t": time.time()}
                print(">> Turning onto", cur, "(right)" if off > 0 else "(left)")

    def bcx(c):
        m = cv.moments(c)
        return int(m["m10"] / m["m00"]) if m["m00"] else cxi
    cnt = min(present[cur], key=lambda c: abs(bcx(c) - S["track_x"]))

    one = np.zeros((h, w), np.uint8)
    cv.drawContours(one, [cnt], -1, 255, -1)

    near_x = line_x(one, int(h * 0.45), int(h * 0.70), S["track_x"], w, cxi)
    far_x = line_x(one, int(h * 0.08), int(h * 0.33), near_x, w, near_x)
    S["track_x"] = near_x
    if cv.countNonZero(one[int(h * 0.08):int(h * 0.33), :]) > 0:
        S["seen_far"] = True

    pos = (near_x - cxi) / float(cxi)
    head = (far_x - cxi) / float(cxi)
    S["pos"] = 0.5 * pos + 0.5 * S["pos"]
    S["head"] = 0.4 * head + 0.6 * S["head"]
    pos, head = S["pos"], S["head"]

    v = drone.physics.get_linear_velocity()
    spd = float(np.hypot(v[0], v[2]))
    dpos = pos - S.get("prev_pos", pos)
    S["prev_pos"] = pos
    dhead = head - S.get("prev_head", head)
    S["prev_head"] = head
    roll = 0.0 if abs(pos) < POS_DEAD else KP_ROLL * pos + 2.0 * dpos
    roll = max(-ROLL_MAX, min(ROLL_MAX, roll))
    yaw = KP_YAW * head / (1.0 + spd / 3.0) + 1.5 * dhead
    if abs(head) < 0.05:
        yaw = 0.0
    yaw = max(-YAW_MAX, min(YAW_MAX, yaw))

    ah = abs(head)
    open_road = cv.countNonZero(one[:int(h * 0.06), :]) > 0
    higher = order[:order.index(cur)]
    c0, c1 = max(0, near_x - 160), min(w, near_x + 160)
    junction = False
    for n in higher:
        if n not in masks or n in done:
            continue
        part = masks[n][:h // 2, :]
        if cv.countNonZero(part[:, c0:c1]) < MIN_AREA:
            continue
        cols_n = np.where(part.any(axis=0))[0]
        inline = (cols_n[-1] - cols_n[0]) < 140 and abs(float(cols_n.mean()) - near_x) < 70
        if not inline:
            junction = True
    if open_road and ah < 0.10 and abs(pos) < 0.15:
        S["straight"] = S.get("straight", 0) + 1
    else:
        S["straight"] = 0
    base = V_FAST if S["straight"] >= 4 else V_CURVE
    tip_slow = False
    rows_one = np.where(one.any(axis=1))[0]
    if rows_one.size and rows_one[0] > 0.20 * h:
        tip_row = int(rows_one[0])
        a0, a1 = max(0, near_x - 70), min(w, near_x + 70)
        continues = any(cv.countNonZero(masks[n][:tip_row, a0:a1]) >= MIN_AREA
                        for n in masks if n in higher)
        if not continues:
            base = min(base, V_SLOW + 0.5)
            tip_slow = True
    if ah < 0.15:
        target = base
    elif ah < 0.40:
        target = base + (V_CURVE - base) * (ah - 0.15) / 0.25
    elif ah < 0.70:
        target = V_CURVE * (0.70 - ah) / 0.30
    else:
        target = 0.0
    target *= max(0.75, 1.0 - 0.6 * abs(pos))
    now = time.time()
    dt_look = min(0.2, now - S.get("t_look", now))
    S["t_look"] = now
    jd = S.get("jd")
    if jd is not None:
        jd -= spd * dt_look
    fimg = drone.camera.get_color_image()
    if fimg is not None and fimg.size:
        fhsv = cv.cvtColor(fimg, cv.COLOR_BGR2HSV)
        lowest = -1
        for name, c in COLORS:
            if name not in higher:
                continue
            fm = mask_for(fhsv, c)
            fm[:fimg.shape[0] // 2 + 6, :] = 0
            if cv.countNonZero(fm) >= 300:
                cols_f = np.where(fm.any(axis=0))[0]
                if (cols_f[-1] - cols_f[0]) < 140:
                    continue
                rows_f = np.where(fm.sum(axis=1) >= 255 * 6)[0]
                if rows_f.size:
                    lowest = max(lowest, int(rows_f[-1]))
        if lowest > 0:
            lean = np.radians(float(drone.physics.get_attitude()[0]))
            down = lean + np.arctan((lowest - fimg.shape[0] / 2.0) / 628.0)
            if down > 0.02:
                jd = alt / np.tan(down)
    if jd is not None and jd < -6.0:
        jd = None
    S["jd"] = jd

    ld = S.get("ld")
    if ld is not None:
        ld -= spd * dt_look
    if fimg is not None and fimg.size:
        fh_, fw_ = fimg.shape[:2]
        own = mask_for(fhsv, dict(COLORS)[cur])
        own[:fh_ // 2 + 4, :] = 0
        bottom = own[fh_ - 40:, :]
        bcols = np.where(bottom.any(axis=0))[0]
        bcols = bcols[np.abs(bcols - fw_ / 2.0) < 200]
        if bcols.size >= 6:
            cxs = float(bcols.mean())
            r_top = fh_ - 1
            for r in range(fh_ - 1, fh_ // 2 + 4, -3):
                lo, hi = int(max(0, cxs - 40)), int(min(fw_, cxs + 40))
                xs_r = np.where(own[r, lo:hi] > 0)[0]
                if xs_r.size == 0:
                    if r_top - r > 9:
                        break
                    continue
                cxs = lo + float(xs_r.mean())
                r_top = r
            if r_top <= fh_ // 2 + 12:
                ld = None
            else:
                band = own[max(0, r_top - 8):r_top + 8, :]
                wcols = np.where(band.any(axis=0))[0]
                corner = wcols.size > 0 and (wcols[-1] - wcols[0]) > 150
                goes_on = False
                if not corner:
                    lo, hi = int(max(0, cxs - 40)), int(min(fw_, cxs + 40))
                    above = slice(max(fh_ // 2 + 4, r_top - 30), max(fh_ // 2 + 5, r_top - 3))
                    for name, c in COLORS:
                        if name != cur and cv.countNonZero(mask_for(fhsv[above, lo:hi], c)) >= 12:
                            goes_on = True
                if goes_on:
                    ld = None
                else:
                    lean = np.radians(float(drone.physics.get_attitude()[0]))
                    down = lean + np.arctan((r_top - fh_ / 2.0) / 628.0)
                    if down > 0.02:
                        ld = alt / np.tan(down)
    if ld is not None and ld < -4.0:
        ld = None
    S["ld"] = ld

    near_corner = False
    if ld is not None:
        v_l = (V_CURVE ** 2 + 2.0 * 3.0 * max(0.0, ld - 3.0)) ** 0.5
        if v_l < target:
            target = v_l
            near_corner = True

    if time.time() - S.get("settle_t", 0.0) < 0.8:
        target = min(target, V_SLOW)
    if time.time() - S.get("switch_t", 0.0) < 0.9:
        target = min(target, 4.0)
    if len(present) > 1:
        S["multi"] = True
    if S.get("trial", 1) == 5:
        target = min(target, 5.6)
    elif S.get("trial", 1) >= 4 or S.get("multi"):
        target = min(target, 4.5)

    near_junction = False
    if jd is not None:
        v_j = (V_SLOW ** 2 + 2.0 * 3.0 * max(0.0, jd - 2.5)) ** 0.5
        if v_j < target:
            target = v_j
            near_junction = True
    if junction:
        target = min(target, V_SLOW)
    brake_lim = 0.0 if ah < 0.40 else BRAKE_MAX
    if junction or near_junction or near_corner or tip_slow:
        brake_lim = BRAKE_MAX

    wall = 120.0
    dimg = drone.camera.get_depth_image()
    if dimg is not None and dimg.size:
        patch = dimg[140:240, 270:370]
        valid = patch[patch > 1.0]
        if valid.size > patch.size // 2:
            wall = float(np.median(valid)) / 10.0
    v_wall = max(V_SLOW, (2.0 * WALL_DECEL * max(0.0, wall - WALL_MARGIN)) ** 0.5)
    if v_wall < target:
        target = v_wall
        brake_lim = BRAKE_MAX

    v = drone.physics.get_linear_velocity()
    spd = float(np.hypot(v[0], v[2]))
    pitch = KV * (target - spd)
    pitch = max(-brake_lim, min(PITCH_MAX, pitch))
    prev = S.get("pitch", 0.0)
    if brake_lim < BRAKE_MAX:
        pitch = max(prev - 0.06, min(prev + 0.12, pitch))
    S["pitch"] = pitch
    if target == 0.0 and spd < 0.3:
        pitch = 0.0

    drone.flight.send_pcmd(pitch, roll, yaw, throttle)

    _f[0] += 1
    log(_f[0], cur, "near", near_x, "far", far_x, "pos", round(pos, 3),
        "head", round(head, 3), "roll", round(roll, 3), "yaw", round(yaw, 3),
        "pitch", round(pitch, 3), "spd", round(spd, 2), "tgt", round(target, 2), "wall", round(wall, 1), "img", S["n"], "jd", -99 if S.get("jd") is None else round(float(S["jd"]), 1),
        "ld", -99 if S.get("ld") is None else round(float(S["ld"]), 1))

    cv.circle(img, (near_x, h // 2), 6, (0, 255, 0), -1)
    cv.imshow("Downward Line Tracker", img)
    cv.waitKey(1)

def update_slow():
    pass

if __name__ == "__main__":
    drone.set_start_update(start, update, update_slow)
    drone.go()
