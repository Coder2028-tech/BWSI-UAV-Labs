"""
MIT BWSI Autonomous Drone Racing Course - UAV Neo
GNU General Public License v3.0

File Name: lab_d.py

Title: Lab D - Gate Courses

Author: Riya Laheja

Purpose: Create a queue-based controller that organizes UAV
flight instructions for the two gate courses.

Controls:
    A button = Run Gate Course 1
    B button = Run Gate Course 2
"""

########################################################################################
# Imports
########################################################################################

import os
import cv2 as cv
import numpy as np
import drone_core

########################################################################################
# Global variables
########################################################################################

drone = drone_core.create_drone()

queue = []

START_ALT = 20.0        

SAT_MIN, VAL_MIN = 140, 120
GATE_COLORS = (0, 4, 7)    
GATE_SIDE = 6.7             
FOCAL = 628.0               
THROUGH_DIST = 7.5     
                        
THROUGH_MAX = 6.0       
LAST_DIST = 7.0        
V_LAST = 3.0           
V_GO = 6.0             
V_ALIGN = 3.0           

G = {"on": False, "gates_left": 0, "gate": None, "close": False,
     "lost_t": 0.0, "through_t": 0.0, "gone_t": 0.0, "gone_d": 0.0, "bin": None,
     "back_yaw": None, "lift_t": 0.0, "lifted": False, "talt": None, "tbin": None,
     "brake_t": 0.0, "total": 1, "alt0": None, "used_takeoff": False, "log_t": 0.0}

os.makedirs("d_run", exist_ok=True)
D = {"t": 0.0, "n": 0}


########################################################################################
# Functions
########################################################################################

def start():

    global queue

    queue.clear()
    G["on"] = False
    G["brake_t"] = 0.0

    drone.flight.stop()

    print(
        ">> Lab D - Gate Courses Loaded\n"
        "\n"
        "Controls:\n"
        "    A button = Gate Course 1\n"
        "    B button = Gate Course 2\n"
    )


def update():

    global queue

    if drone.controller.was_pressed(drone.controller.Button.A):
        drive_course_one()
    if drone.controller.was_pressed(drone.controller.Button.B):
        drive_course_two()

    if len(queue) > 0:

        step = queue[0]
        throttle = step[4]
        counting = True
        fwd = step[1]

        if len(step) > 5:
            dt = drone.get_delta_time()
            alt = drone.physics.get_altitude()
            vy = float(drone.physics.get_linear_velocity()[1])
            ahead = alt + 0.7 * vy
            throttle = max(-0.8, min(0.9, 0.25 * (step[5] - ahead)))
            if step[1] == 0 and abs(step[5] - ahead) > 2.0:
                counting = False       

           
            G["lift_t"] += dt
            if not G["lifted"]:
                drone.flight.takeoff()
                G["lifted"] = True
                G["used_takeoff"] = True

           
            if alt > 10.0:
                fwd = 0.7

            G["log_t"] += dt
            if G["log_t"] >= 0.2:
                G["log_t"] = 0.0
                with open("d_run/climb.txt", "a") as f:
                    f.write("t %.1f alt %.1f vy %.1f throttle %.2f takeoff_used %s\n" % (
                        G["lift_t"], alt, vy, throttle, G["used_takeoff"]))

        drone.flight.send_pcmd(
            fwd,      
            step[2],  
            step[3],  
            throttle
        )

        if counting:
            step[0] -= drone.get_delta_time()

        if step[0] <= 0:
            queue.pop(0)

    elif G["on"]:
        seek_gate()
    elif G["brake_t"] > 0:
        G["brake_t"] -= drone.get_delta_time()
        if ground_speed() < 0.5:
            G["brake_t"] = 0.0
        drone.flight.send_pcmd(pitch_for(0.0, 0.8), 0.0, 0.0, 0.0)
    else:
        drone.flight.stop()


def update_slow():
    print("Queue:", len(queue), "| seeking:", G["on"], "| gates left:", G["gates_left"],
          "| gate:", G["gate"], "| alt: %.1f" % drone.physics.get_altitude())


########################################################################################
# Gate seeking (runs after the queued takeoff / climb)
########################################################################################

def color_bins(img):
    """Splits the vivid pixels of the picture into 12 color groups."""
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    vivid = (hsv[:, :, 1] >= SAT_MIN) & (hsv[:, :, 2] >= VAL_MIN)
    bins = ((hsv[:, :, 0].astype(np.int32) + 8) % 180) // 15
    return vivid, bins


def gate_from_mask(mask, w, h):
    """Box around one color's outline -> (ex, ey, width, cut) or None.
    cut is True when part of the gate is outside the picture (so it is near)."""
    if cv.countNonZero(mask) < 40:
        return None
    cnts, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    boxes = [cv.boundingRect(c) for c in cnts]
    boxes = [b for b in boxes if max(b[2], b[3]) >= 12]     
    if not boxes:
        return None

    has_upright = any(b[3] > b[2] for b in boxes)
    if not has_upright:
        bx0 = min(b[0] for b in boxes)
        bx1 = max(b[0] + b[2] for b in boxes)
        by0 = min(b[1] for b in boxes)
        by1 = max(b[1] + b[3] for b in boxes)
        full_width = bx0 <= 2 and bx1 >= w - 3
        at_edge = by1 <= 0.15 * h or by0 >= 0.85 * h
        if full_width or not at_edge:
            return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)

    cut_l, cut_r = x0 <= 2, x1 >= w - 3
    cut_t, cut_b = y0 <= 2, y1 >= h - 3
    side = max(x1 - x0, y1 - y0)
    if cut_l and not cut_r:
        x0 = x1 - side
    elif cut_r and not cut_l:
        x1 = x0 + side
    if cut_t and not cut_b:
        y0 = y1 - side
    elif cut_b and not cut_t:
        y1 = y0 + side

    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    cut = cut_l or cut_r or cut_t or cut_b
    return (cx - w / 2.0) / (w / 2.0), (cy - h / 2.0) / (h / 2.0), side / float(w), cut


def find_gate(img):
    """
    Finds the NEAREST gate. Returns (ex, ey, width, cut, color group) or None.
        ex, ey: where the CENTER of the opening is, -1..1 from the image center
                (ex > 0 = to the right, ey > 0 = below; can be beyond 1)
        width:  size of the opening as a fraction of the image width
        cut:    True when part of the gate is outside the picture
    A gate that is partly outside the picture is close, so it beats a small
    gate that fits in view.
    """
    h, w = img.shape[:2]
    vivid, bins = color_bins(img)
    best, best_score = None, 0.0
    for b in GATE_COLORS:
        mask = (vivid & (bins == b)).astype(np.uint8) * 255
        g = gate_from_mask(mask, w, h)
        if g is None:
            continue
        score = g[2] * 1.6 if g[3] else g[2]
        if score > best_score:
            best, best_score = g + (b,), score
    return best


def ground_speed():
    v = drone.physics.get_linear_velocity()
    return float(np.hypot(v[0], v[2]))


def pitch_for(target_speed, max_brake=0.3):
    """Pitch that holds a forward speed: pushes when slower, eases off (and
    brakes only gently) when faster."""
    return max(-max_brake, min(1.0, 0.4 * (target_speed - ground_speed())))


def throttle_for(target_alt):
    """Throttle that gets to an altitude fast and stops there: it aims where the
    drone will be in 0.7 s at its current climb speed, so it brakes in time."""
    alt = drone.physics.get_altitude()
    vy = float(drone.physics.get_linear_velocity()[1])
    return max(-0.8, min(0.9, 0.25 * (target_alt - (alt + 0.7 * vy))))


def record(img, note):
    D["t"] += drone.get_delta_time()
    if D["t"] < 0.5 or D["n"] >= 120:
        return
    D["t"] = 0.0
    D["n"] += 1
    cv.imwrite("d_run/c%03d.jpg" % D["n"], img, [cv.IMWRITE_JPEG_QUALITY, 95])
    with open("d_run/log.txt", "a") as f:
        f.write("%d alt %.1f yaw %.0f %s\n" % (D["n"], drone.physics.get_altitude(),
                                               float(drone.physics.get_attitude()[2]), note))


def seek_gate():

    dt = drone.get_delta_time()
    img = drone.camera.get_color_image()
    if img is None or img.size == 0:
        drone.flight.send_pcmd(0.0, 0.0, 0.0, 0.0)
        return

    yaw_now = float(drone.physics.get_attitude()[2])

    if G["through_t"] > 0:
        G["through_t"] += dt
        vivid, bins = color_bins(img)
        speed = ground_speed()
        if int(np.count_nonzero(vivid & (bins == G["bin"]))) >= 40:
            G["gone_d"] = 0.0
        else:
            G["gone_d"] += speed * dt         
        last = G["gates_left"] <= 1
        drone.flight.send_pcmd(pitch_for(V_LAST, 0.8) if last else pitch_for(V_GO), 0.0, 0.0, 0.0)
        record(img, "THROUGH gone %.1f m speed %.1f" % (G["gone_d"], speed))
        if G["gone_d"] >= (LAST_DIST if last else THROUGH_DIST) or G["through_t"] >= THROUGH_MAX:
            G["through_t"] = 0.0
            G["gates_left"] -= 1
            G["talt"] = None
            G["gate"] = None
            G["lost_t"] = 0.0
            G["back_yaw"] = (yaw_now + 180.0) % 360.0   
            print(">> Through a gate,", G["gates_left"], "left")
            if G["gates_left"] <= 0:
                G["on"] = False
                G["brake_t"] = 3.0          
        return

    g = find_gate(img)

    if g is not None and G["back_yaw"] is not None:
        diff = abs((yaw_now - G["back_yaw"] + 180.0) % 360.0 - 180.0)
        if diff < 70.0:
            g = None

    if g is not None:
        ex, ey, width, cut, cbin = g
        G["gate"] = True
        G["lost_t"] = 0.0
        h, w = img.shape[:2]
        alt = drone.physics.get_altitude()

        pitch_deg = float(drone.physics.get_attitude()[0])  
        ey_level = ey + (FOCAL / (h / 2.0)) * np.tan(np.radians(pitch_deg))
        meters_per_px = GATE_SIDE / max(1.0, width * w)
        gate_alt = alt - ey_level * (h / 2.0) * meters_per_px
        if width < 0.15:
            gate_alt = alt - 4.0 * max(-1.0, min(1.0, ey_level))
        gate_alt = max(alt - 10.0, min(alt + 10.0, gate_alt))
        gate_alt = max(3.0, min(27.0, gate_alt))        
        if G["talt"] is None or G["tbin"] != cbin:
            G["talt"] = gate_alt
            G["tbin"] = cbin
        else:
            G["talt"] = 0.8 * G["talt"] + 0.2 * gate_alt
        alt_err = G["talt"] - alt

        aimed = abs(ex) < 0.22 and abs(alt_err) < 1.0
        if width > 0.70 and aimed:
            G["through_t"] = 0.001
            G["gone_t"] = 0.0
            G["bin"] = cbin
            G["gone_d"] = 0.0
            drone.flight.send_pcmd(pitch_for(V_GO), 0.0, 0.0, 0.0)
            record(img, "COMMIT width %.2f color %d" % (width, cbin))
            return
        yaw = max(-0.4, min(0.4, 0.6 * ex))            
        throttle = throttle_for(G["talt"])             
        dist = FOCAL * GATE_SIDE / max(1.0, width * w)     
        if aimed:
            pitch = pitch_for(V_GO)                    
        elif abs(ex) < 0.30:
            time_needed = abs(alt_err) / 5.0 + 0.5
            pitch = pitch_for(max(0.0, min(V_GO, (dist - 2.0) / time_needed)))
        else:
            pitch = pitch_for(0.0)                 
        drone.flight.send_pcmd(pitch, 0.0, yaw, throttle)
        record(img, "GATE ex %.2f ey %.2f width %.2f cut %s color %d gate_alt %.1f tilt %.1f" % (
            ex, ey, width, cut, cbin, G["talt"], pitch_deg))
        return

    G["lost_t"] += dt
    if G["gate"] is not None and G["lost_t"] < 0.5:
        drone.flight.send_pcmd(0.05, 0.0, 0.0, 0.0)    
    elif ground_speed() > 1.0:
        drone.flight.send_pcmd(pitch_for(0.0, 0.8), 0.0, 0.0, 0.0)   
    elif G["lost_t"] < 20.0:
        drone.flight.send_pcmd(0.0, 0.0, 0.35, 0.0)    
    else:
        G["on"] = False
        drone.flight.stop()
    record(img, "NONE lost %.1f" % G["lost_t"])


########################################################################################
# Obstacle Course Functions
########################################################################################

def start_course(gates):

    global queue

    queue.clear()

    queue.append([0.05, 0.0, 0.0, 0.0, 0.0, START_ALT])  
    G["lift_t"] = 0.0
    G["lifted"] = False
    G["alt0"] = None
    G["used_takeoff"] = False
    G["log_t"] = 0.0
    with open("d_run/climb.txt", "a") as f:
        f.write("--- new course, %d gate(s)\n" % gates)

    G["on"] = True
    G["gates_left"] = gates
    G["total"] = gates
    G["gate"] = None
    G["close"] = False
    G["lost_t"] = 0.0
    G["through_t"] = 0.0
    G["back_yaw"] = None
    G["brake_t"] = 0.0
    G["talt"] = None
    G["tbin"] = None


def drive_course_one():
    start_course(1)


def drive_course_two():
    start_course(3)


########################################################################################
# DO NOT MODIFY: Register callbacks and begin execution
########################################################################################

if __name__ == "__main__":

    drone.set_start_update(start, update, update_slow)
    drone.go()
