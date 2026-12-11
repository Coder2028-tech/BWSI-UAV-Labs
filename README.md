# UAV Neo Labs

MIT BWSI Autonomous Drone Racing Course (UAV Neo), Fall 2026. Riya Laheja.
Labs D to F and the Mini Grand Prix.

## Files

| File | What it does |
|---|---|
| `lab_d.py` | Gate courses. Finds colored gates and flies through them using a queue of instructions. |
| `lab_e.py` | Stoplight routing. Turns at colored lights following a scripted sequence, using compass headings. |
| `lab_f.py` | Line following across red, green and blue lines, with braking and wall slowdown. |
| `Team2_UAV_MiniGrandPrix.py` | Competition entry. Follows the blue line, waits at yellow gate walls, pushes through. |

## Running

```bash
cd ~/Downloads/uav-neo-installer
source drone-venv/bin/activate
# start UAVNeo-Simulator first
python drone-student/labs/Team2_UAV_MiniGrandPrix.py
```

Each file defines `start()`, `update()` and `update_slow()`, then calls
`drone.set_start_update(...)` and `drone.go()`. `update()` runs every frame at
roughly 15 to 30 fps.

## API used

```python
drone.flight.takeoff()
drone.flight.send_pcmd(pitch, roll, yaw, throttle)   # each about -1 to 1
drone.flight.stop()

drone.camera.get_downward_image()    # line following
drone.camera.get_color_image()       # walls and lights
drone.camera.get_depth_image()       # value / 10 = meters

drone.physics.get_altitude()
drone.physics.get_linear_velocity()  # (right, up, forward)
drone.physics.get_attitude()         # (pitch, roll, yaw) degrees, yaw 0-360 from north
```

`drone.physics.get_position()` crashes the run with a `struct.error`. Do not use it.

## Mini Grand Prix

Scoring: 10 points through the gate, 15 for the finish line, 120 second limit.

1. Climb to 5 m, then start following.
2. Mask blue in the downward camera. Two bands give lateral offset (near) and
   heading (far). Roll corrects offset, yaw corrects heading.
3. At a yellow wall, hover and wait, then drive straight for 30 frames to clear
   the gate with steering switched off.
4. Slow down near walls, stop at 2.2 m.

Main constants: `ALT_TARGET 5.0`, `V_STRAIGHT 7.5`, `V_CURVE 4.0`,
`YELLOW_STOP_DIST 4.5`, `PUSH_FRAMES 30`, `WALL_STOP 2.2`.

## Simulator notes

- **Depth goes blind at point blank range.** Against a yellow wall it returns
  nothing and `wall` falls back to 99.0, so `wall < X` stops silently fail. Pair
  every distance check with a coverage fallback.
- **No reverse thrust.** Pitch is clamped at 0, so the drone only slows by
  coasting. Set distance thresholds assuming it keeps gliding.
- **Zero yaw does not stop rotation.** To fly straight you have to hold a heading:
  `err = (target - current + 540) % 360 - 180`, then steer on `err`.
- **Green and blue hues overlap.** Measured here: orange 20, yellow 32, green 64,
  blue 105 to 108. A blue range starting at 85 will catch green.

## Debugging

`Team2_UAV_MiniGrandPrix.py` writes one line per frame to `grand_prix_debug.log`
(overwritten each run):

```
<frame> BLUE pos <-1..1> head <-1..1> spd tgt wall alt y
<frame> YWAIT y <0..1> wall <m>
<frame> PUSH wall <m>
<frame> NOLINE <count>
```

`wall 99.0` before a crash means depth returned nothing. `NOLINE` past about 30
means the line is really gone.

The `*.bak` files are incremental backups from tuning. `gp_frames/` and `d_scan/`
hold saved camera frames used for HSV calibration.
