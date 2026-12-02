#!/usr/bin/env python3
"""Put a recorded walk or ride (ELEVATOR_LOG_DIR) through the lift detector again.

    python3 scripts/replay_ride.py data/elevator-log/ride-*.csv [--car-max 2.5]

Prints what the detector decides now next to what it decided when recorded.
"""

import argparse

from elevator import RideDetector


def replay(path, car_max_m=2.5):
    """Returns (seconds recorded, events now, events then); an event is (t, kind, value)."""
    det = RideDetector(car_max_m=car_max_m)
    now, then, t = [], [], 0.0
    for line in open(path, errors="replace"):
        kind, _, rest = line.strip().partition(",")
        f = rest.split(",")
        try:
            t = float(f[0])
            if kind == "i" and len(f) == 7:
                for ev in det.add_imu(t, *map(float, f[1:])):
                    now.append((t,) + ev)
            elif kind == "o" and len(f) >= 4:
                det.add_pose(t, float(f[1]), float(f[2]), float(f[3]))
            elif kind == "s" and len(f) == 2:
                det.add_scan(t, float(f[1]))
            elif kind == "e" and len(f) == 3:
                then.append((t, f[1], f[2]))
        except ValueError:
            continue  # a line cut short when the power went
    return t, now, then


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--car-max", type=float, default=2.5, help="ELEVATOR_CAR_MAX_M")
    args = ap.parse_args()
    for path in args.files:
        seconds, now, then = replay(path, args.car_max)
        print("%s  (%.0f s)" % (path, seconds))
        for label, events in (("now ", now), ("then", then)):
            for t, kind, val in events:
                print("  %s %7.1fs  %-6s %s" % (label, t, kind, val if isinstance(val, str) else "%.2f" % val))
            if not events:
                print("  %s nothing" % label)


if __name__ == "__main__":
    main()
