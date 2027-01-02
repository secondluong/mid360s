#!/usr/bin/env python3
"""Put a recorded walk or ride (ELEVATOR_LOG_DIR) through the lift detector again.

    python3 scripts/replay_ride.py data/elevator-log/ride-*.csv [--car-max 3.5]

Prints what the detector decides now next to what it decided when recorded.
"""

import argparse

from elevator import RideDetector


def replay(path, car_max_m=3.5):
    """Returns (seconds recorded, events now, events then); an event is (t, kind, value)."""
    det = RideDetector(car_max_m=car_max_m)
    now, then, t = [], [], 0.0
    with open(path, errors="replace") as stream:
        for line in stream:
            fields = line.strip().split(",")
            if len(fields) < 2:
                continue
            kind = fields[0]
            try:
                t = float(fields[1])
                if kind == "i" and len(fields) == 8:
                    for ev in det.add_imu(t, float(fields[2]), float(fields[3]), float(fields[4]),
                                          float(fields[5]), float(fields[6]), float(fields[7])):
                        now.append((t,) + ev)
                elif kind == "o" and len(fields) >= 5:
                    det.add_pose(t, float(fields[2]), float(fields[3]), float(fields[4]))
                elif kind == "s" and len(fields) == 3:
                    det.add_scan(t, float(fields[2]))
                elif kind == "e" and len(fields) == 4:
                    then.append((t, fields[2], fields[3]))
            except ValueError:
                continue  # a line cut short when the power went
    return t, now, then


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--car-max", type=float, default=3.5, help="ELEVATOR_CAR_MAX_M")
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
