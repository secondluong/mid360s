#!/usr/bin/env python3
"""Two runs of the same walk through replay-walk.sh, side by side.

    compare_walks.py plain.csv killed.csv [seconds between rows, default 5]

The first is the one to go by: the walk replayed with nothing done to it. For
every few seconds, where each run had the device, how far apart they are in
plan and in height, and the second run's speed. Then the places where the
second run stood still or jumped, and how many maps each drew.
No ROS needed.
"""
import bisect
import csv
import math
import sys


def load(path):
    return [(float(r[0]), float(r[1]), float(r[2]), float(r[3]), r[4]) for r in csv.reader(open(path))]


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    step = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
    ta, tb = [r[0] for r in a], [r[0] for r in b]
    print("    t   first: x      y      z    second: x      y      z   apart  height   m/s")
    t, prev, worst = 0.0, None, (0.0, 0.0)
    while t <= min(ta[-1], tb[-1]):
        ra = a[min(bisect.bisect_left(ta, t), len(a) - 1)]
        rb = b[min(bisect.bisect_left(tb, t), len(b) - 1)]
        apart = math.dist(ra[1:3], rb[1:3])
        speed = 0.0 if prev is None else math.dist(rb[1:4], prev[1:4]) / step
        print("%5.0f  %7.2f %6.2f %6.2f   %7.2f %6.2f %6.2f  %6.2f  %+6.2f  %5.2f"
              % (t, *ra[1:4], *rb[1:4], apart, rb[3] - ra[3], speed))
        worst = max(worst, (apart, t))
        prev = rb
        t += step
    for name, rows in (("first", a), ("second", b)):
        odd = [(x[0], y[0] - x[0], math.dist(x[1:4], y[1:4])) for x, y in zip(rows, rows[1:])
               if y[0] - x[0] > 0.5 or math.dist(x[1:4], y[1:4]) > 0.5]
        print("%s: %d map(s); no pose for over 0.5 s, or a step of over 0.5 m, at: %s"
              % (name, len({r[4] for r in rows}),
                 ", ".join("%.1f s (%.1f s, %.2f m)" % o for o in odd) or "nowhere"))
    print("furthest apart in plan: %.2f m, %.0f s in" % worst)


if __name__ == "__main__":
    main()
