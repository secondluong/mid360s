#!/usr/bin/env python3
"""Make livox_ros_driver2 timestamps immune to wall-clock steps.

Without PTP/GPS sync the driver stamps every packet with the host wall clock
and paces frames with it too. The T6 has no RTC battery: it boots on the last
saved time and NTP steps it a minute or more later, sometimes never (no
network). A step under a running Point-LIO looks like a gap in the data and the
pose runs away. Stamps here come from the monotonic clock, anchored to wall
time once at start, so they never jump.
"""

import sys
from pathlib import Path

MARKER = "MONOTONIC_STAMPS"

STAMP_OLD = "  return std::chrono::high_resolution_clock::now().time_since_epoch().count();\n"
STAMP_NEW = (
    "  // " + MARKER + ": steady clock anchored to wall time once.\n"
    "  static const int64_t wall_minus_steady =\n"
    "      std::chrono::duration_cast<std::chrono::nanoseconds>(\n"
    "          std::chrono::system_clock::now().time_since_epoch()).count() -\n"
    "      std::chrono::duration_cast<std::chrono::nanoseconds>(\n"
    "          std::chrono::steady_clock::now().time_since_epoch()).count();\n"
    "  return std::chrono::duration_cast<std::chrono::nanoseconds>(\n"
    "             std::chrono::steady_clock::now().time_since_epoch()).count() +\n"
    "         wall_minus_steady;\n"
)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: patch-livox-driver.py LIVOX_ROS_DRIVER2_DIR", file=sys.stderr)
        return 2
    comm = Path(sys.argv[1]) / "src" / "comm"
    cpp, hdr = comm / "pub_handler.cpp", comm / "pub_handler.h"
    src = cpp.read_text(encoding="utf-8")
    if MARKER in src:
        print("already patched", cpp)
        return 0
    if STAMP_OLD not in src:
        print("unexpected pub_handler.cpp: timestamp line not found", file=sys.stderr)
        return 1
    src = src.replace(STAMP_OLD, STAMP_NEW, 1)
    src = src.replace(
        "auto now_time = std::chrono::high_resolution_clock::now();",
        "auto now_time = std::chrono::steady_clock::now();",
    )
    h = hdr.read_text(encoding="utf-8")
    h = h.replace(
        "using TimePoint = std::chrono::high_resolution_clock::time_point;",
        "using TimePoint = std::chrono::steady_clock::time_point;",
    )
    cpp.write_text(src, encoding="utf-8")
    hdr.write_text(h, encoding="utf-8")
    print("patched", cpp, "monotonic timestamps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
