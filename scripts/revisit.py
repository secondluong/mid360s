"""Same-instance loop closure. No ROS, no search against the live floor.

The newest observations must never vote for their own registration. Store
small immutable submaps and snapshot only an older pass through the area.
"""

import math
from collections import deque
from typing import NamedTuple

import numpy as np


class Frame(NamedTuple):
    t: float
    pos: tuple
    walls: np.ndarray     # xy in map coordinates, in a narrow band above the lidar
    top: np.ndarray       # overhead xyz


class Loop(NamedTuple):
    ref: float
    t: float
    pivot: tuple
    yaw: float
    delta: tuple
    before: float
    after: float

    def apply(self, xyz, fraction=1.):
        """Rigid correction about the observed pivot, also for later scans."""
        c, s = math.cos(self.yaw*fraction), math.sin(self.yaw*fraction)
        r = np.array(((c, s, 0.), (-s, c, 0.), (0., 0., 1.)))
        return (np.asarray(xyz)-self.pivot) @ r + self.pivot + np.asarray(self.delta)*fraction


def _limited(points, size):
    if len(points) <= size:
        return points
    return points[np.linspace(0, len(points)-1, size, dtype=int)]


def _combine(frames):
    return Frame(frames[-1].t, tuple(np.median([f.pos for f in frames], axis=0)),
                 np.concatenate([f.walls for f in frames]), np.concatenate([f.top for f in frames]))


class History:
    """One second per submap. Keep at most ~27 MiB of keyframe coordinates."""

    def __init__(self):
        self.keys = deque(maxlen=512)
        self.recent = deque(maxlen=10)
        self.scans = []
        self.last = None
        self.due = -math.inf
        self.hold_until = self.next_hold = -math.inf
        self.buffer = deque(maxlen=90)
        self.move = None

    def interrupt(self):
        self.scans.clear()
        self.recent.clear()
        self.last = None
        self.hold_until = -math.inf

    def placed(self, t, loop):
        # Do not promote the (still offset) approach as reference geometry.
        while self.keys and self.keys[-1].t > t-30.:
            self.keys.pop()
        self.interrupt()
        self.due = t+30.
        if self.buffer:
            self.move = loop

    def defer(self, stamp, xyz):
        """Delay only a possible return, never the whole walk. Sample at 5 Hz."""
        if stamp >= self.hold_until:
            return False
        if xyz is not None:
            self.buffer.append(_limited(np.asarray(xyz, np.float32), 1600).copy())
        return True

    def release(self):
        data = self.move, list(self.buffer)
        self.buffer.clear()
        self.move = None
        return data

    def add(self, t, pos, xyz):
        """Feed ~5 Hz registered scans. Return a bounded search job or None."""
        if self.last is not None:
            dt = t-self.last
            if dt <= 0:
                return
            if dt > .6:
                self.interrupt()
        self.last = t
        xyz = np.asarray(xyz, np.float32)
        relative = xyz - np.asarray(pos, np.float32)
        inside = np.einsum("ij,ij->i", relative, relative) < 12.**2
        z = relative[:, 2]
        walls = xyz[inside & (z > .2) & (z < .85), :2]
        top = xyz[inside & (z > .8)]
        self.scans.append(Frame(t, tuple(pos), _limited(walls, 800), _limited(top, 1400)))
        if t-self.scans[0].t < .8-1e-5 and len(self.scans) < 12:
            return
        frames, self.scans = self.scans, []
        if len(frames) < 3 or t-frames[0].t < .65:
            self.recent.clear()
            return
        f = _combine(frames)
        self.recent.append(f)
        while self.keys and t-self.keys[0].t > 1800.:
            self.keys.popleft()
        if (len(f.walls) >= 60 and len(f.top) >= 100 and
                (not self.keys or math.dist(f.pos, self.keys[-1].pos) >= 1.2)):
            self.keys.append(Frame(t, f.pos, _limited(f.walls, 2048), _limited(f.top, 3072)))
        if not self.keys or t-self.keys[0].t < 75.:
            return
        if t >= max(self.next_hold, self.due) and not self.buffer:
            # Start before the ten-second query is ready. Do not withhold
            # new areas merely because the route crosses a previous path.
            close = [k for k in self.keys if t-k.t >= 75. and abs(k.pos[2]-f.pos[2]) < 2.5
                     and math.dist(k.pos[:2], f.pos[:2]) < 9.]
            if (len(close) >= 5 and len(f.top) >= 300 and len(f.walls) >= 100
                    and any(k.t > close[0].t and math.dist(k.pos[:2], f.pos[:2]) > 20. for k in self.keys)):
                self.hold_until = t+16.
                self.next_hold = t+60.
        if len(self.recent) < 10 or t < self.due:
            return
        recent = list(self.recent)
        zs = [r.pos[2] for r in recent]
        if not 8. <= t-recent[0].t <= 12. or max(zs)-min(zs) > .55:
            return
        a, b = recent[2].pos, recent[7].pos
        if math.dist(a[:2], b[:2]) < 2.:
            return
        past = [k for k in self.keys if t-k.t >= 75. and math.dist(k.pos[:2], b[:2]) < 14.]
        near = [k for k in past if abs(k.pos[2]-b[2]) < 2.5]
        if len(near) < 5:
            return
        # Use the first pass, not a mixture of old and already drifting
        # returns. Do not choose between two plausible storeys here.
        seed = near[0]
        reference = [k for k in near if k.t-seed.t < 65. and abs(k.pos[2]-seed.pos[2]) < .55]
        if len(reference) < 5 or sum(abs(k.pos[2]-seed.pos[2]) >= 2. for k in near) >= 4:
            return
        if not any(k.t > reference[-1].t and math.dist(k.pos[:2], b[:2]) > 20. for k in self.keys):
            return
        self.due = t+4.
        return reference, recent[:5], recent[5:]


class Transition:
    """Apply one accepted transform in bounded increments in sensor time."""

    def __init__(self, loop, stamp):
        self.loop = loop
        self.last = stamp
        self.progress = 0.

    def step(self, stamp, here):
        dt = stamp-self.last
        if not 0 < dt < .6:
            return None
        self.last = stamp
        loop = self.loop
        pivot = np.asarray(loop.pivot) + np.asarray(loop.delta)*self.progress
        # Bound the displacement of the wearer, including the yaw lever arm.
        travel = math.hypot(*loop.delta) + abs(loop.yaw)*math.dist(pivot[:2], here[:2])
        amount = min(1.-self.progress, min(.10, dt*.65)/max(.01, travel),
                     math.radians(min(.2, dt*1.5))/max(1e-6, abs(loop.yaw)))
        self.progress += amount
        return loop.yaw*amount, tuple(pivot), tuple(d*amount for d in loop.delta)
