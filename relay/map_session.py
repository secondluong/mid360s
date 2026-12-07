"""The name of the map the relay is sending.

Point-LIO anchors its world frame wherever the device sat when it started, so
a restart that nothing carries over (scripts/map_frame.py does, when it can)
re-bases the map. The session string names the world frame: MyView clears
what it has drawn when the string changes, which in the middle of a search is
the last thing wanted. So it changes only when the frame did.

The relay itself restarting is not that. It is restarted whenever the uplink
moves between WiFi and 4G or the settings page is saved, with Point-LIO
running on untouched. What the relay knew is kept on disk and picked up
again, as long as roscore is still the one it was written under: a new
roscore is a new container start, and that does start a new map.

No ROS, so it can be tested anywhere.
"""

import threading
import time
from typing import Callable, Optional

SAVE_EVERY_S = 10.0


class MapSession:
    def __init__(self, device_id: str, run_id: str = "",
                 load: Optional[Callable[[], dict]] = None,
                 save: Optional[Callable[[dict], None]] = None,
                 clock: Callable[[], float] = time.time):
        self._device_id = device_id
        self._run_id = run_id
        self._save = save
        self._clock = clock
        self._lock = threading.Lock()
        self._saved_at = 0.0
        # What the odometry looked like when last seen: its frame name and
        # sequence number, which is how a restart of Point-LIO shows.
        self.frame: Optional[str] = None
        self.seq: Optional[int] = None
        was = (load() if load else None) or {}
        self.resumed = bool(
            run_id and was.get("runId") == run_id and was.get("device") == device_id
            and was.get("session") and isinstance(was.get("epoch"), int) and isinstance(was.get("n"), int)
        )
        if self.resumed:
            self._epoch, self._n = was["epoch"], was["n"]
            self._reason = str(was.get("reason") or "startup")
            self._changed_at = float(was.get("changedAt") or clock())
            self.frame, self.seq = was.get("frame"), was.get("seq")
        else:
            # The board has no clock battery and boots with the time it was
            # switched off at, so two starts can read the same second. The
            # same name for two maps would draw one over the other.
            last = was.get("epoch") if isinstance(was.get("epoch"), int) else 0
            self._epoch, self._n = max(int(clock()), last + 1), 0
            self._reason = "startup"
            self._changed_at = clock()
        self._id = self._compose()
        self.save(force=True)

    def _compose(self) -> str:
        return f"{self._device_id}-{self._epoch}-{self._n}"

    def current(self) -> str:
        with self._lock:
            return self._id

    def snapshot(self) -> tuple:
        with self._lock:
            return self._id, self._reason, self._changed_at

    def bump(self, reason: str) -> tuple:
        with self._lock:
            self._n += 1
            self._reason = reason
            self._changed_at = self._clock()
            self._id = self._compose()
            out = self._id, self._reason, self._changed_at
        self.save(force=True)
        return out

    def seen(self, frame: Optional[str], seq: Optional[int]) -> None:
        self.frame, self.seq = frame, seq

    def save(self, force: bool = False) -> None:
        """Called often; writes when the name changed, and now and then for the sequence number."""
        if self._save is None:
            return
        now = time.monotonic()
        if not force and now - self._saved_at < SAVE_EVERY_S:
            return
        self._saved_at = now
        with self._lock:
            state = {
                "session": self._id, "epoch": self._epoch, "n": self._n,
                "reason": self._reason, "changedAt": self._changed_at,
                "device": self._device_id, "runId": self._run_id,
                "frame": self.frame, "seq": self.seq,
            }
        try:
            self._save(state)
        except Exception:
            pass   # a full or read-only disk must not stop the poses
