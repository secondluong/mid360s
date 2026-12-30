#!/usr/bin/env python3
# MyView Lidar ROS-to-WebSocket relay.
#
# Subscribes to the Livox Mid-360 + Point-LIO topics:
#
#   /pointlio/cloud_registered sensor_msgs/PointCloud2 (WORLD-frame scan)
#   /livox/imu                 sensor_msgs/Imu          (raw IMU)
#   /pointlio/odom             nav_msgs/Odometry        (point_lio output)
#
# IMPORTANT — cloud coordinate frame:
#   We forward Point-LIO's *world-frame* registered cloud
#   (`/pointlio/cloud_registered`, enabled by `scan_publish_en: true`),
#   NOT the raw `/livox/lidar` sensor-frame scan. The raw scan is
#   expressed relative to the moving sensor, so it always sits at the
#   origin; the odom trajectory (also world frame) then appears to fly
#   off into empty space because the two live in different frames. The
#   registered cloud is already transformed into the same world frame as
#   /pointlio/odom, so cloud + trajectory + device marker stay aligned
#   and accumulation builds a coherent map. Override RELAY_CLOUD_TOPIC
#   only if your Point-LIO fork advertises the registered cloud under a
#   different name (confirm with `rostopic list | grep cloud_registered`).
#
# …and forwards them to the MyView server's `/ws/lidar?role=producer`
# endpoint using the exact same wire format the embedded C++ bridge uses
# (see encoder.py for layout). The server, hub, and browser UI need zero
# changes — to them this looks like a normal bridge.
#
# Why a separate Python process and not a roscpp subscriber linked into
# the existing C++ bridge: Livox-SDK2 + Point-LIO still build on ROS1
# Noetic (Ubuntu 20.04). Our C++ bridge lives in the main MyView
# repo and builds on whatever WSL2 distro the operator is running. A
# Python relay inside the same Docker container as roscore is a much
# smaller surface area than dragging ROS1 into the C++ build.
#
# The relay treats the Livox ROS stack as a black box: when /pointlio/odom
# stops flowing it emits "stale" status; when /cloud stops it just
# stops sending cloud frames (the hub's stale-frame detection takes over
# on the server side). It never tries to restart roscore — that's the
# Docker entrypoint's job.

import fcntl
import json
import os
import queue
import shutil
import signal
import socket
import struct
import subprocess
import sys
import termios
import threading
import time
from collections import deque
from typing import Deque, Optional
from urllib.parse import quote_plus

import numpy as np
import rospy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import Bool as BoolMsg
from std_msgs.msg import String as StringMsg
import websocket  # websocket-client

import encoder
from map_session import MapSession
from offline_buffer import OfflineRingBuffer

sys.path.insert(0, os.environ.get("SCRIPTS_DIR", "/opt/myview-relay/scripts"))
import myview_settings  # noqa: E402
import remote_settings  # noqa: E402
import walls  # noqa: E402
from cloud_fields import cloud_array  # noqa: E402
from fusion import quality_for_frame  # noqa: E402


# ── Config (env-driven so docker-compose owns it) ─────────────────────

def env(name: str, default: Optional[str] = None) -> str:
    v = os.environ.get(name)
    if v is None or v == "":
        if default is None:
            raise RuntimeError(f"missing required env var {name}")
        return default
    return v


def env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")

# Manager URL: ws://host:port  (the relay appends the /ws/lidar query string).
# The on-board settings page (myview.json) wins over .env; the entrypoint
# restarts the relay whenever it changes.
SETTINGS      = myview_settings.load()
SERVER_URL    = (myview_settings.server_url(SETTINGS)
                 or env("MYVIEW_SERVER_URL", "ws://host.docker.internal:3000")).rstrip("/")
# The settings page's 推送路由. "both": the WiFi scheme's server over WiFi and
# the public one over 4G at once, a sender each (ways()).
PUSH_MODE     = SETTINGS.get("via", "auto")
BRIDGE_TOKEN  = SETTINGS.get("token") or ""
DEVICE_ID     = SETTINGS.get("deviceId") or env("MYVIEW_DEVICE_ID", "lidar-mid360-01")

# Live cloud budget. A raw 10 Hz Mid-360 scan is too much for 4G; poses and
# mapSession frames are never throttled.
CLOUD_HZ         = float(SETTINGS.get("cloudHz") or env("RELAY_CLOUD_HZ", "5"))
CLOUD_MAX_POINTS = int(SETTINGS.get("cloudMaxPoints") or env("RELAY_CLOUD_MAX_POINTS", "8000"))
# One point per cell of this size is sent from each scan (m, 0 = all of it).
# The settings page sets the three together as a quality (myview_settings.CLOUD_QUALITY).
CLOUD_VOXEL      = float(SETTINGS["cloudVoxel"] if SETTINGS.get("cloudVoxel") is not None
                         else env("CLOUD_OUT_VOXEL_M", "0.4"))

# Topic names (overridable). Cloud defaults to Point-LIO world-frame
# /pointlio/cloud_registered so it shares the odom frame.
CLOUD_TOPIC   = env("RELAY_CLOUD_TOPIC", "/pointlio/cloud_registered")
IMU_TOPIC     = env("RELAY_IMU_TOPIC",   "/livox/imu")
ODOM_TOPIC    = env("RELAY_ODOM_TOPIC",  "/pointlio/odom")

# The walls of the map as straight pieces (scripts/wall_map.py), for MyView to
# draw as slabs. Sent only when asked for: a MyView that does not know the
# message has no use for it (docs/myview-walls.md).
WALL_TOPIC    = env("WALL_TOPIC", "/pointlio/walls")
WALLS_TO_MYVIEW = env_bool("WALLS_TO_MYVIEW", False)

# Whether the lidar sees (scripts/map_frame.py, scripts/sight.py): in smoke it
# does not, and the pose MyView is sent stays where the wearer went into it.
# Sent on, so MyView can say so instead of showing a man standing at a door
# (docs/myview-sight.md). A MyView that does not know the message leaves it.
SIGHT_TOPIC   = env("SIGHT_TOPIC", "/pointlio/sight")
SIGHT_TO_MYVIEW = env_bool("SIGHT_TO_MYVIEW", True)
SIGHT_CLEAR_EVERY_S = 10.0   # said again this often while it sees; every second while it does not

# Backpressure: drop cloud frames if the WebSocket can't keep up. Same
# policy the C++ bridge uses — keep the latest N, discard older.
MAX_QUEUED_FRAMES = int(env("RELAY_MAX_QUEUED_FRAMES", "4"))

# Status heartbeat cadence in seconds (mirrors the C++ bridge's default).
STATUS_INTERVAL_S = float(env("RELAY_STATUS_INTERVAL_S", "2.0"))

# Hold pose init=0 until Point-LIO has settled (seconds after first odom).
POSE_SETTLE_S = float(env("RELAY_POSE_SETTLE_S", "8.0"))
# An odom pause longer than this is logged. It used to start a new map
# session; a pause is not a new world frame (see Relay.on_odom).
ODOM_GAP_S = float(env("RELAY_ODOM_GAP_RESET_S", "3.0"))
# IMU must look stationary before we publish initialized poses.
IMU_GYRO_MAX_STD = float(env("RELAY_IMU_GYRO_MAX_STD", "0.08"))
IMU_STABLE_SAMPLES = int(env("RELAY_IMU_STABLE_SAMPLES", "40"))

# Offline ring buffer: poses only by default, 1.5 GiB ring.
#
# Cloud buffering is off because it cost far more than it bought: writing
# ULDR frames to the SD card while disconnected stole CPU/IO from Point-LIO
# (degrading the odometry we were trying to preserve), and replaying them on
# reconnect interleaved stale frames with live ones so the viewer drew two
# different moments at once. The map itself lives in Point-LIO's memory and
# survives the outage regardless. Set RELAY_OFFLINE_CLOUD=true to restore the
# old behaviour.
OFFLINE_BUFFER_ENABLE = env_bool("RELAY_OFFLINE_BUFFER", True)
OFFLINE_CLOUD_ENABLE = env_bool("RELAY_OFFLINE_CLOUD", False)
OFFLINE_BUFFER_DIR = env(
    "RELAY_OFFLINE_BUFFER_DIR",
    "/var/lib/myview-relay/offline-buffer",
)
OFFLINE_BUFFER_MAX_BYTES = int(env("RELAY_OFFLINE_BUFFER_MAX_BYTES", str(1536 * 1024 * 1024)))
OFFLINE_CLOUD_HZ = float(env("RELAY_OFFLINE_CLOUD_HZ", "1.0"))
OFFLINE_CLOUD_MAX_POINTS = int(env("RELAY_OFFLINE_CLOUD_MAX_POINTS", "800"))
OFFLINE_CATCHUP_BYTES_PER_SEC = int(env("RELAY_OFFLINE_CATCHUP_BYTES_PER_SEC", str(2 * 1024 * 1024)))

# A send that returned has put its bytes in the kernel's buffer, and what is
# there when the link dies never arrives: seconds of it, as the buffer has to
# be full and a send to have waited 5 s before one fails. The poses sent of
# late are kept (Sender._recent), so many bytes of traffic back, and those the
# other end has not acknowledged are sent again on the next connection.
RESEND_KEEP_BYTES = 8 * 1024 * 1024     # more than a socket's send buffer grows to
RESEND_MARGIN_BYTES = 16 * 1024         # ... and so much more than was unacknowledged: twice does no harm
RESEND_BLIND_S = 10.0                   # where the kernel does not say how much that was

FIX_ROUTES_SCRIPT = env("FIX_ROUTES_SCRIPT", "/opt/myview-relay/scripts/fix-routes.sh")


def fix_routes() -> None:
    if os.environ.get("FIX_ROUTES", "true") != "true":
        return
    if not os.access(FIX_ROUTES_SCRIPT, os.X_OK):
        return
    try:
        subprocess.run(
            [FIX_ROUTES_SCRIPT],
            timeout=5,
            check=False,
            capture_output=True,
        )
    except Exception as e:
        rospy.logwarn(f"[relay] fix-routes failed: {e}")


def build_url(with_token: bool = True, server: Optional[str] = None) -> str:
    qs = f"role=producer&deviceId={quote_plus(DEVICE_ID)}"
    if BRIDGE_TOKEN:
        qs += f"&token={quote_plus(BRIDGE_TOKEN) if with_token else '***'}"
    return f"{(server or SERVER_URL).rstrip('/')}/ws/lidar?{qs}"


# ── Which server, by which uplink ────────────────────────────────────
#
# The settings page has two servers: the WiFi scheme's, on the LAN of the
# hotspot the board's WiFi joins, and the public one, reached by 4G
# (myview_settings.targets). fix-routes sends each out by its uplink with a
# /32 and says in route.json which of them are carrying the push just now.

class Way:
    """Where a sender connects to. leg "wifi" / "4g": that uplink's server,
    always (两路同时推送 has a sender for each). leg None: the server of
    whichever uplink fix-routes has picked, which in 自动 is another server
    when the WiFi scheme has one of its own and the push moves to 4G."""

    def __init__(self, urls: dict, leg: Optional[str] = None, read_route=None):
        self.urls = {k: v for k, v in urls.items() if v}
        self.leg = leg
        self._read = read_route or (lambda: myview_settings.read_json(myview_settings.ROUTE))
        # With neither uplink up there is still somewhere to try: the last, and
        # before there was one, the server of the uplink asked for.
        first = ("4g", "wifi") if PUSH_MODE == "4g" else ("wifi", "4g")
        self._last = leg or next((l for l in first if l in self.urls), None)

    def __call__(self) -> tuple:
        """(server URL, what a connection made now rides on, the uplink's name)."""
        legs = self._read().get("legs") or {}
        leg = self.leg
        if leg is None:
            active = [l for l in myview_settings.LEGS if (legs.get(l) or {}).get("active") and l in self.urls]
            if active:
                self._last = active[0]
            leg = self._last
        at = legs.get(leg) or {}
        rides = f"{at.get('iface', '')}@{at.get('addr', '')}" if at.get("active") else ""
        return self.urls.get(leg) or SERVER_URL, rides, leg


def ways() -> list:
    """(name, Way) of each sender there is to be: one, or in 两路同时推送 two."""
    urls = {leg: myview_settings.server_url(SETTINGS, leg) for leg in myview_settings.LEGS}
    if PUSH_MODE == "both" and all(urls.values()):
        return [(leg, Way(urls, leg)) for leg in myview_settings.LEGS]
    return [("", Way(urls))]


# ── Map session ──────────────────────────────────────────────────────
#
# Point-LIO anchors its world frame wherever the device happened to sit
# when `laserMapping` started, so a restart that scripts/map_frame.py could
# not carry over re-bases the map. Anything the viewer already drew is then
# in a frame that no longer exists, which reads as the cloud and trajectory
# "drifting" apart.
#
# The session string (map_session.py) names the current world frame. It
# changes when the frame did and at no other time: MyView clears its map on
# a new session, and this device is worn into buildings to find people by.

SESSION_FILE = "relay-session.json"


# ── Pose readiness gate ──────────────────────────────────────────────
#
# Point-LIO needs a stationary IMU window at startup. The entrypoint waits
# before launching us, but we still gate pose init=0 for POSE_SETTLE_S after
# the first odom so the browser shows "calibrating" instead of drawing drift.

class PoseGate:
    def __init__(self, ready: bool = False):
        self._lock = threading.Lock()
        # A relay restarted under a running stack (the uplink moved) has
        # nothing to wait for, and the wearer will not stand still for it.
        self._ready = ready
        self._first_odom_at: Optional[float] = None
        self._last_odom_at: Optional[float] = None
        self._gyro_mag: Deque[float] = deque(maxlen=max(IMU_STABLE_SAMPLES, 10))

    def on_imu(self, msg: Imu):
        gx = msg.angular_velocity.x
        gy = msg.angular_velocity.y
        gz = msg.angular_velocity.z
        mag = float(np.sqrt(gx * gx + gy * gy + gz * gz))
        with self._lock:
            self._gyro_mag.append(mag)

    def _imu_stable_locked(self) -> bool:
        if len(self._gyro_mag) < max(IMU_STABLE_SAMPLES // 2, 10):
            return False
        return float(np.std(self._gyro_mag)) <= IMU_GYRO_MAX_STD

    def on_odom(self) -> tuple:
        """Record odom; return (just_became_ready, seconds it had paused or 0)."""
        # Not the wall clock: the board boots with a stale one, and the first
        # NTP answer puts it forward by minutes (19 in the field). Read as a
        # gap, that started a new map on MyView in the middle of a walk.
        now = time.monotonic()
        gap = 0.0
        with self._lock:
            if self._last_odom_at is not None and (now - self._last_odom_at) > ODOM_GAP_S:
                gap = now - self._last_odom_at
            self._last_odom_at = now
            if self._first_odom_at is None:
                self._first_odom_at = now
            if (
                not self._ready
                and (now - self._first_odom_at) >= POSE_SETTLE_S
                and self._imu_stable_locked()
            ):
                self._ready = True
                return True, gap
            return False, gap

    def recalibrate(self):
        with self._lock:
            self._reset_locked()

    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    def _reset_locked(self):
        self._ready = False
        self._first_odom_at = None
        self._gyro_mag.clear()


# ── Sender thread ────────────────────────────────────────────────────
#
# rospy callbacks run on multiple threads inside the rospy executor;
# pushing directly into a websocket-client connection from there is
# both racy and blocks the callback. We push into a bounded queue and
# drain it from a single sender thread that owns the socket.

class Sender:
    def __init__(self, offline: Optional[OfflineRingBuffer] = None, way=None, name: str = "",
                 settings_reader=None):
        self._settings_reader = settings_reader
        # name: "wifi" / "4g" where there is a sender for each uplink, "" for the one there mostly is.
        self.name = name
        self._tag = f"[relay/{name}]" if name else "[relay]"
        self._way = way or (lambda: (SERVER_URL, "", name or None))
        self._server, self._rides, self._leg = self._way()      # of the connection there is, or was last
        self._q: "queue.Queue[tuple]" = queue.Queue(maxsize=MAX_QUEUED_FRAMES * 4)
        self._stop = threading.Event()
        self._ws_lock = threading.Lock()
        self._ws: Optional[websocket.WebSocket] = None
        self._connected = False
        self._dropped = 0
        self._sent_cloud = 0
        self._sent_cloud_bytes = 0
        self._sent_text = 0
        self._sent_pose = 0
        self._last_error = ""
        self._connected_at = 0.0
        self._buffered = 0
        self._catchup_sent = 0
        self._last_cloud_at = 0.0
        self._last_pose_at = 0.0
        self._last_log_at = 0.0
        self._last_log_dropped = 0
        self._offline = offline
        self._announce_text: Optional[str] = None
        self._announce_pending = False
        # What a connection is told first after which map this is: () -> texts.
        self.greeting = None
        self._greet_pending = False
        self._sight_pending = threading.Event()
        self._sight_reader = None
        self._catchup_tokens = float(OFFLINE_CATCHUP_BYTES_PER_SEC)
        self._catchup_last_t = time.time()
        # The poses reach MyView in the order they were made, every one of
        # them: it draws the path through them as they come, and leaves a
        # piece out where two in turn are more than 2 m apart. So while any
        # wait on disk, those made since wait behind them (_behind), and
        # what is still queued when the connection goes is put there first
        # (_poses_to_disk). _order is held while a pose is put in either.
        self._order = threading.Lock()
        self._behind = offline is not None and offline.pending()
        # The poses sent on this connection of late, (bytes sent before it, when,
        # text), and those of them a connection was lost with: sent again first.
        self._recent: Deque[tuple] = deque()
        self._sent_bytes = 0
        self._resend: Deque[str] = deque()
        self._unacked_then: Optional[int] = None
        self._moved = False      # the uplink has moved: this connection goes nowhere (reconnect)
        self.thread = threading.Thread(target=self._run, name=f"relay-sender{'-' + name if name else ''}", daemon=True)

    @property
    def connected(self) -> bool:
        return self._connected

    def start(self):
        self.thread.start()

    def reconnect(self):
        """The uplink has moved (WiFi to 4G, or back): the socket opened on
        the old one keeps its old source address, and what is sent on it
        goes nowhere until it times out. It is dropped here and the sender
        connects anew; what is made meanwhile waits in the offline buffer.

        The relay used to be restarted for this. On a walk out of the
        WiFi's reach and back it was, four times, and what Point-LIO made
        while there was no relay (4, 6 and 11 s of it) was never sent: the
        path on MyView had those pieces missing."""
        self._moved = True
        with self._ws_lock:
            ws = self._ws
        try:
            if ws is not None and ws.sock is not None:
                self._unacked_then = self._unacked(ws)
                ws.sock.shutdown(socket.SHUT_RDWR)      # a send that waits on it gives up now
        except Exception:
            pass

    def moved(self):
        """fix-routes has chosen anew (entrypoint.sh's relay supervisor says
        so with USR1). The connection is made anew if it is not to the server,
        or not by the uplink and address, that this sender's push now goes by:
        of two senders, the one whose uplink stayed keeps its connection."""
        server, rides, _ = self._way()
        if self._connected and (server, rides) == (self._server, self._rides):
            return
        self.reconnect()

    def stop(self):
        self._stop.set()
        # For the relay started next: the same map goes on. (Those to send again
        # are older than what is on disk and go behind it all the same: every
        # pose is there, and MyView draws the two runs of them apart.)
        with self._order:
            self._poses_to_disk(locked=True, first=self._resend)
            self._resend.clear()
        with self._ws_lock:
            if self._ws is not None:
                try:
                    self._ws.close()
                except Exception:
                    pass
                self._ws = None
        # Push a sentinel so the queue blocker wakes up.
        try:
            self._q.put_nowait(("__stop__", None))
        except queue.Full:
            pass
        if self._offline is not None:
            try:
                self._offline.close()
            except Exception:
                pass

    def _cloud_buffering(self) -> bool:
        return OFFLINE_CLOUD_ENABLE and self._offline is not None

    def post_binary(self, payload: bytes, kind: str = "cloud"):
        """Enqueue a binary frame. Dropped while offline unless buffering clouds."""
        if not self._connected:
            if self._cloud_buffering() and self._offline.append_cloud(payload):
                self._buffered += 1
            else:
                self._dropped += 1
            return True
        try:
            self._q.put_nowait(("bin", payload))
            return True
        except queue.Full:
            self._dropped += 1
            self._maybe_drain_for_backpressure()
            try:
                self._q.put_nowait(("bin", payload))
                return True
            except queue.Full:
                # Live queue full while (re)connected — keep a sparse copy.
                if self._cloud_buffering() and self._offline.append_cloud(payload):
                    self._buffered += 1
                    return True
                self._dropped += 1
                return False

    def post_sight(self, reader):
        # Quality is a snapshot, not a trajectory. Keep only a request
        # for the latest value; recheck age and map at actual send time.
        self._sight_reader = reader
        self._sight_pending.set()

    def post_text(self, payload: str):
        if '"type":"pose"' in payload and self._offline is not None:
            return self._post_pose(payload)
        # Offline: drop imu/status (high rate / low value).
        if not self._connected and self._offline is not None:
            return True
        try:
            self._q.put_nowait(("txt", payload))
            return True
        except queue.Full:
            # Don't drop status — it is tiny. Block briefly waiting for
            # the sender to drain.
            try:
                self._q.put(("txt", payload), timeout=0.05)
                return True
            except queue.Full:
                self._dropped += 1
                return False

    def _post_pose(self, payload: str):
        """Every pose is kept, and they go out in the order they came in."""
        with self._order:
            if self._connected and not self._behind:
                try:
                    self._q.put_nowait(("txt", payload))
                    return True
                except queue.Full:
                    pass
                # The sender is not getting them out (the IMU alone fills the
                # queue in a tenth of a second): this one waits on disk, behind
                # the poses that are still queued.
                self._poses_to_disk(locked=True)
            self._offline.append_pose_text(payload)
            self._buffered += 1
            self._behind = True
        return True

    def _poses_to_disk(self, locked=False, first=()):
        """The poses still queued go to the offline buffer, in their order
        (after first, if there are such); the rest of the queue stays as it is."""
        if self._offline is None:
            return
        if not locked:
            with self._order:
                return self._poses_to_disk(locked=True, first=first)
        with self._q.mutex:
            poses, rest = [], []
            for item in self._q.queue:
                (poses if item[0] == "txt" and '"type":"pose"' in item[1] else rest).append(item)
            if poses:
                self._q.queue.clear()
                self._q.queue.extend(rest)
                self._q.not_full.notify_all()
        poses = list(first) + [payload for _, payload in poses]
        if not poses:
            return
        try:
            for payload in poses:
                self._offline.append_pose_text(payload)
                self._buffered += 1
            self._behind = True
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"[relay] offline buffer write failed: {e}")

    def _maybe_drain_for_backpressure(self):
        # When the queue saturates, nuke the oldest cloud frame so the
        # newest one can land. Mirrors the C++ bridge's drop-oldest
        # policy — the latest frame is always the most useful. A cloud,
        # not whatever is oldest: that was a pose as often as not.
        with self._q.mutex:
            for item in self._q.queue:
                if item[0] == "bin":
                    self._q.queue.remove(item)
                    self._q.not_full.notify()
                    return

    def announce_session(self, session_id: str, reason: str, changed_at: float) -> None:
        """Tell the next connection which map this is. Nothing is dropped."""
        self._announce_text = encoder.encode_map_session(
            session=session_id, reason=reason, timestamp=changed_at,
        )
        self._announce_pending = True

    def reset_session(self, session_id: str, reason: str, changed_at: float) -> None:
        """Re-base the world frame: drop stale-frame data, announce the new one."""
        drained = 0
        while True:
            try:
                self._q.get_nowait()
                drained += 1
            except queue.Empty:
                break
        if self._offline is not None:
            try:
                self._offline.clear()
            except Exception as e:
                rospy.logwarn(f"[relay] offline buffer clear failed: {e}")
        self.announce_session(session_id, reason, changed_at)
        rospy.loginfo(
            "%s map session -> %s (%s); dropped %d queued frames",
            self._tag, session_id, reason, drained,
        )

    def _buffer_failed_send(self, kind: str, payload) -> None:
        """What a send failed on is kept, if it is kept at all. Called with _order held."""
        if self._offline is None:
            return
        try:
            if kind == "bin":
                if not self._cloud_buffering():
                    self._dropped += 1
                    return
                self._offline.force_append("bin", payload)
                self._buffered += 1
            elif kind == "txt" and isinstance(payload, str) and '"type":"pose"' in payload:
                # Older than any that wait on disk (a send can wait 5 s before it
                # fails, the poses made meanwhile going there): sent before them.
                if not any(text is payload for text in self._resend):
                    self._resend.append(payload)
                    self._buffered += 1
                self._behind = True
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"[relay] offline buffer write failed: {e}")

    # ── private ──

    def _read_settings(self, ws):
        def active():
            return self._ws is ws and not self._stop.is_set() and not self._moved

        try:
            self._settings_reader(ws, active, websocket.WebSocketTimeoutException)
        except Exception as exc:
            if active():
                rospy.logwarn("%s settings connection lost: %s", self._tag, type(exc).__name__)
        finally:
            # The sender owns reconnect/backfill. Never close a replacement socket.
            if active():
                ws.shutdown()

    def _connect_once(self) -> bool:
        self._server, self._rides, self._leg = self._way()
        url = build_url(server=self._server)
        rospy.loginfo(f"{self._tag} connecting to {build_url(with_token=False, server=self._server)}")
        self._moved = False                     # moved from here on, this one is on the old uplink too
        try:
            ws = websocket.create_connection(
                url,
                timeout=5,
                enable_multithread=True,  # settings replies share the pose/cloud socket
            )
            with self._ws_lock:
                self._ws = ws
            self._connected = True
            self._connected_at = time.time()
            self._last_error = ""
            # A fresh consumer has no idea which world frame we are in.
            self._announce_pending = self._announce_text is not None
            self._greet_pending = True
            pending = self._offline.pending() if self._offline else False
            rospy.loginfo(
                "%s connected%s", self._tag,
                " — will catch up offline buffer" if pending else "",
            )
            return True
        except Exception as e:
            self._connected = False
            self._last_error = f"连接失败：{e}"
            rospy.logwarn(f"{self._tag} connect failed: {e}")
            fix_routes()
            return False

    def _send_one(self, kind: str, payload) -> bool:
        with self._ws_lock:
            ws = self._ws
        if ws is None:
            return False
        try:
            if kind == "bin":
                ws.send_binary(payload)
                self._sent_cloud += 1
                self._sent_cloud_bytes += len(payload)
                self._last_cloud_at = time.time()
            else:
                # 'txt'
                ws.send(payload)
                self._sent_text += 1
                if '"type":"pose"' in payload:
                    self._sent_pose += 1
                    self._last_pose_at = time.time()
                    self._recent.append((self._sent_bytes, self._last_pose_at, payload))
            self._sent_bytes += len(payload)        # without the frames' headers: rather too few (_lost_poses)
            while self._recent and self._sent_bytes - self._recent[0][0] > RESEND_KEEP_BYTES:
                self._recent.popleft()
            return True
        except Exception as e:
            if self._moved:
                self._last_error = "上行链路已切换，正在重连"
                rospy.loginfo(f"{self._tag} the uplink has moved; connecting anew")
            else:
                self._last_error = f"发送失败：{e}"
                rospy.logwarn(f"{self._tag} send failed: {e}; will reconnect")
                fix_routes()
            self._drop_connection(ws, kind, payload)
            return False

    def _drop_connection(self, ws, kind=None, payload=None) -> None:
        """The connection is gone (and a send of this failed on it): from
        here on the poses go to disk, behind this one and those still queued."""
        with self._order:
            self._connected = False
            lost = self._lost_poses(ws)
            if lost:
                self._resend.extendleft(reversed(lost))     # before any it was still to send again
                self._behind = True
                rospy.loginfo("%s %d poses had been sent that MyView may not have had; sent again", self._tag, len(lost))
            if kind is not None:
                self._buffer_failed_send(kind, payload)
            self._poses_to_disk(locked=True)
        with self._ws_lock:
            if self._ws is ws:
                self._ws = None
        try:
            if ws is not None:
                ws.shutdown()                   # no closing handshake: there is nobody to shake with
        except Exception:
            pass

    @staticmethod
    def _unacked(ws) -> Optional[int]:
        """Bytes sent on this socket that the other end has not acknowledged, or None."""
        try:
            return struct.unpack("i", fcntl.ioctl(ws.sock.fileno(), termios.TIOCOUTQ, b"\0\0\0\0"))[0]
        except Exception:
            return None

    def _lost_poses(self, ws) -> list:
        """The poses sent on the connection now lost that the other end may
        not have had, oldest first; what was sent on it is forgotten."""
        unacked, self._unacked_then = self._unacked_then, None
        if unacked is None and ws is not None:
            unacked = self._unacked(ws)
        if unacked is None:
            since = time.time() - RESEND_BLIND_S
            lost = [text for _, at, text in self._recent if at >= since]
        else:
            # A pose has not arrived if what was sent from it on is still there. The bytes
            # counted are fewer than went out, so this is rather a pose too many.
            reach = unacked + RESEND_MARGIN_BYTES if unacked > 0 else 0
            lost = [text for before, _, text in self._recent if self._sent_bytes - before <= reach]
        self._recent.clear()
        self._sent_bytes = 0
        return lost

    def _refill_catchup_tokens(self) -> None:
        now = time.time()
        dt = max(0.0, now - self._catchup_last_t)
        self._catchup_last_t = now
        self._catchup_tokens = min(
            float(OFFLINE_CATCHUP_BYTES_PER_SEC) * 2.0,
            self._catchup_tokens + dt * float(OFFLINE_CATCHUP_BYTES_PER_SEC),
        )

    def _try_catchup_one(self) -> bool:
        """Send one buffered record if tokens allow. True if work was done."""
        if self._offline is None or not self._behind:
            return False
        self._refill_catchup_tokens()
        if self._cloud_buffering() and self._catchup_tokens < 256:
            return False
        with self._order:
            again = self._resend[0] if self._resend else None
            item = ("txt", again) if again is not None else self._offline.pop_oldest()
            if item is None:
                self._behind = False            # caught up: the poses go by the queue again
                return False
        kind, payload = item
        if not self._send_one(kind, payload):
            # _send_one already re-buffered on failure when possible.
            return True
        if again is not None:
            with self._order:
                if self._resend and self._resend[0] is again:
                    self._resend.popleft()
        if kind == "bin":
            # The clouds are what is held to a rate; the poses are a few hundred
            # bytes each, and held back the live ones would overtake them.
            self._catchup_tokens -= float(len(payload))
        self._catchup_sent += 1
        return True

    def _run(self):
        backoff = 0.5
        while not self._stop.is_set():
            if self._moved and self._connected:
                # Nothing was being sent for the old socket to fail on.
                rospy.loginfo(f"{self._tag} the uplink has moved; connecting anew")
                self._last_error = "上行链路已切换，正在重连"
                with self._ws_lock:
                    ws = self._ws
                self._drop_connection(ws)
            if not self._connected:
                if not self._connect_once():
                    self._stop.wait(backoff)
                    backoff = min(backoff * 1.5, 5.0)
                    continue
                backoff = 0.5

            # The session marker must land before any geometry, otherwise
            # the viewer attributes new-frame data to the old map.
            if self._announce_pending and self._announce_text is not None:
                if self._send_one("txt", self._announce_text):
                    self._announce_pending = False
                else:
                    continue
            if self._greet_pending:
                self._greet_pending = False
                self._sight_pending.clear()  # greeting includes current sight
                try:
                    texts = self.greeting() if self.greeting else ()
                except Exception as e:
                    rospy.logwarn(f"[relay] greeting failed: {e}")
                    texts = ()
                if not all(self._send_one("txt", t) for t in texts):
                    continue
                if self._settings_reader:
                    threading.Thread(target=self._read_settings, args=(self._ws,),
                                     name="relay-settings", daemon=True).start()

            if self._sight_pending.is_set():
                self._sight_pending.clear()
                try:
                    current = self._sight_reader()
                except Exception as e:
                    rospy.logwarn_throttle(5.0, f"[relay] sight failed: {e}")
                    current = ()
                if self._announce_pending:
                    self._sight_pending.set()
                    continue
                if not all(self._send_one("txt", t) for t in current):
                    continue

            # Prefer draining the offline ring so the gap is filled before
            # (or interleaved ahead of) fresh live frames.
            if self._try_catchup_one():
                self._maybe_log_stats()
                continue

            # Block briefly so we don't spin when idle.
            try:
                kind, payload = self._q.get(timeout=0.05)
            except queue.Empty:
                self._maybe_log_stats()
                continue

            if kind == "__stop__":
                break

            if not self._send_one(kind, payload):
                # Will reconnect on next loop; payload already buffered if pose/cloud.
                pass
            self._maybe_log_stats()

        rospy.loginfo(f"{self._tag} sender thread exiting")

    def status_snapshot(self) -> dict:
        return {
            # The uplink this is the push of ("wifi" / "4g"), as far as is known.
            "leg": self._leg,
            "connected": self._connected,
            "connectedAt": self._connected_at or None,
            "lastError": self._last_error,
            "url": build_url(with_token=False, server=self._server),
            "cloudFramesSent": self._sent_cloud,
            "cloudBytesSent": self._sent_cloud_bytes,
            "posesSent": self._sent_pose,
            "textSent": self._sent_text,
            "dropped": self._dropped,
            "lastCloudAt": self._last_cloud_at or None,
            "lastPoseAt": self._last_pose_at or None,
            "offlinePending": bool(self._offline.pending()) if self._offline else False,
        }

    def _maybe_log_stats(self):
        now = time.time()
        if now - self._last_log_at < 5.0:
            return
        self._last_log_at = now
        new_drops = self._dropped - self._last_log_dropped
        self._last_log_dropped = self._dropped
        cloud_age = now - self._last_cloud_at if self._last_cloud_at else None
        pose_age  = now - self._last_pose_at  if self._last_pose_at  else None
        offline_bytes = 0
        offline_pending = False
        if self._offline is not None:
            st = self._offline.stats()
            offline_bytes = st.bytes_on_disk
            offline_pending = self._offline.pending()
        rospy.loginfo(
            "%s stats  sent_cloud=%d sent_text=%d dropped=%d (+%d) "
            "buffered=%d catchup=%d offline_bytes=%d pending=%s "
            "cloud_age=%s pose_age=%s",
            self._tag, self._sent_cloud, self._sent_text, self._dropped, new_drops,
            self._buffered, self._catchup_sent, offline_bytes,
            "yes" if offline_pending else "no",
            f"{cloud_age:.1f}s" if cloud_age is not None else "—",
            f"{pose_age:.1f}s"  if pose_age  is not None else "—",
        )


class Senders:
    """The senders there are, spoken to as the one there mostly is. In
    两路同时推送 there are two, one to each server, and what the device makes
    goes to both: each keeps its own queue and its own poses for the time its
    link is down, so a dead WiFi holds nothing back from 4G, nor the other
    way about."""

    def __init__(self, senders):
        self.all = list(senders)

    @property
    def connected(self) -> bool:
        return any(s.connected for s in self.all)

    @property
    def greeting(self):
        return self.all[0].greeting

    @greeting.setter
    def greeting(self, fn):
        for s in self.all:
            s.greeting = fn

    def start(self):
        for s in self.all:
            s.start()

    def stop(self):
        for s in self.all:
            s.stop()

    def moved(self):
        for s in self.all:
            s.moved()

    def post_binary(self, payload: bytes, kind: str = "cloud"):
        return all([s.post_binary(payload, kind) for s in self.all])

    def post_text(self, payload: str):
        return all([s.post_text(payload) for s in self.all])

    def post_sight(self, reader):
        for s in self.all:
            s.post_sight(reader)

    def announce_session(self, session_id: str, reason: str, changed_at: float) -> None:
        for s in self.all:
            s.announce_session(session_id, reason, changed_at)

    def reset_session(self, session_id: str, reason: str, changed_at: float) -> None:
        for s in self.all:
            s.reset_session(session_id, reason, changed_at)

    def status_snapshot(self) -> dict:
        """The first sender's that is connected (the first's, if none is), and
        under "legs" each one's: the settings page shows the two apart."""
        each = [s.status_snapshot() for s in self.all]
        st = dict(next((e for e in each if e["connected"]), each[0]))
        st["legs"] = each
        return st


# ── ROS callbacks ────────────────────────────────────────────────────

class Relay:
    def __init__(self, sender: Sender, session: MapSession):
        self.sender = sender
        self.session = session
        self._pose_gate = PoseGate(ready=session.resumed)
        # From the relay this one took over from, if the stack has run on:
        # a Point-LIO that restarted in between still shows as one.
        self._last_odom_seq: Optional[int] = session.seq
        self._odom_frame: Optional[str] = session.frame
        # Internal counters / cache for protocol fields that have no ROS
        # equivalent.
        self._cloud_frame_id = 0
        self._pose_frame_id  = 0
        self._prev_pose_pos  = None
        self._prev_pose_q    = None
        # Cache the last cloud's ringNum so we can include it in the
        # synthetic status frames.
        self._last_ring_num  = 1
        self._last_point_count = 0
        self._last_cloud_at = 0.0
        # The walls said so far, to tell a MyView that connects later.
        self._walls = walls.WallBook()
        self._walls_lock = threading.Lock()
        self._walls_owed = False
        # Whether the lidar sees, as map_frame.py last said it.
        self._sight: Optional[dict] = None
        self._expired_sight = None
        self._sight_sent = (None, 0.0)      # the state MyView was told last, and when
        sender.greeting = self.greeting

    def greeting(self) -> list:
        """What a MyView that has just connected is told first."""
        return self.sight_now() + self.walls_so_far()

    def _rebase_session(self, reason: str):
        session_id, reason, changed_at = self.session.bump(reason)
        self._prev_pose_pos = None
        self._prev_pose_q   = None
        with self._walls_lock:
            self._walls.clear()
            self._walls_owed = False
        self.sender.reset_session(session_id, reason, changed_at)

    # — walls → JSON —

    def walls_so_far(self) -> list:
        """Every wall of the map MyView is being sent, as messages."""
        with self._walls_lock:
            book = self._walls
            if not WALLS_TO_MYVIEW or book.frame is None or book.frame != self._odom_frame:
                return []
            self._walls_owed = False
            session = self.session.current()
            return [json.dumps(walls.outgoing(session, book.t, book.floors, tiles), separators=(",", ":"))
                    for tiles in book.pages()]

    def on_walls(self, msg: StringMsg, everything: bool = False):
        try:
            said = json.loads(msg.data)
        except ValueError:
            return
        with self._walls_lock:
            floors = self._walls.floors
            news = self._walls.hear(said, everything)
            if news is None or not WALLS_TO_MYVIEW:
                return
            if not news and self._walls.floors == floors:
                return            # all of it said again, and MyView has it all
            if said.get("frame") != self._odom_frame:
                # Of a map the poses are not yet of (or no longer): told once they are.
                self._walls_owed = True
                return
            txt = json.dumps(walls.outgoing(self.session.current(), said.get("t") or 0.0,
                                            said.get("floors") or [], news),
                             separators=(",", ":"))
        self.sender.post_text(txt)

    # — whether the lidar sees → JSON —

    def _sight_out(self, said: dict) -> str:
        out = {"type": "sight", "v": 1, "session": self.session.current()}
        for k in ("state", "t", "far", "at", "seconds", "steps", "walked", "out", "last"):
            if k in said:
                out[k] = said[k]
        quality = quality_for_frame(said, self._odom_frame, time.time())
        if quality:
            out["quality"] = quality
        if said.get("frame") != self._odom_frame or (quality and quality["reason"] == "stale"):
            out.pop("at", None)       # a place in a map that is not the one the poses are of
        elif "at" in out and said.get("state") == "blind" and "pdr" in said:
            out["pdr"] = said["pdr"]  # training overlay, never a pose
        return json.dumps(out, separators=(",", ":"))

    def sight_now(self) -> list:
        """The last said of the lidar's sight, as the message for MyView."""
        said = self._sight
        return [self._sight_out(said)] if SIGHT_TO_MYVIEW and said else []

    def on_sight(self, msg: StringMsg):
        """map_frame.py says it every second and as it changes. Sent on as it
        changes, every second while the lidar does not see (the seconds and
        steps in there count up), and now and then while it does: a page
        opened late, or one that missed the change, is not left saying 烟中."""
        try:
            said = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(said, dict) or said.get("state") not in ("clear", "blind", "finding"):
            return
        self._sight = said
        if not SIGHT_TO_MYVIEW:
            return
        state, at = self._sight_sent
        now = time.monotonic()
        if "quality" not in said and said["state"] == state == "clear" and now - at < SIGHT_CLEAR_EVERY_S:
            return
        self._sight_sent = (said["state"], now)
        self.sender.post_sight(self.sight_now)

    def expire_sight(self):
        """A stalled producer cannot notify an already connected receiver."""
        said = self._sight
        if SIGHT_TO_MYVIEW and said and said is not self._expired_sight and "quality" in said:
            q = quality_for_frame(said, self._odom_frame, time.time())
            if q["reason"] == "stale":
                self._expired_sight = said
                self.sender.post_sight(self.sight_now)

    def on_recalibrate(self, msg: BoolMsg):
        if not msg.data:
            return
        rospy.loginfo("[relay] recalibrate — pose gate reset")
        self._pose_gate.recalibrate()
        self._last_odom_seq = None
        if (self._odom_frame or "").startswith("map-"):
            # map_frame.py is in front and was asked too: it starts a new map,
            # and that shows as a new frame name (on_odom). One reset, not two.
            return
        self._rebase_session("recalibrate")

    # — PointCloud2 → ULDR binary (world-frame registered cloud preferred) —

    def on_cloud(self, msg: PointCloud2):
        now = time.monotonic()
        if CLOUD_HZ > 0 and now - self._last_cloud_at < 1.0 / CLOUD_HZ:
            return
        self._last_cloud_at = now
        try:
            payload = self._encode_cloud(msg)
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"[relay] cloud encode failed: {e}")
            return
        self.sender.post_binary(payload, kind="cloud")

    def _encode_cloud(self, msg: PointCloud2) -> bytes:
        # Determine which optional fields the lidar driver included.
        # livox_ros_driver2 PointCloud2 typically has (x,y,z,intensity)
        # and may omit ring/time; we also tolerate the OUST64 / Velodyne
        # layout (no `ring`) for bag-file tests.
        names = {f.name for f in msg.fields}
        has_intensity = "intensity" in names
        has_ring      = "ring"      in names
        has_time      = "time"      in names

        # Read scalar fields by name: ROS read_points iterates in byte
        # offset order, which can swap time and ring on some sensors.
        wanted = ["x", "y", "z"]
        if has_intensity: wanted.append("intensity")
        if has_time:      wanted.append("time")
        if has_ring:      wanted.append("ring")

        arr = cloud_array(msg, wanted)
        if CLOUD_VOXEL > 0 and len(arr) > 1:
            k = np.floor(arr[:, :3] / CLOUD_VOXEL).astype(np.int64) + (1 << 20)
            _, first = np.unique((k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2], return_index=True)
            arr = arr[np.sort(first)]
        if CLOUD_MAX_POINTS > 0 and len(arr) > CLOUD_MAX_POINTS:
            arr = arr[:: int(np.ceil(len(arr) / CLOUD_MAX_POINTS))]
        n = len(arr)

        # Slice columns out into the encoder's expected shape.
        col = 0
        xyz = arr[:, col:col+3];                               col += 3
        if has_intensity: intensity = arr[:, col]; col += 1
        else:             intensity = np.zeros((n,), dtype=np.float32)
        if has_time:      times     = arr[:, col]; col += 1
        else:             times     = np.zeros((n,), dtype=np.float32)
        if has_ring:      ring      = arr[:, col]; col += 1
        else:             ring      = np.zeros((n,), dtype=np.float32)

        # Compute ringNum (max ring + 1) so the UI's per-ring colouring
        # has enough buckets. C++ bridge gets this from the SDK directly.
        ring_num = int(ring.max()) + 1 if has_ring and n > 0 else 1
        self._last_ring_num = max(ring_num, 1)
        self._last_point_count = n

        stamp = msg.header.stamp.to_sec()
        self._cloud_frame_id = (self._cloud_frame_id + 1) & 0xFFFFFFFF

        return encoder.encode_cloud_from_arrays(
            stamp=stamp,
            frame_id=self._cloud_frame_id,
            ring_num=self._last_ring_num,
            dirty_pct=0.0,                # not exposed via ROS topics
            xyz=xyz,
            intensity=intensity,
            time=times,
            ring=ring,
        )

    # — /livox/imu → JSON —

    def on_imu(self, msg: Imu):
        self._pose_gate.on_imu(msg)
        try:
            txt = encoder.encode_imu(
                stamp=msg.header.stamp.to_sec(),
                seq=msg.header.seq,
                quaternion_xyzw=[msg.orientation.x, msg.orientation.y,
                                 msg.orientation.z, msg.orientation.w],
                angular_velocity=[msg.angular_velocity.x,
                                  msg.angular_velocity.y,
                                  msg.angular_velocity.z],
                linear_acceleration=[msg.linear_acceleration.x,
                                     msg.linear_acceleration.y,
                                     msg.linear_acceleration.z],
            )
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"[relay] imu encode failed: {e}")
            return
        self.sender.post_text(txt)

    # — /pointlio/odom → JSON pose —

    def on_odom(self, msg: Odometry):
        try:
            # A respawned laserMapping restarts its sequence counter, which
            # is the only in-band hint that the world origin just moved.
            # With map_frame.py in front the sequence keeps counting, and the
            # frame name changes instead.
            seq = int(msg.header.seq)
            frame = msg.header.frame_id
            if (self._last_odom_seq is not None and seq < self._last_odom_seq) or (
                self._odom_frame not in (None, frame)
            ):
                rospy.logwarn(
                    "[relay] odom restarted (seq %s -> %d, frame %s -> %s) — Point-LIO restarted",
                    self._last_odom_seq, seq, self._odom_frame, frame,
                )
                self._pose_gate.recalibrate()
                self._rebase_session("pointlio-restart")
            self._last_odom_seq = seq
            self._odom_frame = frame
            self.session.seen(frame, seq)
            if self._walls_owed:
                for owed in self.walls_so_far():
                    self.sender.post_text(owed)

            just_ready, gap = self._pose_gate.on_odom()
            if gap:
                # Not a new world frame: Point-LIO goes on in the one it had,
                # and if it restarted instead that shows above. Starting a
                # new session here cleared MyView's map for a stalled clock.
                rospy.logwarn("[relay] odom paused %.1fs — same map", gap)
            if just_ready:
                self._prev_pose_pos = None
                self._prev_pose_q   = None
                rospy.loginfo("[relay] pose gate ready — forwarding initialized poses")

            if not self._pose_gate.is_ready():
                return

            stamp = msg.header.stamp.to_sec()
            self._pose_frame_id = (self._pose_frame_id + 1) & 0xFFFFFFFF

            p = msg.pose.pose.position
            o = msg.pose.pose.orientation
            pos = (p.x, p.y, p.z)
            q   = (o.x, o.y, o.z, o.w)

            # Compute dt / dr versus previous pose so the JS side gets
            # the same fields the C++ bridge sends. Browsers use these
            # for jump-detection and trail rendering hysteresis.
            if self._prev_pose_pos is None:
                dt = 0.0
                dr = 0.0
            else:
                dx = pos[0] - self._prev_pose_pos[0]
                dy = pos[1] - self._prev_pose_pos[1]
                dz = pos[2] - self._prev_pose_pos[2]
                dt = float(np.sqrt(dx*dx + dy*dy + dz*dz))
                pq = self._prev_pose_q
                dot = abs(pq[0]*q[0] + pq[1]*q[1] + pq[2]*q[2] + pq[3]*q[3])
                dot = min(1.0, max(-1.0, dot))
                dr = float(2.0 * np.arccos(dot))
            self._prev_pose_pos = pos
            self._prev_pose_q   = q

            txt = encoder.encode_pose(
                timestamp=stamp,
                frame_id=self._pose_frame_id,
                position=pos,
                orientation=q,
                translation_delta=dt,
                rotation_delta_rad=dr,
                initialized=True,
                session=self.session.current(),
            )
        except Exception as e:
            rospy.logwarn_throttle(5.0, f"[relay] pose encode failed: {e}")
            return
        self.sender.post_text(txt)


# ── Status heartbeat ─────────────────────────────────────────────────
#
# The C++ bridge sends a status JSON every ~2 s with SDK / firmware
# strings, frame counts, etc. The ROS pipeline doesn't expose those
# (they're inside the C++ SDK behind the ROS node) so we send a
# minimal-but-enough frame: the relay's own counters. The dashboard
# uses lastFrameId / lastPointCount to confirm "lidar is producing".

class StatusHeartbeat:
    def __init__(self, sender: Sender, relay: Relay):
        self.sender = sender
        self.relay = relay
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="relay-status", daemon=True)

    def start(self): self.thread.start()
    def stop(self):  self._stop.set()

    def _run(self):
        while not self._stop.wait(STATUS_INTERVAL_S):
            try:
                self.relay.expire_sight()
                txt = encoder.encode_status(
                    sdk_version="ros-relay",
                    firmware_version="",
                    hardware_version="",
                    dirty_percentage=0.0,
                    time_delay_seconds=0.0,
                    last_frame_id=self.relay._cloud_frame_id,
                    last_point_count=self.relay._last_point_count,
                    session=self.relay.session.current(),
                )
                self.sender.post_text(txt)
            except Exception as e:
                rospy.logwarn(f"[relay] status emit failed: {e}")
            try:
                st = self.sender.status_snapshot()
                st["session"] = self.relay.session.current()
                st["cloudPoints"] = self.relay._last_point_count
                st["t"] = time.time()
                myview_settings.write_json(myview_settings.RELAY_STATUS, st)
                self.relay.session.save()
            except Exception as e:
                rospy.logwarn_throttle(30.0, f"[relay] status file write failed: {e}")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    rospy.init_node("myview_relay", anonymous=False, disable_signals=False)
    rospy.loginfo("[relay] starting")
    push = ways()
    for name, way in push:
        rospy.loginfo("  MYVIEW_SERVER_URL = %s%s", way()[0], f" ({name})" if name else "")
    rospy.loginfo("  push route        = %s", PUSH_MODE)
    rospy.loginfo("  MYVIEW_DEVICE_ID  = %s", DEVICE_ID)
    rospy.loginfo("  cloud topic       = %s", CLOUD_TOPIC)
    rospy.loginfo("  imu topic         = %s", IMU_TOPIC)
    rospy.loginfo("  odom topic        = %s", ODOM_TOPIC)
    rospy.loginfo("  pose settle       = %.1fs", POSE_SETTLE_S)
    rospy.loginfo("  live cloud        = %s: %.1f Hz, one point per %.2f m, <= %d pts/frame",
                  myview_settings.cloud_quality(SETTINGS), CLOUD_HZ, CLOUD_VOXEL, CLOUD_MAX_POINTS)
    rospy.loginfo("  walls             = %s", "sent (%s)" % WALL_TOPIC if WALLS_TO_MYVIEW else "not sent (WALLS_TO_MYVIEW)")
    rospy.loginfo("  lidar's sight     = %s", "sent (%s)" % SIGHT_TOPIC if SIGHT_TO_MYVIEW else "not sent (SIGHT_TO_MYVIEW)")
    rospy.loginfo("  bridge_token      = %s",
                  "<set>" if BRIDGE_TOKEN else "<empty: relying on LAN-trust>")
    rospy.loginfo(
        "  offline buffer    = %s",
        f"on dir={OFFLINE_BUFFER_DIR} max={OFFLINE_BUFFER_MAX_BYTES} "
        + (
            f"cloud={OFFLINE_CLOUD_HZ}Hz/{OFFLINE_CLOUD_MAX_POINTS}pts"
            if OFFLINE_CLOUD_ENABLE else "pose-only (cloud dropped while offline)"
        )
        if OFFLINE_BUFFER_ENABLE else "off",
    )

    try:
        run_id = str(rospy.get_param("/run_id", ""))   # one per roscore, so one per container start
    except Exception:
        run_id = ""
    session = MapSession(
        DEVICE_ID, run_id,
        load=lambda: myview_settings.read_json(SESSION_FILE),
        save=lambda state: myview_settings.write_json(SESSION_FILE, state),
    )
    rospy.loginfo("  map session       = %s%s", session.current(),
                  " (the one this stack already had)" if session.resumed else "")

    # What waits for the WiFi scheme's server while 4G carries the public
    # one's is kept apart from it, under the same roof.
    lan_dir = os.path.join(OFFLINE_BUFFER_DIR, "lan")

    def offline_for(name: str) -> Optional[OfflineRingBuffer]:
        if not OFFLINE_BUFFER_ENABLE:
            return None
        root = lan_dir if name == "wifi" else OFFLINE_BUFFER_DIR
        try:
            offline = OfflineRingBuffer(
                root_dir=root,
                max_bytes=OFFLINE_BUFFER_MAX_BYTES,
                cloud_hz=OFFLINE_CLOUD_HZ,
                cloud_max_points=OFFLINE_CLOUD_MAX_POINTS,
            )
            st = offline.stats()
            rospy.loginfo(
                "[relay] offline buffer ready%s  bytes=%d pending=%s",
                f" ({name})" if name else "", st.bytes_on_disk,
                "yes" if offline.pending() else "no",
            )
            return offline
        except Exception as e:
            rospy.logwarn("[relay] offline buffer disabled — init failed: %s", e)
            return None

    if len(push) == 1:
        # No second sender now: what one left there waits for nobody.
        shutil.rmtree(lan_dir, ignore_errors=True)
    sender = Senders(Sender(offline=offline_for(name), way=way, name=name,
                            settings_reader=remote_settings.listen) for name, way in push)
    relay = Relay(sender, session)
    sid, reason, changed_at = session.snapshot()
    if session.resumed:
        # Only the relay restarted. The poses buffered while offline are of
        # this same map and still go out.
        sender.announce_session(sid, reason, changed_at)
    else:
        # The container restarts Point-LIO alongside the relay, so anything
        # left on disk belongs to a world frame the viewer can no longer
        # place. reset_session drops it and arms the announce for the first
        # connect.
        sender.reset_session(sid, reason, changed_at)
    sender.start()
    # entrypoint.sh's relay supervisor, when fix-routes has moved the uplink.
    signal.signal(signal.SIGUSR1,
                  lambda *_: threading.Thread(target=sender.moved, name="relay-reconnect", daemon=True).start())

    # Big queues on cloud so a brief WebSocket hiccup doesn't drop
    # frames the moment they arrive at the ROS bus.
    rospy.Subscriber(CLOUD_TOPIC, PointCloud2, relay.on_cloud, queue_size=8)
    rospy.Subscriber(IMU_TOPIC,   Imu,         relay.on_imu,   queue_size=200)
    rospy.Subscriber(ODOM_TOPIC,  Odometry,    relay.on_odom,  queue_size=20)
    rospy.Subscriber("/myview_relay/recalibrate", BoolMsg, relay.on_recalibrate, queue_size=1)
    # What changed, and (latched) all of it so far for a relay that starts later.
    rospy.Subscriber(WALL_TOPIC, StringMsg, relay.on_walls, queue_size=50)
    rospy.Subscriber(WALL_TOPIC + "/all", StringMsg, lambda m: relay.on_walls(m, True), queue_size=2)
    rospy.Subscriber(SIGHT_TOPIC, StringMsg, relay.on_sight, queue_size=10)

    heartbeat = StatusHeartbeat(sender, relay)
    heartbeat.start()

    try:
        rospy.spin()
    finally:
        rospy.loginfo("[relay] shutting down")
        heartbeat.stop()
        sender.stop()


if __name__ == "__main__":
    main()
