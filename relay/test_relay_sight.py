"""Tests for what the relay tells MyView of the lidar's sight (smoke):
python3 test_relay_sight.py (in the container, with ROS's setup sourced)."""

import json
import os
import struct
from unittest.mock import patch

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField

os.environ["FIX_ROUTES"] = "false"

import relay  # noqa: E402
from map_session import MapSession  # noqa: E402


class Sender:
    def __init__(self):
        self.texts, self.greeting = [], None

    def post_text(self, txt):
        self.texts.append(json.loads(txt))
        return True

    def post_sight(self, reader):
        for text in reader():
            self.post_text(text)

    def reset_session(self, *_):
        pass


class Said:
    def __init__(self, **said):
        self.data = json.dumps(said)


def a_relay(frame="map-1-0"):
    r = relay.Relay(Sender(), MapSession("dev"))
    r._odom_frame = frame
    return r, r.sender.texts


def test_smoke_is_told_as_it_comes_every_second_while_it_lasts_and_as_it_goes():
    r, sent = a_relay()
    clock = [1000.0]
    relay.time.monotonic, was = (lambda: clock[0]), relay.time.monotonic
    try:
        for _ in range(25):                                   # 25 s of seeing: told at once, and twice more
            r.on_sight(Said(state="clear", frame="map-1-0", t=5.0, far=9000))
            clock[0] += 1.0
        assert [m["state"] for m in sent] == ["clear"] * 3
        assert sent[0] == {"type": "sight", "v": 1, "session": r.session.current(), "state": "clear", "t": 5.0, "far": 9000}
        del sent[:]
        for i in range(5):                                    # into the smoke: at once, and every second
            r.on_sight(Said(state="blind", frame="map-1-0", t=6.0, far=0, at=[1.0, 2.0, 0.5], seconds=i, steps=2 * i,
                            walked=1.5 * i))
            clock[0] += 1.0
        assert [m["state"] for m in sent] == ["blind"] * 5 and sent[-1]["at"] == [1.0, 2.0, 0.5]
        assert sent[-1]["seconds"] == 4 and sent[-1]["steps"] == 8 and sent[-1]["walked"] == 6.0
        assert "frame" not in sent[-1] and sent[-1]["session"] == r.session.current()
        r.on_sight(Said(state="finding", frame="map-1-0", t=7.0, far=8000, at=[1.0, 2.0, 0.5], seconds=5, steps=10,
                        walked=7.5, out=0.5))
        clock[0] += 0.3
        last = {"found": True, "seconds": 5, "steps": 10, "walked": 7.5, "off": 3.2, "ago": 0}
        r.on_sight(Said(state="clear", frame="map-1-0", t=8.0, far=8000, last=last))     # out: told at once
        assert [m["state"] for m in sent[5:]] == ["finding", "clear"] and sent[-1]["last"] == last
        assert sent[5]["out"] == 0.5
    finally:
        relay.time.monotonic = was


def test_quality_is_forwarded_even_if_clear_and_expires_on_reconnect():
    r, sent = a_relay()
    q = dict(level="tracking", reason="local", horizontal="lio", vertical="lio", heading="relative")
    for _ in range(2):
        r.on_sight(Said(state="clear", frame="map-1-0", t=relay.time.time(), quality=q))
    assert [m["quality"] for m in sent] == [q, q]
    r._odom_frame = "map-2-0"
    assert json.loads(r.sender.greeting()[0])["quality"]["level"] == "lost"
    r._odom_frame = "map-1-0"
    r._sight["t"] -= 4
    assert json.loads(r.sender.greeting()[0])["quality"]["reason"] == "stale"


def test_stalled_sight_expires_on_a_live_link_once_then_recovers():
    r, sent = a_relay()
    q = dict(level="tracking", reason="local", horizontal="lio", vertical="lio", heading="relative")
    with patch.object(relay.time, "time", return_value=100.0):
        r.on_sight(Said(state="blind", frame=r._odom_frame, t=100., at=[1, 2, 3], pdr={}, quality=q))
        r.expire_sight()
        assert len(sent) == 1 and sent[0]["at"] == [1, 2, 3]
    with patch.object(relay.time, "time", return_value=104.0):
        r.expire_sight()
        r.expire_sight()
        assert len(sent) == 2 and sent[-1]["quality"]["reason"] == "stale"
        assert "at" not in sent[-1] and "pdr" not in sent[-1]
        r.on_sight(Said(state="clear", frame=r._odom_frame, t=104., quality=q))
        assert sent[-1]["quality"] == q


def test_cloud_field_order_invalid_points_and_padding():
    r, _ = a_relay()
    for big, fmt in ((True, ">"), (False, "<")):
        msg = PointCloud2(height=2, width=2, point_step=48, row_step=100, is_bigendian=big)
        msg.fields = [PointField(n, i*4, PointField.FLOAT32, 1) for i, n in enumerate("xyz")]
        msg.fields += [PointField("ring", 12, PointField.UINT16, 1),
                       PointField("intensity", 32, PointField.FLOAT32, 1),
                       PointField("time", 36, PointField.FLOAT32, 1)]
        def point(x):
            return struct.pack(fmt+"fffH18xff8x", x, 2., 3., 4, 11., .25)
        msg.data = point(1.)+point(float("inf"))+b"pad!"+point(float("nan"))+point(5.)+b"pad!"
        actual = r._encode_cloud(msg)
        assert actual == relay.encoder.encode_cloud_from_arrays(
            stamp=0., frame_id=r._cloud_frame_id, ring_num=5, dirty_pct=0.,
            xyz=np.array([[1, 2, 3], [5, 2, 3]], np.float32),
            intensity=np.full(2, 11., np.float32), time=np.full(2, .25, np.float32),
            ring=np.full(2, 4., np.float32))
        msg.data = msg.data[:80]
        with np.testing.assert_raises((TypeError, ValueError)):
            r._encode_cloud(msg)


def test_a_myview_that_connects_is_told_how_it_is_now():
    r, sent = a_relay()
    assert r.sender.greeting() == []                          # nothing said yet, nothing to tell
    pdr = {"status": "estimate", "path": [[1, 2, 0.5], [4, 2, 0.5]]}
    r.on_sight(Said(state="blind", frame="map-1-0", t=6.0, far=0, at=[1.0, 2.0, 0.5], seconds=40,
                    steps=50, walked=30.0, pdr=pdr))
    (told,) = [json.loads(t) for t in r.sender.greeting()]
    assert told["type"] == "sight" and told["state"] == "blind" and told["seconds"] == 40
    assert told["pdr"] == pdr and told["at"] == [1.0, 2.0, 0.5]


def test_a_place_in_another_map_is_not_passed_on():
    r, sent = a_relay(frame="map-2-0")
    r.on_sight(Said(state="blind", frame="map-1-0", t=6.0, far=0, at=[1.0, 2.0, 0.5], seconds=1, steps=0,
                    walked=0.0, pdr={"status": "estimate", "path": [[1, 2, 0.5]]}))
    assert sent[-1]["state"] == "blind" and "at" not in sent[-1] and "pdr" not in sent[-1]


def test_what_is_not_a_sight_is_left_and_the_switch_keeps_it_from_myview():
    r, sent = a_relay()
    for bad in ("not json", "[1, 2]", '{"state": "foggy"}', "{}"):
        r.on_sight(type("M", (), {"data": bad}))
    assert sent == [] and r.sender.greeting() == []
    relay.SIGHT_TO_MYVIEW, was = False, relay.SIGHT_TO_MYVIEW
    try:
        r.on_sight(Said(state="blind", frame="map-1-0", t=6.0, far=0))
        assert sent == [] and r.sender.greeting() == []
    finally:
        relay.SIGHT_TO_MYVIEW = was


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
