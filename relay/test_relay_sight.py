"""Tests for what the relay tells MyView of the lidar's sight (smoke):
python3 test_relay_sight.py (in the container, with ROS's setup sourced)."""

import json
import os

os.environ["FIX_ROUTES"] = "false"

import relay  # noqa: E402
from map_session import MapSession  # noqa: E402


class Sender:
    def __init__(self):
        self.texts, self.greeting = [], None

    def post_text(self, txt):
        self.texts.append(json.loads(txt))
        return True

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
