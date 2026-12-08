"""Tests for what the relay's sender does with the poses when the connection
goes: python3 test_sender.py (in the container, with ROS's setup sourced).

MyView draws the device's path through the poses as they arrive and leaves a
piece out where two in turn are more than 2 m apart, so every pose has to
arrive, and in the order they were made."""

import json
import os
import tempfile
import time

os.environ["FIX_ROUTES"] = "false"

import relay  # noqa: E402
from offline_buffer import OfflineRingBuffer  # noqa: E402


class Link:
    """The way to MyView. Up, what is sent arrives. Down, it piles up in the
    socket's buffer, room for `room` bytes, and then a send times out."""

    def __init__(self, room=20000):
        self.up = True
        self.room = room
        self.arrived = []          # the texts MyView has had, as they came
        self.sockets = 0

    def connect(self, *_, **__):
        if not self.up:
            raise OSError("no route to host")
        self.sockets += 1
        return Socket(self)

    def poses(self):
        return [json.loads(t)["i"] for t in self.arrived if '"type":"pose"' in t]


class Socket:
    def __init__(self, link):
        self.link = link
        self.sock = self
        self.waiting = []          # sent, and not arrived
        self.shut = False

    def _send(self, payload):
        if self.shut:
            raise BrokenPipeError("shut down")
        if self.link.up:
            if isinstance(payload, str):
                self.link.arrived.append(payload)
            return
        if sum(len(p) for p in self.waiting) + len(payload) > self.link.room:
            raise TimeoutError("timed out")
        self.waiting.append(payload)

    send = send_binary = _send

    def unacked(self):
        return sum(len(p) for p in self.waiting)

    def shutdown(self, *_):
        self.shut = True

    def close(self, *_, **__):
        self.shut = True


def pose(i):
    return '{"type":"pose","i":%d,"p":[%.1f,0,0]}' % (i, 0.1 * i)


IMU = '{"type":"imu","a":[0.0,0.0,9.8],"g":[0.0,0.0,0.0],"stamp":1796689264.123456}'


def sender(link, root):
    relay.websocket.create_connection = link.connect
    relay.Sender._unacked = staticmethod(lambda ws: ws.unacked())
    s = relay.Sender(offline=OfflineRingBuffer(root_dir=root, max_bytes=1 << 20))
    s.start()
    wait(lambda: s.connected)
    return s


def wait(what, seconds=5.0):
    until = time.time() + seconds
    while not what():
        assert time.time() < until, "waited %.0f s for it" % seconds
        time.sleep(0.01)


def walk(s, first, count, clouds=False):
    """A second of the device a tenth of it at a time: a pose, twenty of the IMU, a cloud every other."""
    for i in range(first, first + count):
        s.post_text(pose(i))
        for _ in range(20):
            s.post_text(IMU)
        if clouds and i % 2 == 0:
            s.post_binary(b"c" * 600)
        time.sleep(0.004)
    return first + count


def in_order_and_all(link, count):
    got = link.poses()
    assert sorted(set(got)) == list(range(count)), "missing: %s" % sorted(set(range(count)) - set(got))
    # Each for the first time after all before it; one sent twice comes again in its run.
    first = [i for k, i in enumerate(got) if i not in got[:k]]
    assert first == list(range(count)), first
    return got


def test_a_dead_link_loses_no_pose():
    """What was in the socket when the link died is sent again, then what was
    made while there was none, then what is made now."""
    with tempfile.TemporaryDirectory() as root:
        link = Link()
        s = sender(link, root)
        n = walk(s, 0, 30, clouds=True)
        wait(lambda: len(link.poses()) == 30)
        link.up = False                      # out of the WiFi's reach
        n = walk(s, n, 60, clouds=True)      # into the socket's buffer, then a send times out
        wait(lambda: not s.connected)
        assert len(link.poses()) == 30
        n = walk(s, n, 40, clouds=True)      # nothing to connect to
        link.up = True
        wait(lambda: s.connected)
        n = walk(s, n, 30, clouds=True)
        wait(lambda: n - 1 in link.poses() and not s._behind)
        got = in_order_and_all(link, n)
        assert len(got) - n < 20, "sent twice: %d" % (len(got) - n)     # the margin, not the walk again
        assert link.sockets == 2
        s.stop()


def test_a_moved_uplink_is_a_new_connection_and_no_pose_lost():
    with tempfile.TemporaryDirectory() as root:
        link = Link(room=1 << 20)            # the buffer never fills: nothing fails by itself
        s = sender(link, root)
        n = walk(s, 0, 20)
        link.up = False
        n = walk(s, n, 30)
        assert s.connected and len(link.poses()) == 20
        link.up = True                       # 4G is there; fix-routes has moved the route
        s.reconnect()
        n = walk(s, n, 20)
        wait(lambda: n - 1 in link.poses() and not s._behind)
        in_order_and_all(link, n)
        assert link.sockets == 2
        s.stop()


def test_a_moved_uplink_with_nothing_lost_sends_nothing_twice():
    with tempfile.TemporaryDirectory() as root:
        link = Link()
        s = sender(link, root)
        n = walk(s, 0, 20)
        wait(lambda: len(link.poses()) == 20)
        s.reconnect()
        n = walk(s, n, 20)
        wait(lambda: n - 1 in link.poses() and not s._behind)
        assert link.poses() == list(range(n))
        s.stop()


def test_clouds_do_not_push_poses_out_of_the_queue():
    """The sender stuck in a send, the queue fills in a tenth of a second.
    The oldest cloud makes room for a new one; it used to be the oldest of
    anything."""
    with tempfile.TemporaryDirectory() as root:
        link = Link()
        s = sender(link, root)
        s._stop.set()                        # the sender sends nothing more
        s.thread.join(2.0)
        s._q.queue.clear()
        s.post_text(pose(0))
        s.post_binary(b"a" * 600)
        s.post_text(pose(1))
        while not s._q.full():
            s._q.put_nowait(("bin", b"b" * 600))
        for _ in range(40):
            s.post_binary(b"c" * 600)
        kept = [json.loads(p)["i"] for k, p in s._q.queue if k == "txt"]
        assert kept == [0, 1], kept
        assert (b"a" * 600) not in [p for k, p in s._q.queue if k == "bin"]


def test_what_is_queued_when_the_relay_stops_is_for_the_next_one():
    with tempfile.TemporaryDirectory() as root:
        link = Link()
        s = sender(link, root)
        s._stop.set()
        s.thread.join(2.0)
        s._q.queue.clear()
        for i in range(5):
            s.post_text(pose(i))
        s.stop()
        link.arrived.clear()
        s = sender(link, root)               # new settings: the supervisor starts another
        wait(lambda: len(link.poses()) == 5)
        n = walk(s, 5, 10)
        wait(lambda: n - 1 in link.poses())
        assert link.poses() == list(range(n))
        s.stop()


if __name__ == "__main__":
    test_a_dead_link_loses_no_pose()
    test_a_moved_uplink_is_a_new_connection_and_no_pose_lost()
    test_a_moved_uplink_with_nothing_lost_sends_nothing_twice()
    test_clouds_do_not_push_poses_out_of_the_queue()
    test_what_is_queued_when_the_relay_stops_is_for_the_next_one()
    print("sender self-tests passed")
