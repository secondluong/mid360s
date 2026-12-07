"""Tests for the map session name: python3 test_map_session.py (or pytest)."""

from map_session import MapSession


class Disk:
    def __init__(self):
        self.state = {}

    def load(self):
        return dict(self.state)

    def save(self, state):
        self.state = dict(state)


def test_a_restarted_relay_keeps_the_session():
    disk = Disk()
    a = MapSession("dev", "run-1", disk.load, disk.save, clock=lambda: 1000.0)
    assert not a.resumed and a.current() == "dev-1000-0"
    a.bump("pointlio-restart")
    a.seen("map-5-1", 742)
    a.save(force=True)
    # The uplink moved from WiFi to 4G an hour later: same roscore, same map.
    b = MapSession("dev", "run-1", disk.load, disk.save, clock=lambda: 4600.0)
    assert b.resumed and b.current() == "dev-1000-1" == a.current()
    assert b.snapshot()[1:] == a.snapshot()[1:]
    assert (b.frame, b.seq) == ("map-5-1", 742)
    # And it goes on counting from there.
    assert b.bump("recalibrate")[0] == "dev-1000-2"


def test_a_new_container_start_is_a_new_session():
    disk = Disk()
    a = MapSession("dev", "run-1", disk.load, disk.save, clock=lambda: 1000.0)
    b = MapSession("dev", "run-2", disk.load, disk.save, clock=lambda: 1300.0)
    assert not b.resumed and b.current() == "dev-1300-0" and (b.frame, b.seq) == (None, None)
    # So is another device id, and a relay that was not told which roscore it is under.
    assert not MapSession("other", "run-2", disk.load, disk.save, clock=lambda: 1400.0).resumed
    assert not MapSession("dev", "", disk.load, disk.save, clock=lambda: 1500.0).resumed
    assert a.current() != b.current()


def test_two_starts_in_the_same_second_of_a_stale_clock_get_two_names():
    disk = Disk()
    names = [MapSession("dev", "run-%d" % i, disk.load, disk.save, clock=lambda: 1000.0).current() for i in range(3)]
    assert names == ["dev-1000-0", "dev-1001-0", "dev-1002-0"], names
    # A clock that went back (NTP had put it forward, then the power went) is still behind the last name.
    assert MapSession("dev", "run-9", disk.load, disk.save, clock=lambda: 400.0).current() == "dev-1003-0"


def test_nothing_on_disk_and_a_disk_that_fails_are_both_fine():
    assert MapSession("dev", "run-1").current().startswith("dev-")
    assert not MapSession("dev", "run-1", lambda: {"session": 3, "runId": "run-1"}, None).resumed

    def broken(_state):
        raise OSError("read-only file system")

    s = MapSession("dev", "run-1", dict, broken, clock=lambda: 1000.0)
    assert s.bump("recalibrate")[0] == "dev-1000-1"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
