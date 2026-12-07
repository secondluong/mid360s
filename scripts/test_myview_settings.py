"""Tests for the settings page's values: python3 test_myview_settings.py (or pytest)."""

import os
import tempfile
import time

import myview_settings as ms

for name in ("CLOUD_OUT_VOXEL_M", "RELAY_CLOUD_HZ", "RELAY_CLOUD_MAX_POINTS"):   # .env may set them otherwise
    os.environ.pop(name, None)
BASE = dict(ms.env_defaults(), host="10.0.0.2", enabled=True)


def test_a_named_quality_is_its_three_numbers():
    for name, numbers in ms.CLOUD_QUALITY.items():
        # The page sends the numbers it shows along with the name: the name wins.
        s, errors = ms.merge({"cloudQuality": name, "cloudHz": "19", "cloudMaxPoints": "777", "cloudVoxel": "1"}, BASE)
        assert not errors
        assert {k: s[k] for k in numbers} == numbers
        assert s["cloudQuality"] == name


def test_the_qualities_send_more_each_than_the_one_before():
    # Points a second, by what a scan in a flat holds (measured: 413 / 987 / 1286 at 0.4 / 0.2 / 0 m).
    held = {0.4: 413, 0.2: 987, 0.0: 1286}
    rates = [held[q["cloudVoxel"]] * q["cloudHz"] for q in ms.CLOUD_QUALITY.values()]
    assert list(ms.CLOUD_QUALITY) == ["smooth", "standard", "high", "ultra"]
    assert rates == sorted(rates) and len(set(rates)) == len(rates)


def test_custom_takes_the_numbers_as_typed():
    s, errors = ms.merge({"cloudQuality": "custom", "cloudHz": "3", "cloudMaxPoints": "1500", "cloudVoxel": "0.25"}, BASE)
    assert not errors
    assert (s["cloudHz"], s["cloudMaxPoints"], s["cloudVoxel"], s["cloudQuality"]) == (3.0, 1500, 0.25, "custom")
    # Numbers that are a named quality's are that quality.
    s, _ = ms.merge({"cloudQuality": "custom", **ms.CLOUD_QUALITY["high"]}, BASE)
    assert s["cloudQuality"] == "high"


def test_settings_saved_before_there_were_qualities():
    # myview.json as the page wrote it before: no voxel, no quality. It was sending one point per 0.4 m at 5 Hz.
    old = {"enabled": True, "host": "10.0.0.2", "port": 3000, "cloudHz": 5.0, "cloudMaxPoints": 8000}
    s, errors = ms.merge(old, ms.env_defaults())
    assert not errors
    assert s["cloudVoxel"] == 0.4 and s["cloudQuality"] == "standard"
    # An older page (or a script) that only knows the two numbers still sets them.
    s, errors = ms.merge({"cloudHz": 2, "cloudMaxPoints": 4000}, s)
    assert not errors and (s["cloudHz"], s["cloudMaxPoints"], s["cloudQuality"]) == (2.0, 4000, "custom")


def test_what_cannot_be_sent_is_refused():
    for update, field in (({"cloudQuality": "4k"}, "cloudQuality"),
                          ({"cloudVoxel": "0.01"}, "cloudVoxel"), ({"cloudVoxel": "3"}, "cloudVoxel"),
                          ({"cloudVoxel": "x"}, "cloudVoxel"), ({"cloudHz": "50"}, "cloudHz")):
        s, errors = ms.merge(update, BASE)
        assert field in errors, update
        assert {k: s[k] for k in ("cloudHz", "cloudMaxPoints", "cloudVoxel")} == \
            {k: BASE[k] for k in ("cloudHz", "cloudMaxPoints", "cloudVoxel")}
    s, errors = ms.merge({"cloudVoxel": 0}, BASE)       # 0: every point of the scan
    assert not errors and s["cloudVoxel"] == 0


def test_the_relay_starts_again_when_the_quality_changes():
    a, _ = ms.merge({"cloudQuality": "standard"}, BASE)
    b, _ = ms.merge({"cloudQuality": "high"}, BASE)
    assert ms.signature(a) != ms.signature(b)
    assert ms.signature(a) == ms.signature(ms.merge({"cloudQuality": "standard"}, a)[0])


def test_the_page_is_told_the_qualities():
    assert ms.public_view(BASE)["cloudQualities"] == ms.CLOUD_QUALITY


def _a_board(d, **env):
    """The settings dir, the bags and the ride logs of a board, under d."""
    was = {k: os.environ.get(k) for k in ("MYVIEW_SETTINGS_DIR", "LIDAR_BAG_DIR", "RECORD_TEST_LOG_DIR", "RECORD_TEST", "LIDAR_BAG_MINUTES")}
    os.environ.update(MYVIEW_SETTINGS_DIR=os.path.join(d, "settings"), LIDAR_BAG_DIR=os.path.join(d, "bags"),
                      RECORD_TEST_LOG_DIR=os.path.join(d, "logs"), RECORD_TEST="false", LIDAR_BAG_MINUTES="40", **env)
    for sub in ("settings", "bags/keep/walk1", "logs"):
        os.makedirs(os.path.join(d, sub))
    return was


def _back(was):
    for k, v in was.items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def _file(d, name, size, age):
    full = os.path.join(d, name)
    with open(full, "wb") as f:
        f.write(b"x" * size)
    t = time.time() - age
    os.utime(full, (t, t))
    return full


def test_the_record_box_is_what_env_says_until_it_is_touched():
    with tempfile.TemporaryDirectory() as d:
        was = _a_board(d)
        try:
            assert ms.record_on() is False
            os.environ["RECORD_TEST"] = "true"
            assert ms.record_on() is True
            ms.set_record(False)                      # unticked on the page: .env no longer says
            assert ms.record_on() is False
            assert open(ms.path(ms.RECORD)).read() == "0\n"       # entrypoint.sh and map_frame.py read this
            os.environ["RECORD_TEST"] = "false"
            ms.set_record(True)
            assert ms.record_on() is True and open(ms.path(ms.RECORD)).read() == "1\n"
            assert os.listdir(ms.settings_dir()) == [ms.RECORD]     # no temporary file left
        finally:
            _back(was)


def test_clearing_the_test_data_leaves_what_is_being_written_and_what_was_put_aside():
    with tempfile.TemporaryDirectory() as d:
        was = _a_board(d)
        try:
            bags, logs = os.path.join(d, "bags"), os.path.join(d, "logs")
            old = [_file(bags, "walk_2026-12-07-07-50-14_19.bag", 3000, 500),
                   _file(bags, "walk_2026-12-06-01-00-00_3.bag.active", 200, 90000),     # left by a run that was cut off
                   _file(bags, "walk_2026-12-07-08-00-14_0.bag", 1000, 2),               # closed, a moment ago
                   _file(logs, "ride-1796628648.csv", 700, 4000)]
            busy = [_file(bags, "walk_2026-12-07-08-01-14_1.bag.active", 500, 0.5),
                    _file(logs, "ride-1796646081.csv", 50, 1)]
            aside = [_file(bags, "keep/walk1/walk_0.bag", 9000, 7000), _file(bags, "keep/note.txt", 10, 7000)]
            other = [_file(bags, "README", 5, 9000), _file(logs, "notes.txt", 5, 9000)]
            ms.set_record(True)
            v = ms.record_view()
            assert (v["on"], v["recording"], v["files"], v["bytes"]) == (True, True, 6, 5450), v
            assert (v["keptFiles"], v["keptBytes"], v["minutes"]) == (2, 9010, 40) and v["freeBytes"] > 0, v

            done = ms.clear_test_data()
            assert done == {"removed": 4, "freedBytes": 4900, "busy": 2}, done
            assert not any(map(os.path.exists, old)) and all(map(os.path.exists, busy + aside + other))
            v = ms.record_view()
            assert (v["files"], v["bytes"], v["keptFiles"], v["recording"]) == (2, 550, 2, True), v

            done = ms.clear_test_data(kept=True)
            assert done == {"removed": 2, "freedBytes": 9010, "busy": 2}, done
            assert all(map(os.path.exists, busy + other)) and os.listdir(os.path.join(bags, "keep")) == []

            # Unticked: rosbag has closed its bag and the ride log is no longer written to.
            ms.set_record(False)
            os.rename(busy[0], busy[0][:-len(".active")])
            t = time.time() - 60
            os.utime(busy[1], (t, t))
            v = ms.record_view()
            assert (v["on"], v["recording"], v["files"]) == (False, False, 2), v
            assert ms.clear_test_data() == {"removed": 2, "freedBytes": 550, "busy": 0}
            assert ms.record_view()["files"] == 0 and all(map(os.path.exists, other))
            assert ms.clear_test_data(kept=True) == {"removed": 0, "freedBytes": 0, "busy": 0}     # nothing there: no harm
        finally:
            _back(was)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
