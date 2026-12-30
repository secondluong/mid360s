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
    # Older saved settings can still specify only the two numbers.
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


def test_local_push_changes_preserve_myview_settings():
    with tempfile.TemporaryDirectory() as d:
        was = _a_board(d)
        try:
            cloud = dict(cloudQuality="custom", cloudHz=7, cloudVoxel=0.25, cloudMaxPoints=12000)
            _, errors = ms.save(dict(BASE, **cloud))
            assert not errors
            ms.set_record(True)
            stale = dict(host="10.0.0.3", recordTest=False, cloudQuality="smooth", **ms.CLOUD_QUALITY["smooth"])
            local = ms.local_push_fields(stale)
            assert local == {"host": "10.0.0.3"}
            saved, errors = ms.save(local)
            assert not errors and saved["host"] == local["host"]
            assert {k: saved[k] for k in cloud} == cloud and ms.record_on()
            assert set(ms.public_view(saved)).isdisjoint(set(cloud) | {"cloudQualities", "recordTest"})
        finally:
            _back(was)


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


def test_recording_uses_env_until_myview_changes_it():
    with tempfile.TemporaryDirectory() as d:
        was = _a_board(d)
        try:
            assert ms.record_on() is False
            os.environ["RECORD_TEST"] = "true"
            assert ms.record_on() is True
            ms.set_record(False)                      # MyView now overrides the default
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


# ── the two schemes: the public server by 4G, the hotspot's by WiFi ──

BOTH = dict(BASE, host="115.28.146.55", lanHost="192.168.1.100", wifiSsid="van", wifiPsk="12345678", via="both")


def test_each_uplink_has_its_server():
    s, errors = ms.merge({"host": "115.28.146.55", "port": "3000", "lanHost": "192.168.1.100:3100",
                          "wifiSsid": " 指挥车 ", "wifiPsk": "pass word!"}, BASE)
    assert not errors, errors
    assert (s["lanHost"], s["lanPort"], s["wifiSsid"], s["wifiPsk"]) == ("192.168.1.100", 3100, "指挥车", "pass word!")
    assert ms.targets(s) == {"wifi": ("192.168.1.100", 3100), "4g": ("115.28.146.55", 3000)}
    assert ms.server_url(s, "wifi") == "ws://192.168.1.100:3100" and ms.server_url(s) == "ws://115.28.146.55:3000"
    # Settings saved before there were two: WiFi goes to the one server there is, as it did.
    old, errors = ms.merge({"enabled": True, "host": "115.28.146.55", "port": 3000, "via": "auto"}, ms.env_defaults())
    assert not errors and ms.targets(old) == {"wifi": ("115.28.146.55", 3000), "4g": ("115.28.146.55", 3000)}
    # Only the hotspot's server: nothing for 4G to push to.
    lan, errors = ms.merge({"host": "", "lanHost": "192.168.1.100"}, BASE)
    assert not errors and ms.targets(lan) == {"wifi": ("192.168.1.100", 3000), "4g": None} and ms.pushing(lan)
    assert ms.server_url(lan) == "ws://192.168.1.100:3000"


def test_both_at_once_takes_two_servers():
    s, errors = ms.merge({"via": "both"}, BOTH)
    assert not errors and ms.targets(s) == {"wifi": ("192.168.1.100", 3000), "4g": ("115.28.146.55", 3000)}
    for update, field in (({"lanHost": ""}, "lanHost"), ({"host": ""}, "host"), ({"lanHost": "115.28.146.55"}, "lanHost")):
        _, errors = ms.merge(update, BOTH)
        assert field in errors, (update, errors)
    # Not pushing, it is only what was typed so far.
    assert not ms.merge({"lanHost": "", "enabled": False}, BOTH)[1]
    for update, field in (({"via": "4g", "host": ""}, "host"), ({"via": "auto", "host": "", "lanHost": ""}, "host"),
                          ({"via": "wifi+4g"}, "via"), ({"lanHost": "300.1.1.1"}, "lanHost"), ({"lanPort": "0"}, "lanPort")):
        _, errors = ms.merge(update, BOTH)
        assert field in errors, (update, errors)
    # The hotspot's LAN may be the lidar's own 192.168.1.x: the two addresses taken there are not a server's.
    lidar = ms.load_lidar()
    for taken in (lidar["lidarIp"], lidar["pcIp"]):
        assert "lanHost" in ms.merge({"lanHost": taken}, BOTH)[1]


def test_the_hotspot_s_password_is_kept_when_none_is_typed():
    s, errors = ms.merge({"wifiSsid": "van", "wifiPsk": ""}, BOTH)        # as the page sends it, nothing typed
    assert not errors and s["wifiPsk"] == "12345678"
    s, errors = ms.merge({"wifiSsid": "van", "wifiPsk": "another-one"}, BOTH)
    assert not errors and s["wifiPsk"] == "another-one"
    s, errors = ms.merge({"wifiSsid": "truck", "wifiPsk": ""}, BOTH)      # another hotspot and no password: it has none
    assert not errors and (s["wifiSsid"], s["wifiPsk"]) == ("truck", "")
    s, errors = ms.merge({"wifiSsid": ""}, BOTH)
    assert not errors and (s["wifiSsid"], s["wifiPsk"]) == ("", "")
    for update, field in (({"wifiPsk": "short"}, "wifiPsk"), ({"wifiPsk": "x" * 64}, "wifiPsk"),
                          ({"wifiPsk": "密码密码密码密码"}, "wifiPsk"), ({"wifiSsid": "热" * 11}, "wifiSsid")):
        s, errors = ms.merge(update, BOTH)
        assert field in errors and (s["wifiSsid"], s["wifiPsk"]) == ("van", "12345678"), (update, errors)
    assert not ms.merge({"wifiPsk": "a" * 64}, BOTH)[1]                   # the key itself, 64 hex digits
    # The page is told there is one, not what it is.
    v = ms.public_view(BOTH)
    assert "wifiPsk" not in v and v["hasWifiPsk"] is True and "12345678" not in str(v)
    assert v["urls"] == {"wifi": "ws://192.168.1.100:3000", "4g": "ws://115.28.146.55:3000"}


def test_the_relay_is_not_started_anew_for_another_hotspot():
    with tempfile.TemporaryDirectory() as d:
        was = _a_board(d)
        try:
            saved, _ = ms.merge({}, BOTH)
            other, _ = ms.merge({"wifiSsid": "truck", "wifiPsk": "abcdefgh"}, saved)
            assert ms.signature(other) == ms.signature(saved)
            assert ms.signature(ms.merge({"lanPort": 3100}, saved)[0]) != ms.signature(saved)
            assert ms.signature(ms.merge({"via": "auto"}, saved)[0]) != ms.signature(saved)
            # It connects anew when the WiFi has another address, as it has on another hotspot.
            ms.write_json(ms.ROUTE, {"via": "wifi", "iface": "wlan0", "stamp": "wlan0@172.20.10.5"})
            a = ms.signature(saved)
            ms.write_json(ms.ROUTE, {"via": "wifi", "iface": "wlan0", "stamp": "wlan0@192.168.1.23"})
            b = ms.signature(saved)
            assert a != b and a.rsplit("|", 2)[0] == b.rsplit("|", 2)[0]
        finally:
            _back(was)


class _Net:
    """The board's two uplinks and what is reached over each, in place of ip(8) and the sockets."""

    WIFI = {"iface": "wlan0", "addr": "192.168.1.23", "prefix": 24}
    WAN = {"iface": "wwan0", "addr": "100.91.127.208", "prefix": 27}

    def __init__(self, wifi=True, wan=True, reach=("192.168.1.100",), internet=True):
        self.wifi, self.wan, self.reach, self.internet = wifi, wan, set(reach), internet
        self.routes = {}          # the /32s of the main table: ip -> (dev, via)
        self.was = {}

    def __enter__(self):
        for name in ("uplinks", "gateway", "_ip", "probe", "has_internet", "ensure_source_table", "drop_source_table"):
            self.was[name] = getattr(ms, name)
        ms.uplinks = lambda: {k: dict(v) for k, v in (("wifi", self.WIFI), ("wan", self.WAN)) if getattr(self, k)}
        ms.gateway = lambda dev, table, cache: {"wlan0": "192.168.1.1", "wwan0": "100.91.127.209"}[dev]
        ms.ensure_source_table = ms.drop_source_table = lambda *a: None
        ms.probe = lambda src, host, port, timeout=3.0: (
            (True, "", 3) if src == self.WIFI["addr"] and host in self.reach else (False, "连接超时", 3000))
        ms.has_internet = lambda src: self.internet and src == self.WAN["addr"]
        ms._ip = self._ip
        return self

    def __exit__(self, *_):
        for name, fn in self.was.items():
            setattr(ms, name, fn)

    def _ip(self, *args):
        if args[:2] == ("route", "replace"):
            self.routes[args[2].split("/")[0]] = (args[args.index("dev") + 1], args[args.index("via") + 1] if "via" in args else None)
        elif args[:2] == ("route", "del"):
            self.routes.pop(args[2].split("/")[0], None)
        return 0, ""

    def route(self, **settings):
        if settings:
            new, errors = ms.save(settings)
            assert not errors, errors
        return ms.select_route(force=True)


def test_both_at_once_sends_each_server_out_by_its_uplink():
    with tempfile.TemporaryDirectory() as d:
        was = _a_board(d)
        try:
            with _Net() as net:
                r = net.route(**BOTH)
                assert (r["via"], r["iface"], r["stamp"]) == ("both", "wlan0+wwan0", "wlan0@192.168.1.23+wwan0@100.91.127.208"), r
                # On the hotspot's LAN, straight out of the WiFi; the public one by 4G's router.
                assert net.routes == {"192.168.1.100": ("wlan0", None), "115.28.146.55": ("wwan0", "100.91.127.209")}
                assert r["legs"]["wifi"] == {"host": "192.168.1.100", "port": 3000, "ip": "192.168.1.100",
                                             "active": True, "iface": "wlan0", "addr": "192.168.1.23"}
                assert r["legs"]["4g"]["active"] and r["legs"]["4g"]["iface"] == "wwan0"
                assert ms.signature(ms.load()).endswith("|both|wlan0@192.168.1.23+wwan0@100.91.127.208")

                # Out of the hotspot's reach: 4G goes on as it was, and the WiFi's server is sent nowhere else.
                net.wifi = False
                r = net.route()
                assert (r["via"], r["iface"]) == ("4g", "wwan0") and not r["legs"]["wifi"]["active"], r
                assert net.routes == {"115.28.146.55": ("wwan0", "100.91.127.209")}
                assert "WiFi 未连接" in r["reason"] and "4G 推公网服务器" in r["reason"], r["reason"]
                # Back, and no 4G: the same the other way about.
                net.wifi, net.wan = True, False
                r = net.route()
                assert (r["via"], r["iface"]) == ("wifi", "wlan0") and net.routes == {"192.168.1.100": ("wlan0", None)}
                net.wifi = False
                r = net.route()
                assert r["via"] == "none" and net.routes == {} and r["stamp"] == ""
        finally:
            _back(was)


def test_auto_goes_from_the_hotspot_s_server_to_the_public_one_and_back():
    with tempfile.TemporaryDirectory() as d:
        was = _a_board(d)
        try:
            with _Net() as net:
                r = net.route(**dict(BOTH, via="auto"))
                assert (r["via"], r["host"], r["ip"]) == ("wifi", "192.168.1.100", "192.168.1.100"), r
                assert net.routes == {"192.168.1.100": ("wlan0", None)}
                net.reach.clear()                   # walked out of the hotspot's reach, the WiFi still up
                r = net.route()
                assert r["via"] == "wifi" and "再确认一次" in r["reason"]        # once is not yet out of reach
                r = net.route()
                assert (r["via"], r["host"]) == ("4g", "115.28.146.55"), r
                assert net.routes == {"115.28.146.55": ("wwan0", "100.91.127.209")}
                assert r["legs"]["4g"]["active"] and not r["legs"]["wifi"]["active"]
                net.reach.add("192.168.1.100")
                assert net.route()["via"] == "4g"
                r = net.route()
                assert r["via"] == "wifi" and net.routes == {"192.168.1.100": ("wlan0", None)}

                # Only the public server, as the board was before: over WiFi while that reaches it, by the hotspot's router.
                net.reach = {"115.28.146.55"}
                r = net.route(lanHost="")
                assert (r["via"], r["host"]) == ("wifi", "115.28.146.55") and net.routes == {"115.28.146.55": ("wlan0", "192.168.1.1")}
                net.wifi = False
                r = net.route()
                assert r["via"] == "4g" and net.routes == {"115.28.146.55": ("wwan0", "100.91.127.209")}

                # Only the hotspot's server: 4G has nowhere to push to.
                r = net.route(host="", lanHost="192.168.1.100")
                assert r["via"] == "none" and net.routes == {} and "都不可用" in r["reason"], r
                # Pushing nothing: nothing is sent anywhere by a route of ours.
                net.wifi = True
                net.reach = {"192.168.1.100"}
                assert net.route()["via"] == "wifi" and net.routes
                r = net.route(enabled=False)
                assert r["via"] == "none" and not r["enabled"] and net.routes == {}
        finally:
            _back(was)


def test_the_router_is_that_of_the_hotspot_the_wifi_is_on_now():
    """In the container there is no nmcli and, the WiFi not being the way to
    the internet, no default route to read the router from."""
    with tempfile.TemporaryDirectory() as d:
        was = _a_board(d)
        names = ("_ip", "_run", "_nameservers")
        kept = {n: getattr(ms, n) for n in names}
        answers = {"192.168.43.1"}                   # what is on the WiFi's link
        pinged = []

        def ip(*args):
            if "addr" in args:
                return 0, "3: wlan0    inet 192.168.43.7/24 brd 192.168.43.255 scope global dynamic wlan0\n"
            return 0, ""                             # no default route, no neighbours

        def run(args, timeout=5.0):
            if args[0] == "ping":
                pinged.append(args[-1])
                return (0 if args[-1] in answers else 1), ""
            return 127, ""                           # nmcli: not in the container

        ms._ip, ms._run, ms._nameservers = ip, run, lambda: ["172.20.10.1"]
        try:
            # The router of the hotspot it was on before is not this one's, and is not even tried.
            assert ms.gateway("wlan0", "101", {"wlan0": "172.20.10.1"}) == "192.168.43.1" and pinged == ["192.168.43.1"]
            # One of this network is, if it answers; else it is looked for.
            del pinged[:]
            answers.add("192.168.43.129")
            assert ms.gateway("wlan0", "101", {"wlan0": "192.168.43.129"}) == "192.168.43.129" and pinged == ["192.168.43.129"]
            answers.clear()
            assert ms.gateway("wlan0", "101", {"wlan0": "192.168.43.129"}) is None
            # What the host's helper had from NetworkManager goes before any guess...
            del pinged[:]
            ms.write_json(ms.WIFI_STATUS, {"t": time.time(), "iface": "wlan0", "addr": "192.168.43.7", "gw": "192.168.43.200"})
            assert ms.gateway("wlan0", "101", {"wlan0": "172.20.10.1"}) == "192.168.43.200" and not pinged
            # ... unless it is of the address the WiFi had before, or the helper has stopped.
            ms.write_json(ms.WIFI_STATUS, {"t": time.time(), "iface": "wlan0", "addr": "172.20.10.5", "gw": "172.20.10.1"})
            assert ms.gateway("wlan0", "101", {}) is None
            ms.write_json(ms.WIFI_STATUS, {"t": time.time() - 60, "iface": "wlan0", "addr": "192.168.43.7", "gw": "192.168.43.200"})
            assert ms.gateway("wlan0", "101", {}) is None
        finally:
            for n in names:
                setattr(ms, n, kept[n])
            _back(was)


def test_the_test_button_tries_each_uplink_s_own_server():
    with _Net() as net:
        t = ms.test_connection(BOTH)
        assert (t["wifi"]["ok"], t["wifi"]["host"], t["wan"]["ok"], t["wan"]["host"]) == (True, "192.168.1.100", False, "115.28.146.55")
        assert t["choice"] == "both" and t["wan"]["internet"] is True
        auto = dict(BOTH, via="auto")
        assert ms.test_connection(auto)["choice"] == "wifi"
        net.reach.clear()
        assert ms.test_connection(auto)["choice"] == "4g"
        only = dict(BOTH, via="auto", host="")
        t = ms.test_connection(only)
        assert t["wan"]["ok"] is None and t["choice"] == "none" and t["targets"]["4g"] is None, t
        assert ms.test_connection(dict(BOTH, host="", lanHost=""))["error"]


def test_the_page_is_told_what_came_of_the_hotspot():
    with tempfile.TemporaryDirectory() as d:
        was = _a_board(d)
        try:
            assert ms.wifi_view(BOTH) == {"ssid": "van", "hasPsk": True, "helper": False}      # nothing on the host is joining it
            ms.write_json(ms.WIFI_STATUS, {"t": time.time(), "state": "connected", "asked": "van", "active": "van",
                                           "iface": "wlan0", "addr": "192.168.1.23", "message": "已连上热点 van"})
            v = ms.wifi_view(BOTH)
            assert v["helper"] and (v["state"], v["active"], v["addr"]) == ("connected", "van", "192.168.1.23")
            ms.write_json(ms.WIFI_STATUS, {"t": time.time() - 60, "state": "connected", "active": "van"})
            assert ms.wifi_view(BOTH) == {"ssid": "van", "hasPsk": True, "helper": False}      # it stopped a minute ago
        finally:
            _back(was)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
