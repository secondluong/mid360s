"""Tests for joining the board's WiFi to the settings page's hotspot:
python3 test_wifi_hotspot.py (or pytest). NetworkManager is played by Nm below."""

import os
import tempfile

import myview_settings as ms
import wifi_hotspot as wh


class Nm:
    """As much of NetworkManager as nmcli is asked for: one WiFi, the hotspots
    in its reach, the profiles, and which of them it is up on."""

    def __init__(self, reach, own=("office", "office-pass")):
        self.reach = dict(reach)                  # ssid -> (security as nmcli lists it, password)
        self.profiles = {}                        # name -> {"ssid", "psk", "key-mgmt", ...}
        self.up = None                            # the profile the WiFi is up on
        self.stale = {}                           # ssid -> security: listed still, and gone
        self.calls = []
        self.scans = 0
        if own:
            self.profiles["own"] = {"ssid": own[0], "psk": own[1]}
            self.up = "own" if own[0] in self.reach else None

    @property
    def on(self):
        return self.profiles[self.up]["ssid"] if self.up else None

    def _fall_back(self):
        """Nothing is up: NetworkManager brings up what it can by itself."""
        self.up = None
        for name, p in sorted(self.profiles.items(), key=lambda kv: -int(kv[1].get("connection.autoconnect-priority", 0))):
            if p["ssid"] in self.reach and self.reach[p["ssid"]][1] == p.get("psk", ""):
                self.up = name
                return

    def __call__(self, args, timeout=15.0):
        self.calls.append(args)
        a = args[1:]
        if a[-2:] == ["device", "status"]:
            return 0, "wlan0:wifi\nlidar0:ethernet\n", ""
        if a[-2:] == ["RUNNING", "general"]:
            return 0, "running\n", ""
        if a[:2] == ["-g", "IP4.GATEWAY"]:
            return 0, "\n", ""                    # never-default: NetworkManager names none
        if a[:2] == ["-g", "DHCP4.OPTION"]:
            return 0, ("ip_address = 192.168.43.7 | routers = 192.168.43.1 | subnet_mask = 255.255.255.0\n" if self.up else "\n"), ""
        if "list" in a:
            self.scans += a[-1] == "auto"
            esc = lambda t: t.replace("\\", "\\\\").replace(":", "\\:")     # noqa: E731
            listed = dict(self.stale, **{ssid: sec for ssid, (sec, _) in self.reach.items()})
            return 0, "".join("%s:%s:%s\n" % ("*" if ssid == self.on else " ", esc(ssid), sec)
                              for ssid, sec in listed.items()), ""
        if a[-2:] == ["connection", "show"]:
            return 0, "".join(name + "\n" for name in self.profiles), ""
        if a[:2] == ["connection", "delete"]:
            self.profiles.pop(a[-1])
            if self.up == a[-1]:
                self._fall_back()
            return 0, "", ""
        if a[:2] == ["connection", "add"]:
            pairs = dict(zip(a[2::2], a[3::2]))
            self.profiles[pairs["con-name"]] = dict(pairs, psk=pairs.get("wifi-sec.psk", ""))
            return 0, "", ""
        if a[2:4] == ["connection", "up"]:
            p = self.profiles[a[a.index("id") + 1]]
            if p["ssid"] in self.reach and self.reach[p["ssid"]][1] == p["psk"]:
                self.up = a[a.index("id") + 1]
                return 0, "", ""
            self._fall_back()           # the WiFi was taken down for the attempt
            # nmcli 1.36's own words, as it said them on the board.
            hint = "Hint: use 'journalctl -xe NM_CONNECTION=272dcb87-0b98 + NM_DEVICE=wlan0' to get more details.\n"
            if p["ssid"] not in self.reach:
                return 4, "", "Error: Connection activation failed: The Wi-Fi network could not be found\n" + hint
            return 4, "", ("Warning: password for '802-11-wireless-security.psk' not given in 'passwd-file' "
                           "and nmcli cannot ask without '--ask' option.\n"
                           "Error: Connection activation failed: Secrets were required, but not provided\n" + hint)
        raise AssertionError("nmcli asked what Nm does not play: %s" % args)

    def did(self, *words):
        return [c for c in self.calls if all(w in c for w in words)]


class Board:
    def __init__(self, nm, **settings):
        self.dir = tempfile.TemporaryDirectory()
        self.was = os.environ.get("MYVIEW_SETTINGS_DIR")
        os.environ["MYVIEW_SETTINGS_DIR"] = self.dir.name
        for name in ("LAN_INTERFACE", "WIFI_HOTSPOT_INTERFACE"):
            os.environ.pop(name, None)
        self.now = [1000.0]
        self.nm = nm
        self.save(**settings)
        self.start()

    def start(self):
        """The service, started (again)."""
        self.hotspot = wh.Hotspot(nmcli=self.nm, clock=lambda: self.now[0])
        self.hotspot.address = lambda dev: "192.168.43.7" if self.nm.up else ""

    def save(self, **settings):
        new, errors = ms.save(settings)
        assert not errors, errors

    def step(self, after=3.0):
        self.now[0] += after
        return self.hotspot.step()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        os.environ.pop("MYVIEW_SETTINGS_DIR") if self.was is None else os.environ.__setitem__("MYVIEW_SETTINGS_DIR", self.was)
        self.dir.cleanup()


VAN = {"van": ("WPA2", "12345678"), "office": ("WPA2", "office-pass")}


def test_the_hotspot_in_reach_is_joined_and_then_left_alone():
    nm = Nm(VAN)
    with Board(nm, wifiSsid="van", wifiPsk="12345678") as b:
        st = b.step()
        assert (st["state"], st["active"], st["addr"], st["iface"]) == ("connected", "van", "192.168.43.7", "wlan0"), st
        p = nm.profiles[wh.PROFILE]
        assert (p["ssid"], p["wifi-sec.psk"], p["wifi-sec.key-mgmt"], p["ifname"]) == ("van", "12345678", "wpa-psk", "wlan0")
        # Ahead of the board's own, and not the way to the internet: that is 4G.
        assert p["connection.autoconnect-priority"] == "200" and p["ipv4.never-default"] == "yes"
        assert nm.profiles["own"] == {"ssid": "office", "psk": "office-pass"}       # the board's own is as it was
        # From here on nothing is changed, and nothing is looked for: a scan is off the channel the push is on.
        calls, scans = len(nm.did("connection", "add")) + len(nm.did("connection", "up")), nm.scans
        for _ in range(20):
            assert b.step()["state"] == "connected"
        assert len(nm.did("connection", "add")) + len(nm.did("connection", "up")) == calls == 2 and nm.scans == scans
        # Nor when the service is started again with the WiFi on the hotspot.
        b.start()
        assert b.step()["state"] == "connected" and not nm.did("connection", "delete") and len(nm.did("connection", "add")) == 1


def test_out_of_reach_the_wifi_stays_where_it_is_until_the_hotspot_is_seen():
    nm = Nm({"office": VAN["office"]})
    with Board(nm, wifiSsid="van", wifiPsk="12345678") as b:
        for _ in range(12):
            st = b.step()
            assert (st["state"], st["active"]) == ("absent", "office") and "没有搜到热点 van" in st["message"], st
        assert not nm.did("connection", "up")               # never taken down to try
        assert 2 <= nm.scans <= 3                           # looked for every SCAN_S, not at every look
        nm.reach["van"] = VAN["van"]
        st = b.step(after=wh.SCAN_S)
        assert (st["state"], st["active"]) == ("connected", "van"), st


def test_a_wrong_password_is_said_and_not_tried_over_and_over():
    nm = Nm(VAN)
    with Board(nm, wifiSsid="van", wifiPsk="wrong-one") as b:
        st = b.step()
        assert (st["state"], st["active"]) == ("failed", "office") and "密码不对" in st["message"], st      # back on what it had
        for _ in range(9):
            assert b.step()["state"] == "failed"
        assert len(nm.did("connection", "up")) == 1         # each try costs the WiFi there is some seconds
        b.step(after=5)
        assert len(nm.did("connection", "up")) == 2         # after RETRY_S[0]
        b.step(after=wh.RETRY_S[0] + 5)
        assert len(nm.did("connection", "up")) == 2         # the next after RETRY_S[1]
        b.step(after=wh.RETRY_S[1])
        assert len(nm.did("connection", "up")) == 3
        # Put right on the page: at once, whatever was still to be waited.
        b.save(wifiSsid="van", wifiPsk="12345678")
        st = b.step()
        assert (st["state"], st["active"]) == ("connected", "van"), st


def test_a_hotspot_that_has_just_gone_is_not_knocked_at_for_long():
    nm = Nm(VAN)
    with Board(nm, wifiSsid="van", wifiPsk="12345678") as b:
        assert b.step()["state"] == "connected"
        # Switched off: NetworkManager lists it for a while yet, and is on the board's own by itself.
        nm.stale["van"] = nm.reach.pop("van")[0]
        nm._fall_back()
        st = b.step()
        assert (st["state"], st["active"]) == ("failed", "office") and "热点不见了" in st["message"] and "journalctl" not in st["message"], st
        logged = []
        was, wh.log = wh.log, logged.append
        try:
            wrote = b.hotspot.report(st, 0.0)
            for _ in range(8):          # the seconds left count down; that is not news for the log
                wrote = b.hotspot.report(b.step(), wrote)
        finally:
            wh.log = was
        assert len(logged) == 1 and len(nm.did("connection", "up")) == 2, logged
        nm.stale.clear()
        st = b.step(after=wh.RETRY_S[0])
        assert (st["state"], st["active"]) == ("absent", "office") and len(nm.did("connection", "up")) == 2, st
        # Switched on again: seen at the next look for it, and joined.
        nm.reach["van"] = VAN["van"]
        st = b.step(after=wh.SCAN_S)
        assert (st["state"], st["active"]) == ("connected", "van"), st


def test_another_hotspot_named_is_gone_over_to_and_none_named_is_the_board_s_own():
    nm = Nm(dict(VAN, truck=("WPA3", "abcdefgh"), cafe=("", "")))
    with Board(nm, wifiSsid="van", wifiPsk="12345678") as b:
        assert b.step()["active"] == "van"
        b.save(wifiSsid="truck", wifiPsk="abcdefgh")
        st = b.step()
        assert (st["state"], st["active"]) == ("connected", "truck"), st
        assert nm.profiles[wh.PROFILE]["wifi-sec.key-mgmt"] == "sae"        # one that takes WPA3 only
        b.save(wifiSsid="cafe", wifiPsk="")                                 # no password: an open one
        st = b.step()
        assert (st["state"], st["active"]) == ("connected", "cafe") and "wifi-sec.psk" not in nm.profiles[wh.PROFILE], st
        b.save(wifiSsid="")
        st = b.step()
        assert (st["state"], st["active"]) == ("unset", "office") and wh.PROFILE not in nm.profiles, st
        assert list(nm.profiles) == ["own"]


def test_with_no_hotspot_named_nothing_of_the_board_s_is_touched():
    nm = Nm(VAN)
    with Board(nm) as b:
        for _ in range(5):
            st = b.step()
            assert (st["state"], st["active"], st["asked"]) == ("unset", "office", ""), st
        assert not nm.did("connection", "add") and not nm.did("connection", "delete") and not nm.did("connection", "up")
        assert nm.scans == 0


def test_a_name_with_a_colon_in_it():
    assert wh.fields("*:a\\:b\\\\c:WPA2") == ["*", "a:b\\c", "WPA2"]
    assert wh.fields(" ::") == [" ", "", ""]
    nm = Nm({"van: 1": ("WPA2", "12345678")}, own=None)
    with Board(nm, wifiSsid="van: 1", wifiPsk="12345678") as b:
        assert b.step()["state"] == "connected"


def test_what_came_of_it_is_written_for_the_page():
    nm = Nm(VAN)
    with Board(nm, wifiSsid="van", wifiPsk="12345678") as b:
        wrote = b.hotspot.report(b.step(), 0.0)
        v = ms.wifi_view()
        assert v["helper"] and (v["state"], v["active"], v["ssid"]) == ("connected", "van", "van"), v
        assert "12345678" not in open(ms.path(ms.WIFI_STATUS)).read()
        # The router of the hotspot, for the routing of the push in the container, asked for once.
        assert ms.read_json(ms.WIFI_STATUS)["gw"] == "192.168.43.1"
        b.step(), b.step()
        assert len(nm.did("DHCP4.OPTION")) == 1
        # Nothing new: written again only every STATUS_EVERY_S, which is how the page knows this runs.
        assert b.hotspot.report(b.step(), wrote) == wrote


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
