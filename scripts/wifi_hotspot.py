#!/usr/bin/env python3
"""Joins the board's WiFi to the hotspot named on the settings page.

The page's WiFi scheme (myview_settings.py) has a hotspot's name and password
and a server on its LAN. Saved, the board's WiFi is to join that hotspot.
NetworkManager does the joining and it is on the host, not in the container
the page is served from, so this runs on the host (lidar-wifi.service): it
reads what the page saved (data/settings/myview.json), keeps one
NetworkManager profile (PROFILE) as that says, brings it up when the hotspot
is in reach, and writes what came of it for the page to show
(wifi-status.json).

The board's other WiFi profiles are left as they are, at a lower priority:
while the hotspot is not in reach, or its password is wrong, NetworkManager
goes on with (or back to) one of those, and the board can still be reached to
put the settings right. The hotspot is looked for every SCAN_S and joined as
soon as it is seen; an attempt that failed is made again after RETRY_S, each
one costing the WiFi there was some seconds.

With no hotspot named the profile is taken away and the WiFi is whatever the
board was set up with.

  wifi_hotspot.py          run for good (the service)
  wifi_hotspot.py --once   look once, do what is to be done, print the status
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import myview_settings  # noqa: E402

PROFILE = os.environ.get("WIFI_HOTSPOT_PROFILE", "myview-hotspot")
# Above the board's own profiles (install-t6.sh's wifi-sta is 100): at boot, and
# whenever the WiFi has dropped, this one is tried first.
PRIORITY = "200"
POLL_S = float(os.environ.get("WIFI_HOTSPOT_POLL_S", "3"))
SCAN_S = float(os.environ.get("WIFI_HOTSPOT_SCAN_S", "15"))
UP_TIMEOUT_S = 40
RETRY_S = (30.0, 120.0, 600.0)     # after the first failed attempt, the second, every one after
STATUS_EVERY_S = 5.0               # written this often with nothing new, for the page to know this runs


def _env(name: str, default: str = "") -> str:
    v = os.environ.get(name)
    return default if v is None or v == "" else v


def run(args: List[str], timeout: float = 15.0) -> Tuple[int, str, str]:
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except FileNotFoundError:
        return 127, "", "not found"
    except subprocess.TimeoutExpired:
        return 124, "", "timed out"


def fields(line: str) -> List[str]:
    """A line of nmcli -t: fields apart at each ':', one in a value written '\\:'."""
    out, cur, i = [], [], 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line):
            cur.append(line[i + 1])
            i += 2
            continue
        if c == ":":
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    out.append("".join(cur))
    return out


def log(msg: str) -> None:
    print(f"[wifi-hotspot] {msg}", flush=True)


class Hotspot:
    def __init__(self, nmcli=run, clock=time.time):
        self.nm = nmcli
        self.clock = clock
        self.asked: Optional[str] = None       # the hotspot, password and all, that is being worked towards
        self.applied: Optional[str] = None     # ... and the one the profile was last made for
        self.sae = False                       # the hotspot takes WPA3 only, as last seen
        self.fails = 0
        self.next_try = 0.0
        self.last_scan = 0.0
        self.seen: Dict[str, str] = {}         # SSIDs in reach at the last look, and their security
        self.error = ""                        # of the last attempt to join, if it failed
        self.said = ""
        self.routed = ("", "")                 # the address the WiFi has, and the router that goes with it

    # ── NetworkManager ──

    def device(self) -> Optional[str]:
        """The WiFi NetworkManager has: LAN_INTERFACE of .env, else the first."""
        want = _env("WIFI_HOTSPOT_INTERFACE", _env("LAN_INTERFACE", "auto"))
        rc, out, _ = self.nm(["nmcli", "-t", "-f", "DEVICE,TYPE", "device", "status"])
        if rc != 0:
            return None
        found = [f[0] for f in map(fields, out.splitlines()) if len(f) >= 2 and f[1] == "wifi"]
        if want != "auto":
            return want if want in found else None
        return found[0] if found else None

    def look(self, dev: str, rescan: bool) -> Optional[str]:
        """The SSID the device is on (None: on none), and into self.seen those in reach."""
        rc, out, _ = self.nm(["nmcli", "-t", "-f", "IN-USE,SSID,SECURITY", "device", "wifi", "list",
                              "ifname", dev, "--rescan", "auto" if rescan else "no"], timeout=30)
        if rc != 0:
            return None
        on, seen = None, {}
        for f in map(fields, out.splitlines()):
            if len(f) < 3 or not f[1]:
                continue
            seen.setdefault(f[1], f[2])
            if f[0].strip() == "*":
                on = f[1]
        self.seen = seen
        return on

    def address(self, dev: str) -> str:
        rc, out, _ = run(["ip", "-4", "-o", "addr", "show", "dev", dev, "scope", "global"])
        m = re.search(r"inet (\d+\.\d+\.\d+\.\d+)", out) if rc == 0 else None
        return m.group(1) if m else ""

    def router(self, dev: str, addr: str) -> str:
        """The router of the network the WiFi is on. The routing of the push
        (myview_settings.py, in the container, where there is no nmcli) sends
        what goes beyond the hotspot's own LAN by it."""
        if not addr:
            self.routed = ("", "")
            return ""
        if self.routed[0] == addr:          # asked once for each address the WiFi is given
            return self.routed[1]
        gw = ""
        rc, out, _ = self.nm(["nmcli", "-g", "IP4.GATEWAY", "device", "show", dev])
        m = re.search(r"\d+\.\d+\.\d+\.\d+", out) if rc == 0 else None
        if m:
            gw = m.group(0)
        else:
            # Not the way to the internet (never-default): the router is what DHCP said.
            rc, out, _ = self.nm(["nmcli", "-g", "DHCP4.OPTION", "device", "show", dev])
            m = re.search(r"routers\s*=\s*(\d+\.\d+\.\d+\.\d+)", out) if rc == 0 else None
            gw = m.group(1) if m else ""
        self.routed = (addr, gw)
        return gw

    def has_profile(self) -> bool:
        rc, out, _ = self.nm(["nmcli", "-t", "-f", "NAME", "connection", "show"])
        return rc == 0 and PROFILE in [fields(line)[0] for line in out.splitlines()]

    def drop_profile(self) -> None:
        if self.has_profile():
            self.nm(["nmcli", "connection", "delete", "id", PROFILE])
            log(f"no hotspot asked for: profile {PROFILE} removed, the WiFi is the board's own again")

    def make_profile(self, dev: str, ssid: str, psk: str) -> bool:
        """The profile as the settings say. Made anew rather than changed: one
        it was up on is let go of then, which is what a new hotspot, or a new
        password for it, is to bring about."""
        if self.has_profile():
            self.nm(["nmcli", "connection", "delete", "id", PROFILE])
        cmd = ["nmcli", "connection", "add", "type", "wifi", "con-name", PROFILE, "ifname", dev, "ssid", ssid,
               "connection.autoconnect", "yes", "connection.autoconnect-priority", PRIORITY,
               # NetworkManager tries it once by itself when the WiFi has dropped, then the
               # board's other profiles; the attempts after that are made here (RETRY_S).
               "connection.autoconnect-retries", "1",
               # A hotspot with a server on its LAN is not the way to the internet: 4G is
               # (fix-routes.sh gives the WiFi a default route of its own when there is no 4G).
               "ipv4.never-default", "yes", "ipv4.route-metric", "600"]
        if psk:
            # A hotspot that takes WPA3 only is joined with sae; the others, and
            # those that take both, with wpa-psk.
            cmd += ["wifi-sec.key-mgmt", "sae" if self.sae else "wpa-psk", "wifi-sec.psk", psk]
        rc, _, err = self.nm(cmd)
        if rc != 0:
            self.error = f"建不了 WiFi 配置（{err.strip() or rc}）"
            log(f"cannot make profile {PROFILE} for {ssid!r}: {err.strip() or rc}")
            return False
        log(f"profile {PROFILE}: hotspot {ssid!r}, {'with a password' if psk else 'open'}, on {dev}")
        return True

    def join(self, dev: str, ssid: str) -> bool:
        log(f"joining {ssid!r} on {dev}")
        rc, _, err = self.nm(["nmcli", "-w", str(UP_TIMEOUT_S), "connection", "up", "id", PROFILE, "ifname", dev],
                             timeout=UP_TIMEOUT_S + 10)
        if rc == 0:
            return True
        # nmcli's own words, without what it says of passwords it cannot ask for
        # and of where more is to be read.
        m = re.search(r"Error: (.*?)(?: Hint: .*)?$", " ".join(err.split()))
        err = m.group(1).rstrip(". ") if m else " ".join(err.split())
        if "ecrets" in err or "802-11-wireless-security" in err:
            self.error = "密码不对"
        elif "could not be found" in err:
            self.error = "热点不见了"
        elif "imeout" in err or rc == 124:
            self.error = "连接超时"
        else:
            self.error = err.replace("Connection activation failed: ", "")[:120] or f"nmcli 返回 {rc}"
        log(f"could not join {ssid!r}: {err or rc}")
        return False

    # ── one look ──

    def step(self) -> dict:
        st = self._step()
        st["gw"] = self.router(st["iface"], st["addr"]) if st["iface"] else ""
        return st

    def _step(self) -> dict:
        now = self.clock()
        s = myview_settings.load()
        ssid, psk = s.get("wifiSsid", ""), s.get("wifiPsk", "")
        st = {"asked": ssid, "state": "", "active": None, "iface": "", "addr": "", "message": ""}
        dev = self.device()
        if dev is None:
            rc, _, _ = self.nm(["nmcli", "-t", "-f", "RUNNING", "general"])
            st.update(state="no-wifi", message="NetworkManager 没有运行" if rc != 0 else "本机没有 WiFi 网卡")
            return st
        st["iface"] = dev

        if not ssid:
            if self.applied != "":
                self.drop_profile()
                self.asked = self.applied = ""
                self.fails, self.next_try, self.error = 0, 0.0, ""
            on = self.look(dev, rescan=False)
            st.update(state="unset", active=on, addr=self.address(dev),
                      message=f"没有设热点，WiFi 连着 {on}" if on else "没有设热点，WiFi 未连接")
            return st

        # On the hotspot, nothing is looked for: a scan takes the radio off the
        # channel the push is going out on.
        on = self.look(dev, rescan=False)
        if on != ssid and now - self.last_scan >= SCAN_S:
            on = self.look(dev, rescan=True)
            self.last_scan = now
        if ssid in self.seen:
            security = self.seen[ssid]
            self.sae = "WPA3" in security and "WPA2" not in security and "WPA1" not in security
        want = hashlib.sha1(f"{dev}\0{ssid}\0{psk}\0{self.sae}".encode("utf-8")).hexdigest()
        if want != self.asked:
            # Another hotspot, another password (or this has only just started): from the beginning.
            restarted = self.asked is None
            self.asked = want
            self.fails, self.next_try, self.error = 0, 0.0, ""
            if restarted and on == ssid and self.has_profile():
                self.applied = want         # up on it already, and nothing to undo
        if self.applied != want and now >= self.next_try:
            if self.make_profile(dev, ssid, psk):
                self.applied = want
                on = self.look(dev, rescan=False)
            else:
                self._failed()
        st.update(active=on, addr=self.address(dev))
        if on == ssid:
            self.fails, self.next_try, self.error = 0, 0.0, ""
            st.update(state="connected", message=f"已连上热点 {ssid}" + (f"（{st['addr']}）" if st["addr"] else "，等待分配地址"))
            return st
        other = f"，WiFi 现在连着 {on}" if on else "，WiFi 现在未连接"
        if self.applied != want:
            st.update(state="failed", message=self.error + other)
        elif ssid not in self.seen:
            st.update(state="absent", message=f"没有搜到热点 {ssid}" + other)
        elif now < self.next_try:
            st.update(state="failed", message=f"连不上热点 {ssid}（{self.error}），{max(1, int(self.next_try - now))} 秒后再试" + other)
        elif self.join(dev, ssid):
            self.fails, self.error = 0, ""
            st.update(state="connected", active=ssid, addr=self.address(dev))
            st["message"] = f"已连上热点 {ssid}" + (f"（{st['addr']}）" if st["addr"] else "，等待分配地址")
        else:
            wait = self._failed()
            on = self.look(dev, rescan=False)
            st.update(state="failed", active=on, addr=self.address(dev),
                      message=f"连不上热点 {ssid}（{self.error}），{int(wait)} 秒后再试"
                              + (f"，WiFi 现在连着 {on}" if on else "，WiFi 现在未连接"))
        return st

    def _failed(self) -> float:
        """An attempt failed: how long until the next."""
        self.fails += 1
        wait = RETRY_S[min(self.fails, len(RETRY_S)) - 1]
        self.next_try = self.clock() + wait
        return wait

    def report(self, st: dict, wrote_at: float) -> float:
        """The status for the page, and in the log when it says something new."""
        # Not the seconds left until the next attempt, or every look would say something new.
        said = re.sub(r"\d+ 秒后再试", "稍后再试", f"{st['state']}: {st['message']}")
        now = time.time()
        if said != self.said:
            log(f"{st['state']}: {st['message']}")
        elif now - wrote_at < STATUS_EVERY_S:
            return wrote_at
        self.said = said
        try:
            myview_settings.write_json(myview_settings.WIFI_STATUS, dict(st, t=now))
        except OSError as e:
            log(f"cannot write {myview_settings.WIFI_STATUS}: {e}")
        return now


def main(argv) -> int:
    hotspot = Hotspot()
    if "--once" in argv:
        st = hotspot.step()
        hotspot.report(st, 0.0)
        print(json.dumps(st, ensure_ascii=False))
        return 0
    log(f"watching {myview_settings.path(myview_settings.SETTINGS)} (profile {PROFILE}, every {POLL_S:g}s)")
    wrote_at = 0.0
    while True:
        try:
            wrote_at = hotspot.report(hotspot.step(), wrote_at)
        except Exception as e:      # the next look may fare better, and a service that died joins nothing
            log(f"look failed: {e!r}")
        time.sleep(POLL_S)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
