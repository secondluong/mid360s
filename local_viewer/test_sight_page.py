"""Whether the lidar sees (smoke), as the page is sent it and as the page says it:
python3 test_sight_page.py (in the container; or pytest)."""

import json
import math
import os
import shutil
import subprocess

import server

HERE = os.path.dirname(os.path.abspath(__file__))


def a_hub(frame="map-1"):
    hub = server.Hub(voxel=0.1, max_points=1000)
    hub._odom_frame = frame
    return hub


def sent(hub):
    current = hub.take_sight()
    return [current] if current else []


def blind(seconds, **more):
    return dict({"state": "blind", "frame": "map-1", "t": 5.0, "far": 0, "at": [2.0, 4.0, 1.0], "seconds": seconds,
                 "steps": 2 * seconds, "walked": 1.5 * seconds}, **more)


def test_the_page_is_told_as_it_changes_and_every_second_in_smoke():
    hub = a_hub()
    assert hub.sight_for_page() is None and hub.status()["sight"] is None
    for _ in range(5):
        hub.on_sight({"state": "clear", "frame": "map-1", "t": 5.0, "far": 9000})
    assert [m["state"] for m in sent(hub)] == ["clear"]                  # once: nothing changed after
    got = []
    for i in range(3):
        hub.on_sight(blind(i))
        got.extend(sent(hub))
    assert [m["seconds"] for m in got] == [0, 1, 2] and got[-1]["at"] == [2.0, 4.0, 1.0] and got[-1]["walked"] == 3.0
    assert got[-1]["session"] == hub.session and "frame" not in got[-1] and hub.status()["sight"] == "blind"
    hub.on_sight(blind(3, state="finding", out=1.0))
    got = sent(hub)
    last = {"found": True, "seconds": 3, "steps": 6, "walked": 4.5, "off": 2.0, "ago": 0}
    hub.on_sight({"state": "clear", "frame": "map-1", "t": 6.0, "far": 9000, "last": last})
    got.extend(sent(hub))
    hub.on_sight({"state": "clear", "frame": "map-1", "t": 7.0, "far": 9000, "last": dict(last, ago=1)})
    got.extend(sent(hub))
    assert [m["state"] for m in got] == ["finding", "clear", "clear"] and got[-1]["last"]["ago"] == 1
    assert hub.sight_for_page()["state"] == "clear"                      # what a page that opens now is told
    for bad in ("blind", {"state": "foggy"}, None):
        hub.on_sight(bad)
    assert sent(hub) == [] and hub.sight["state"] == "clear"


def test_quality_is_a_heartbeat_not_a_cached_fix():
    hub = a_hub()
    q = dict(level="tracking", reason="local", horizontal="lio", vertical="lio", heading="relative")
    msg = dict(state="clear", frame="map-1", t=server.time.time(), quality=q)
    for _ in range(2):
        hub.on_sight(msg)
        assert [s["quality"] for s in sent(hub)] == [q]
    assert hub.status()["quality"] == q
    hub._odom_frame = "map-2"
    assert hub.sight_for_page()["quality"]["level"] == "lost"
    hub._odom_frame = "map-1"
    hub.on_sight(blind(1, quality=q, pdr={"status": "estimate"}))
    page = hub.sight_for_page()
    assert page["quality"]["reason"] == "stale" and "pdr" not in page and "at" not in page


def test_reconnect_and_slow_page_never_replay_old_status():
    hub = a_hub()
    for i in range(300):
        hub.on_sight(blind(i))
    hub.bump_session("pointlio-restart")
    hub.add_client(object())
    assert hub.pending().empty() and hub.take_sight() is None
    assert hub.sight_for_page()["seconds"] == 299
    for i in range(300, 310):
        hub.on_sight(blind(i))
    assert hub.take_sight()["seconds"] == 309 and hub.take_sight() is None
    hub.ready = True
    hub.on_pose({"type": "pose", "p": [0, 0, 0]})
    hub._last_odom_at = server.time.monotonic() - 2
    assert not hub.hello()["ready"] and not hub.status()["ready"] and hub.live_pose() is None
    hub._last_odom_at = server.time.monotonic()
    assert hub.status()["ready"] and hub.live_pose() == hub.pose


def test_where_the_pose_is_held_is_turned_into_the_page_s_frame():
    """After 重置 the page's frame is not the map's: the place goes with the points."""
    hub = a_hub()
    # Facing +y at (2, 3, 1): a metre ahead is +x on the page.
    hub._raw_pose = {"p": [2.0, 3.0, 1.0], "q": [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)]}
    hub.reset_map()
    pdr = {"status": "estimate", "path": [[2, 4, 1], [3, 6, 1]]}
    hub.on_sight(blind(7, pdr=pdr))
    (page,) = sent(hub)
    assert all(abs(g - w) < 0.011 for g, w in zip(page["at"], [1.0, 0.0, 0.0])), page
    assert page["pdr"]["path"] == [[1, 0, 0], [3, -1, 0]] and pdr["path"][0] == [2, 4, 1]
    # Of a map that is not the one being drawn, no place is given.
    hub._odom_frame = "map-2"
    hub.on_sight(blind(8, pdr=pdr))
    other = sent(hub)[0]
    assert "at" not in other and "pdr" not in other


def test_what_the_page_says_of_it():
    if not shutil.which("node"):
        print("     (no node here: sight.js not run)")
        return
    said = [
        {"type": "sight", "state": "clear", "far": 9000},
        {"type": "sight", "state": "blind", "far": 0},
        {"type": "sight", "state": "blind", "at": [1, 2, 0], "seconds": 83.4, "steps": 65, "walked": 28.3,
         "pdr": {"status": "estimate", "path": [[1, 2, 0], [3, 5, 0]]}},
        {"type": "sight", "state": "finding", "at": [1, 2, 0], "seconds": 508, "steps": 594, "walked": 237, "out": 6.2},
        {"type": "sight", "state": "clear", "last": {"found": True, "seconds": 88, "off": 1.44, "ago": 3}},
        {"type": "sight", "state": "clear", "last": {"found": False, "seconds": 66, "off": 0, "ago": 3}},
        {"type": "sight", "state": "clear", "last": {"found": True, "seconds": 88, "off": 1.44, "ago": 61}},
        {"type": "walls"},
        {"type": "sight", "state": "blind", "at": [1, 2, 0], "seconds": 110, "pdr": {"status": "drift"}},
        {"type": "sight", "state": "blind", "at": [1, 2, 0], "seconds": 205, "pdr": {"status": "vertical"}},
        {"type": "sight", "state": "clear", "quality": {"level": "limited", "reason": "height"},
         "last": {"found": True, "ago": 0}},
        {"type": "sight", "state": "clear", "quality": {"level": "lost", "reason": "stale"}},
        {"type": "sight", "state": "clear", "quality": {"level": "limited", "reason": "obstructed"}},
        {"type": "sight", "state": "clear", "quality": {"level": "recovering", "reason": "settling"}},
        {"type": "sight", "state": "clear", "quality": {"level": "limited", "reason": "height_conflict",
         "vertical": "unknown", "horizontal": "steps"}, "last": {"found": True, "ago": 0}},
        {"type": "sight", "state": "clear", "quality": {"level": "limited", "reason": "height_drift",
         "vertical": "unknown", "horizontal": "lio"}, "last": {"found": True, "ago": 0}},
    ]
    js = """
      const THREE = require(require('path').join(require('path').dirname(process.argv[1]), 'three.min.js'));
      require(process.argv[1]);
      const scene = new THREE.Scene();
      const layer = new SightLayer(THREE, scene);
      const out = JSON.parse(process.argv[2]).map((m) => {
        const say = layer.apply(m);
        return { say, shown: layer.group.visible, at: layer.group.position.toArray(), line: layer.trace.visible,
                 coords: layer.trace.visible && Array.from(layer.trace.geometry.attributes.position.array) };
      });
      console.log(JSON.stringify(out));
    """
    run = subprocess.run(["node", "-e", js, os.path.join(HERE, "static", "sight.js"), json.dumps(said)],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout)
    texts = [g["say"] and (g["say"]["level"], g["say"]["text"]) for g in got]
    assert texts[0] is None and texts[6] is None and texts[7] is None, texts
    assert texts[1] == ("blind", "激光看不见（浓烟或被遮住），还没有地图，位置无法给出"), texts[1]
    assert texts[2][0] == "blind" and "实际位置未知" in texts[2][1] and "黄虚线仅为惯导推算" in texts[2][1]
    assert texts[3] == ("finding", "已出烟，正在对回原图（6 秒）· 位置仍停在进烟处（烟中 8 分 28 秒）"), texts[3]
    assert texts[4] == ("found", "已出烟，已对回原图（烟中 1 分 28 秒，对回时离进烟处 1.4 m）"), texts[4]
    assert texts[5] == ("new", "已出烟，周围和原图对不上：已另起一张新图（烟中 1 分 6 秒）"), texts[5]
    assert [i for i, g in enumerate(got) if g["shown"]] == [2, 3, 8, 9]
    assert got[2]["at"] == [1, 2, 0] and got[2]["coords"] == [0, 0, 0, 2, 3, 0]
    assert [i for i, g in enumerate(got) if g["line"]] == [2] and "漂移" in texts[8][1]
    assert "楼层未知" in texts[9][1] and got[9]["at"] == [1, 2, 0]
    assert texts[10] == ("finding", "定位受限 · 高度约束不足")
    assert texts[11] == ("blind", "定位状态未更新 · 实际位置未知")
    assert texts[12] == ("finding", "定位受限 · 激光回波异常，可能被遮挡")
    assert texts[13] == ("finding", "定位恢复中 · 等待激光连续稳定")
    assert texts[14] == ("finding", "定位受限 · 重复经过附近时高度不一致，楼层未知")
    assert texts[15] == ("finding", "定位受限 · 长距离行走后高度可能漂移，楼层待确认")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  ", name)
