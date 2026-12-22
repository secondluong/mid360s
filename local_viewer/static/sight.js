/* Whether the lidar sees, from the device's "sight" messages (docs/myview-sight.md).
 *
 * In thick smoke the Mid-360 sees nothing at all, and the device cannot tell
 * where it is: the pose it sends stays where the wearer went into the smoke.
 * Shown as it is, that is a man standing at a door for ten minutes. This says
 * what it is instead. Mark the entry, not a search radius: missed steps,
 * crawling or being carried can all put someone outside a step-based ring.
 *
 * Plain three.js, z up, metres, no build step and nothing of this page in it:
 * MyView can take the file as it is.
 *
 *   const layer = new SightLayer(THREE, scene);
 *   const say = layer.apply(msg);   // every {"type":"sight"} message
 *   // say = null: nothing to show. Else {level, text}: level is "blind"
 *   // (in smoke), "finding" (out of it, the map not yet found again),
 *   // "found" or "new" (how it ended, for a minute after).
 *   layer.clear();                  // when the map session changes
 *   SightLayer.says(msg);           // the same {level, text}, nothing drawn
 */
(function (global) {
  const RING = 0xff8a1f;
  const SHOWN_S = 60;        // how long the way a stay ended is said after it

  function lasted(s) {
    s = Math.max(0, Math.round(s || 0));
    return s < 60 ? s + " 秒" : Math.floor(s / 60) + " 分 " + (s % 60) + " 秒";
  }

  function says(msg) {
    if (!msg || msg.type !== "sight") return null;
    if (msg.state === "blind") {
      if (!msg.at) return { level: "blind", text: "激光看不见（浓烟或被遮住），还没有地图，位置无法给出" };
      const pdr = msg.pdr;
      const notes = {
        drift: "漂移风险高，已隐藏虚线",
        vertical: "疑似高度变化，楼层未知，已隐藏虚线",
        uncalibrated: "进烟前校准不足",
        unanchored: "尚未对回原图",
        tilt: "设备倾角过大",
        imu: "惯导数据中断",
        estimate: pdr && pdr.path && pdr.path.length > 1 ? "黄虚线仅为惯导推算" : "尚无连续步伐",
      };
      const note = pdr && notes[pdr.status];
      return {
        level: "blind",
        text: "激光失效 " + lasted(msg.seconds) + " · 实际位置未知 · 图标停在失效处" +
          (note ? " · " + note : "") + " · 约 " + (msg.steps || 0) + " 步",
      };
    }
    if (msg.state === "finding") {
      return {
        level: "finding",
        text: "已出烟，正在对回原图（" + lasted(msg.out) + "）· 位置仍停在进烟处（烟中 " + lasted(msg.seconds) + "）",
      };
    }
    const last = msg.last;
    if (last && last.ago <= SHOWN_S) {
      return last.found
        ? { level: "found", text: "已出烟，已对回原图（烟中 " + lasted(last.seconds) +
            "，对回时离进烟处 " + (last.off || 0).toFixed(1) + " m）" }
        : { level: "new", text: "已出烟，周围和原图对不上：已另起一张新图（烟中 " + lasted(last.seconds) + "）" };
    }
    return null;
  }

  function SightLayer(THREE, scene) {
    this.THREE = THREE;
    this.group = new THREE.Group();
    this.group.visible = false;
    this.group.renderOrder = 8;
    scene.add(this.group);
    const edge = new THREE.MeshBasicMaterial({
      color: RING, transparent: true, opacity: 0.9, side: THREE.DoubleSide, depthTest: false, depthWrite: false,
    });
    this.pin = new THREE.Mesh(new THREE.RingGeometry(0.38, 0.48, 32), edge);
    this.group.add(this.pin);
    this.trace = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineDashedMaterial({
      color: 0xffeb54, dashSize: 0.32, gapSize: 0.16, transparent: true, depthTest: false, depthWrite: false,
    }));
    this.trace.visible = false;
    this.group.add(this.trace);
  }

  SightLayer.prototype.draw = function (at, pdr) {
    const THREE = this.THREE;
    const path = pdr && pdr.status === "estimate" && pdr.path;
    this.trace.visible = false;
    if (Array.isArray(path) && path.length > 1 && path.every(p => Array.isArray(p) && p.length === 3 && p.every(Number.isFinite))) {
      const points = path.map(p => new THREE.Vector3(p[0] - at[0], p[1] - at[1], p[2] - at[2]));
      this.trace.geometry.dispose();
      this.trace.geometry = new THREE.BufferGeometry().setFromPoints(points);
      this.trace.computeLineDistances();
      this.trace.visible = true;
    }
    this.group.position.set(at[0], at[1], at[2]);
    this.group.visible = true;
  };

  SightLayer.prototype.clear = function () {
    this.group.visible = false;
    this.trace.visible = false;
  };

  SightLayer.prototype.apply = function (msg) {
    if (!msg || msg.type !== "sight") return null;
    if ((msg.state === "blind" || msg.state === "finding") && msg.at) this.draw(msg.at, msg.state === "blind" && msg.pdr);
    else this.clear();
    return says(msg);
  };

  SightLayer.says = says;
  global.SightLayer = SightLayer;
})(typeof window !== "undefined" ? window : globalThis);
