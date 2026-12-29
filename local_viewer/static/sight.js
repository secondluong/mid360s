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

  function quality(q) {
    const label = {
      tracking: "局部跟踪", assisted: "辅助推算", limited: "定位受限",
      recovering: "定位恢复中", lost: "位置未知",
    };
    const notes = {
      local: "当前有激光和惯导约束，不代表累计误差已消除",
      blind: "激光失效", rejoin: "正在对回原图", imu: "惯导数据中断",
      lidar: "激光数据不足或中断", no_pose: "没有有效位姿", lift: "乘梯高度由惯导推算",
      restart: "里程计中断，等待恢复", align: "正在对齐地图", sparse: "激光有效点不足",
      geometry: "环境结构约束不足", height: "高度约束不足", stale: "定位状态未更新",
      obstructed: "激光回波异常，可能被遮挡", settling: "等待激光连续稳定",
      height_conflict: "重复经过附近时高度不一致，楼层未知",
      height_drift: "长距离行走后高度可能漂移，楼层待确认",
      conflict: "墙面测速与里程计不一致，前进距离不确定",
      axis: q.horizontal === "steps" ? "沿通道按步速推算，高度可能漂移" :
        q.horizontal === "zero_speed" ? "沿通道按静止估计，高度可能漂移" : "沿通道位移不确定",
    };
    const level = Object.hasOwnProperty.call(label, q.level) ? q.level : "lost";
    return { label: label[level], text: notes[q.reason] || "定位证据不足",
      color: level === "tracking" ? "on" : level === "lost" ? "off" : "wait" };
  }

  function lasted(s) {
    s = Math.max(0, Math.round(s || 0));
    return s < 60 ? s + " 秒" : Math.floor(s / 60) + " 分 " + (s % 60) + " 秒";
  }

  function says(msg) {
    if (!msg || msg.type !== "sight") return null;
    if (msg.quality && msg.quality.reason === "stale") {
      return {level: "blind", text: "定位状态未更新 · 实际位置未知"};
    }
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
    if (msg.quality && msg.quality.level !== "tracking") {
      const q = quality(msg.quality);
      return {level: q.color === "off" ? "blind" : "finding", text: q.label + " · " + q.text};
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
  SightLayer.quality = quality;
  global.SightLayer = SightLayer;
})(typeof window !== "undefined" ? window : globalThis);
