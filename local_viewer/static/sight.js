/* Whether the lidar sees, from the device's "sight" messages (docs/myview-sight.md).
 *
 * In thick smoke the Mid-360 sees nothing at all, and the device cannot tell
 * where it is: the pose it sends stays where the wearer went into the smoke.
 * Shown as it is, that is a man standing at a door for ten minutes. This says
 * what it is instead, in words and as a ring on the map: where he went in, and
 * how far from there he can be at most (the steps counted since).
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
  const RING = 0xff8a1f;     // the ring's colour: as a door frame's, not the path's red
  const SHOWN_S = 60;        // how long the way a stay ended is said after it

  function lasted(s) {
    s = Math.max(0, Math.round(s || 0));
    return s < 60 ? s + " 秒" : Math.floor(s / 60) + " 分 " + (s % 60) + " 秒";
  }

  function says(msg) {
    if (!msg || msg.type !== "sight") return null;
    if (msg.state === "blind") {
      if (!msg.at) return { level: "blind", text: "激光看不见（浓烟或被遮住），还没有地图，位置无法给出" };
      return {
        level: "blind",
        text: "烟中：激光看不见，已 " + lasted(msg.seconds) + " · 位置停在进烟处 · 约走了 " + (msg.steps || 0) +
          " 步，离进烟处不超过 " + Math.round(msg.walked || 0) + " m",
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
        ? { level: "found", text: "已出烟，已对回原图：现在的位置是准的（烟中 " + lasted(last.seconds) +
            "，出来时离进烟处 " + (last.off || 0).toFixed(1) + " m）" }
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
    this.r = -1;
    const flat = (opacity) => new THREE.MeshBasicMaterial({
      color: RING, transparent: true, opacity: opacity, side: THREE.DoubleSide, depthTest: false, depthWrite: false,
    });
    this.edge = flat(0.9);
    this.fill = flat(0.1);
    // Where he went in.
    this.pin = new THREE.Mesh(new THREE.CircleGeometry(0.3, 24), this.edge);
    this.group.add(this.pin);
  }

  /* The ring: `at` [x, y, z] where the pose is held, `r` m how far from it at most. */
  SightLayer.prototype.draw = function (at, r) {
    const THREE = this.THREE;
    r = Math.max(1, r || 0);
    if (Math.abs(r - this.r) > 0.2) {
      for (const old of [this.ring, this.disc]) {
        if (old) {
          this.group.remove(old);
          old.geometry.dispose();
        }
      }
      const wide = Math.max(0.08, 0.012 * r);
      this.ring = new THREE.Mesh(new THREE.RingGeometry(r - wide, r, 96), this.edge);
      this.disc = new THREE.Mesh(new THREE.CircleGeometry(r - wide, 96), this.fill);
      this.group.add(this.disc);
      this.group.add(this.ring);
      this.r = r;
    }
    this.group.position.set(at[0], at[1], at[2]);
    this.group.visible = true;
  };

  SightLayer.prototype.clear = function () {
    this.group.visible = false;
  };

  SightLayer.prototype.apply = function (msg) {
    if (!msg || msg.type !== "sight") return null;
    if ((msg.state === "blind" || msg.state === "finding") && msg.at) this.draw(msg.at, msg.walked);
    else this.clear();
    return says(msg);
  };

  SightLayer.says = says;
  global.SightLayer = SightLayer;
})(typeof window !== "undefined" ? window : globalThis);
