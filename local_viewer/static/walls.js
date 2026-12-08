/* Solid walls from the device's "walls" messages (docs/myview-walls.md).
 *
 * Plain three.js, z up, metres, no build step and nothing of this page in it:
 * MyView can take the file as it is.
 *
 *   const layer = new WallLayer(THREE, scene);
 *   layer.apply(msg);          // every {"type":"walls"} message, in the order received
 *   layer.clear();             // when the map session changes
 *   layer.setVisible(on);      // the layer switch
 *   layer.setBand([lo, hi]);   // only the floors whose level is between these heights; null = all
 *
 * A message says "the walls of these tiles are now these": a tile named
 * replaces what was drawn for it (an empty list takes its walls away), a
 * tile not named stays as it is.
 *
 * A tile's walls ("s") stand from the floor to the ceiling. Its doorways
 * ("d": x1, y1, x2, y2 and the height of the head) are where a wall is only
 * there over the door: that is drawn from the head up, so that a door is a
 * hole in a wall and not a place the wall was never seen.
 *
 * A hole in a white wall is not much to see, least of all from above, so a
 * doorway also gets a frame in a colour of its own: a post at each side, a
 * beam under the head, a sill on the floor, and the top of the wall over it.
 * A doorway that lies across two tiles comes as two pieces, end to end; no
 * post is stood where they meet.
 *
 * A tile's windows ("w": x1, y1, x2, y2, the height of the sill and the
 * height of the head) are the other holes in a wall, those nobody walks
 * through: the wall is drawn up to the sill and from the head up, and the
 * hole between gets a frame as a doorway does, in another colour. A head no
 * lower than the wall is high leaves the window open to the top.
 *
 * A tile's floor ("g": strips of x1, y1, x2, y2 along the middle and the
 * width across) is what has a ceiling over it, as far as that was seen:
 * a plate at the floor's height under the walls, a little see-through, so
 * that the storey below still shows under it.
 */
(function (global) {
  const THICK = 0.12;                 // m, a slab's thickness
  const LIGHT = [0.45, 0.25, 0.86];   // where the shading comes from (no lights needed in the scene)
  const FRAME = [1.0, 0.58, 0.12];    // a door frame's colour
  const GLAZED = [0.16, 0.62, 1.0];   // a window frame's
  const DEEP = 0.2;                   // m, a frame is this deep: it stands proud of the wall
  const POST = 0.09;                  // m, how wide a frame's posts are and how high its beam
  const SILL = 0.04;                  // m, how high the sill lies
  const JOIN = 0.12;                  // m, two doorways whose ends are this near are one
  const PLATE = [0.62, 0.69, 0.78];   // the floor plate's colour

  function WallLayer(THREE, scene, opts) {
    opts = opts || {};
    this.THREE = THREE;
    this.group = new THREE.Group();
    this.group.name = "walls";
    scene.add(this.group);
    this.material = new THREE.MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: opts.opacity != null ? opts.opacity : 0.92,
      side: THREE.DoubleSide,
    });
    // The plate is drawn before the walls and writes no depth: what stands
    // on it and what lies under it are both seen through it.
    this.plateMaterial = new THREE.MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: opts.plateOpacity != null ? opts.plateOpacity : 0.55,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    this.color = opts.color || [1, 1, 1];
    this.frame = opts.frame || FRAME;
    this.glazed = opts.glazed || GLAZED;
    this.plate = opts.plate || PLATE;
    this.floors = new Map();   // id → {z, z0, z1}
    this.tiles = new Map();    // "f/x/y" → {f, segs, doors, wins, ground, mesh, floor}
    this.band = null;
  }

  WallLayer.prototype.apply = function (msg) {
    if (!msg || msg.type !== "walls") return;
    const moved = new Set();
    for (const f of msg.floors || []) {
      const had = this.floors.get(f.id);
      if (!had || Math.abs(had.z0 - f.z0) > 0.05 || Math.abs(had.z1 - f.z1) > 0.05) moved.add(f.id);
      this.floors.set(f.id, f);
    }
    const said = new Set();
    let doors = false;
    for (const t of msg.tiles || []) {
      const key = t.f + "/" + t.x + "/" + t.y;
      const tile = this.tiles.get(key) || { f: t.f, segs: [], doors: [], wins: [], ground: [], mesh: null, floor: null };
      doors = doors || tile.doors.length > 0 || (t.d || []).length > 0 || tile.wins.length > 0 || (t.w || []).length > 0;
      tile.segs = t.s || [];
      tile.doors = t.d || [];
      tile.wins = t.w || [];
      tile.ground = t.g || [];
      this.tiles.set(key, tile);
      said.add(tile);
    }
    // Stood again: the tiles named; a floor whose height became better known;
    // and, when a doorway or a window came or went, every tile with any, for
    // where two pieces of one meet depends on the tile next to it.
    for (const tile of this.tiles.values()) {
      if (said.has(tile) || moved.has(tile.f) || (doors && (tile.doors.length || tile.wins.length))) this._build(tile);
    }
    this._show();
  };

  WallLayer.prototype.clear = function () {
    for (const tile of this.tiles.values()) this._drop(tile);
    this.tiles.clear();
    this.floors.clear();
  };

  WallLayer.prototype.setVisible = function (on) {
    this.group.visible = !!on;
  };

  WallLayer.prototype.setBand = function (band) {
    this.band = band || null;
    this._show();
  };

  WallLayer.prototype.count = function () {
    let n = 0;
    for (const tile of this.tiles.values()) n += tile.segs.length;
    return n;
  };

  WallLayer.prototype.doorCount = function () {
    let n = 0;
    for (const tile of this.tiles.values()) n += tile.doors.length;
    return n;
  };

  WallLayer.prototype.windowCount = function () {
    let n = 0;
    for (const tile of this.tiles.values()) n += tile.wins.length;
    return n;
  };

  // Square metres of floor plate.
  WallLayer.prototype.floorArea = function () {
    let a = 0;
    for (const tile of this.tiles.values()) {
      for (const g of tile.ground) a += Math.hypot(g[2] - g[0], g[3] - g[1]) * g[4];
    }
    return a;
  };

  // Whether the floor plates are drawn (they are, unless switched off).
  WallLayer.prototype.setFloorVisible = function (on) {
    this.noFloor = !on;
    this._show();
  };

  WallLayer.prototype._show = function () {
    for (const tile of this.tiles.values()) {
      const fl = this.floors.get(tile.f);
      const on = !this.band || !fl || (fl.z >= this.band[0] && fl.z <= this.band[1]);
      if (tile.mesh) tile.mesh.visible = on;
      if (tile.floor) tile.floor.visible = on && !this.noFloor;
    }
  };

  WallLayer.prototype._drop = function (tile) {
    for (const k of ["mesh", "floor"]) {
      if (!tile[k]) continue;
      this.group.remove(tile[k]);
      tile[k].geometry.dispose();
      tile[k] = null;
    }
  };

  // Whether the doorway d (or the window: of = "wins") goes on past its end (0 or 1) in another piece.
  WallLayer.prototype._goesOn = function (f, d, end, of) {
    const x = d[end * 2], y = d[end * 2 + 1];
    for (const tile of this.tiles.values()) {
      if (tile.f !== f) continue;
      for (const o of tile[of || "doors"]) {
        if (o === d) continue;
        if (Math.hypot(o[0] - x, o[1] - y) < JOIN || Math.hypot(o[2] - x, o[3] - y) < JOIN) return true;
      }
    }
    return false;
  };

  WallLayer.prototype._build = function (tile) {
    const THREE = this.THREE;
    this._drop(tile);
    const fl = this.floors.get(tile.f);
    if (!fl) return;
    this._plate(tile, fl);
    if (!(tile.segs.length || tile.doors.length || tile.wins.length)) return;
    const z1 = fl.z1, h = THICK / 2;
    const pos = [], col = [];
    const wall = this.color, frame = this.frame, glazed = this.glazed;
    const quad = (a, b, d, e, n, c) => {
      // Shaded by which way the face looks, so that a corner reads as one.
      const s = 0.62 + 0.38 * Math.abs(n[0] * LIGHT[0] + n[1] * LIGHT[1] + n[2] * LIGHT[2]);
      for (const p of [a, b, d, a, d, e]) {
        pos.push(p[0], p[1], p[2]);
        col.push(c[0] * s, c[1] * s, c[2] * s);
      }
    };
    // A box along s (x1, y1, x2, y2), half this thick, from height lo up to hi,
    // in colour c and its top in colour top; under: its underside is seen too.
    const box = (s, half, lo, hi, c, top, under) => {
      const dx = s[2] - s[0], dy = s[3] - s[1];
      const len = Math.hypot(dx, dy);
      if (!(len > 1e-3) || !(hi - lo > 1e-3)) return;
      const ux = dx / len, uy = dy / len, nx = -uy, ny = ux;
      const p = [
        [s[0] - nx * half, s[1] - ny * half], [s[2] - nx * half, s[3] - ny * half],
        [s[2] + nx * half, s[3] + ny * half], [s[0] + nx * half, s[1] + ny * half],
      ];
      const a = p.map((q) => [q[0], q[1], lo]), b = p.map((q) => [q[0], q[1], hi]);
      quad(a[0], a[1], b[1], b[0], [-nx, -ny, 0], c);
      quad(a[2], a[3], b[3], b[2], [nx, ny, 0], c);
      quad(a[1], a[2], b[2], b[1], [ux, uy, 0], c);
      quad(a[3], a[0], b[0], b[3], [-ux, -uy, 0], c);
      quad(b[0], b[1], b[2], b[3], [0, 0, 1], top);
      if (under) quad(a[0], a[1], a[2], a[3], [0, 0, -1], c);
    };
    for (const s of tile.segs) box(s, h, fl.z0, z1, wall, wall, false);
    for (const d of tile.doors) {
      // Over a doorway the wall is there from the door's head up. A head no
      // lower than the ceiling is drawn leaves the doorway open to the top.
      const head = Math.min(Math.max(d[4], fl.z0), z1);
      box(d, h, head, z1, wall, frame, true);
      const len = Math.hypot(d[2] - d[0], d[3] - d[1]);
      if (!(len > 1e-3)) continue;
      const ux = (d[2] - d[0]) / len, uy = (d[3] - d[1]) / len;
      box(d, DEEP / 2, fl.z0, Math.min(fl.z0 + SILL, head), frame, frame, false);
      if (head - fl.z0 < 2 * POST) continue;
      if (head < z1) box(d, DEEP / 2, head - POST, head, frame, frame, true);
      // A post at each end, but not where the doorway goes on in the next piece.
      const post = Math.min(POST, len / 2);
      if (!this._goesOn(tile.f, d, 0)) {
        box([d[0], d[1], d[0] + ux * post, d[1] + uy * post], DEEP / 2, fl.z0, head - POST, frame, frame, false);
      }
      if (!this._goesOn(tile.f, d, 1)) {
        box([d[2] - ux * post, d[3] - uy * post, d[2], d[3]], DEEP / 2, fl.z0, head - POST, frame, frame, false);
      }
    }
    for (const w of tile.wins) {
      // Under a window the wall is there up to the sill, over it from the
      // head up; what is seen of either from above is the frame's colour.
      const sill = Math.min(Math.max(w[4], fl.z0), z1);
      const head = Math.min(Math.max(w[5], sill), z1);
      box(w, h, fl.z0, sill, wall, glazed, false);
      box(w, h, head, z1, wall, glazed, true);
      const len = Math.hypot(w[2] - w[0], w[3] - w[1]);
      if (!(len > 1e-3) || head - sill < 2 * POST) continue;
      const ux = (w[2] - w[0]) / len, uy = (w[3] - w[1]) / len;
      box(w, DEEP / 2, sill, sill + SILL, glazed, glazed, false);
      if (head < z1) box(w, DEEP / 2, head - POST, head, glazed, glazed, true);
      const post = Math.min(POST, len / 2);
      if (!this._goesOn(tile.f, w, 0, "wins")) {
        box([w[0], w[1], w[0] + ux * post, w[1] + uy * post], DEEP / 2, sill + SILL, head - POST, glazed, glazed, false);
      }
      if (!this._goesOn(tile.f, w, 1, "wins")) {
        box([w[2] - ux * post, w[3] - uy * post, w[2], w[3]], DEEP / 2, sill + SILL, head - POST, glazed, glazed, false);
      }
    }
    if (!pos.length) return;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    tile.mesh = new THREE.Mesh(geo, this.material);
    tile.mesh.renderOrder = 1;
    this.group.add(tile.mesh);
  };

  // The tile's floor: each strip a flat piece at the height the walls stand on.
  WallLayer.prototype._plate = function (tile, fl) {
    const THREE = this.THREE;
    const pos = [], col = [], c = this.plate, z = fl.z0;
    for (const g of tile.ground || []) {
      const dx = g[2] - g[0], dy = g[3] - g[1];
      const len = Math.hypot(dx, dy), half = g[4] / 2;
      if (!(len > 1e-3) || !(half > 1e-3)) continue;
      const nx = (-dy / len) * half, ny = (dx / len) * half;
      const a = [g[0] - nx, g[1] - ny], b = [g[2] - nx, g[3] - ny];
      const d = [g[2] + nx, g[3] + ny], e = [g[0] + nx, g[1] + ny];
      for (const p of [a, b, d, a, d, e]) {
        pos.push(p[0], p[1], z);
        col.push(c[0], c[1], c[2]);
      }
    }
    if (!pos.length) return;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    geo.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    tile.floor = new THREE.Mesh(geo, this.plateMaterial);
    tile.floor.renderOrder = 0;
    this.group.add(tile.floor);
  };

  global.WallLayer = WallLayer;
})(typeof window !== "undefined" ? window : globalThis);
