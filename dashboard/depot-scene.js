/* Low-poly isometric depot. Draws and animates; it computes no statistics.
 * depot-ui.js passes in the replay state, and gets hover / select events back. */
import * as THREE from './three.module.min.js';
import { OrbitControls } from './OrbitControls.js';

const C = { bg: 0xf7f3ea, ground: 0xd3e2bf, slab: 0xe4d9c4, road: 0x82878d, kerb: 0xf6f1e6, line: 0xfdf9ee, plaza: 0xdcd6c8, white: 0xfffdf7,
  ev: 0x1fa24a, evDark: 0x14703a, evSoft: 0xb4e2bf, ice: 0xdc3a33, iceDark: 0x9c1f1c, iceSoft: 0xf6c0ba, glass: 0x5b7482, dark: 0x4a5258,
  wall: 0xf3e6d3, roof: 0xc9b8e0, roof2: 0xe9cda0, crate: 0xd2a56d, tree: 0x9cc58a, tree2: 0x7fb27a, trunk: 0xa98363, hill: 0xcfdcb8, blue: 0xa9cfe4, skin: 0xe8b990, ring: 0xff7a1a };
const HW = 14, HD = 6.4, CR = 4.6;             // highway loop: half width, half depth, corner radius
const LANE = { ev: -0.62, ice: 0.62 };          // positive = infield side
const BAY = { hub: -2.7, rest: -2.7, fuel: 2.7 }; // highway stops sit on the far side so a parked truck is never hidden

/* Loop path by arc length: u = 0 at the depot (left), 0.5 at the terminal (right), outbound along the back. */
const loop = (() => {
  const p = new THREE.CurvePath(), v = (x, z) => new THREE.Vector3(x, 0, z), k = CR * 0.5523;
  const line = (a, b) => p.add(new THREE.LineCurve3(a, b)), arc = (a, b, c, d) => p.add(new THREE.CubicBezierCurve3(a, b, c, d));
  line(v(-HW, 0), v(-HW, -HD + CR)); arc(v(-HW, -HD + CR), v(-HW, -HD + CR - k), v(-HW + CR - k, -HD), v(-HW + CR, -HD));
  line(v(-HW + CR, -HD), v(HW - CR, -HD)); arc(v(HW - CR, -HD), v(HW - CR + k, -HD), v(HW, -HD + CR - k), v(HW, -HD + CR));
  line(v(HW, -HD + CR), v(HW, HD - CR)); arc(v(HW, HD - CR), v(HW, HD - CR + k), v(HW - CR + k, HD), v(HW - CR, HD));
  line(v(HW - CR, HD), v(-HW + CR, HD)); arc(v(-HW + CR, HD), v(-HW + CR - k, HD), v(-HW, HD - CR + k), v(-HW, HD - CR));
  line(v(-HW, HD - CR), v(-HW, 0));
  return p;
})();
const wrap = (u) => ((u % 1) + 1) % 1;
/* Point on the loop, moved sideways: positive = towards the infield. */
function onLoop(u, off, out) {
  u = wrap(u); loop.getPointAt(u, out); const t = loop.getTangentAt(u);
  out.x += -t.z * off; out.z += t.x * off; return out;
}
const smooth = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * (3 - 2 * x); };
const pull = (u, at, w) => smooth(1 - Math.abs(u - at) / w * 1 + 0.12);

export function createDepot(canvas, { onHover, onSelect, hubAt, restAt, reducedMotion }) {
  const HUB_U = hubAt / 2, REST_U = restAt / 2, FUEL_U = 0.80;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene(); scene.background = new THREE.Color(C.bg);
  scene.add(new THREE.HemisphereLight(0xffffff, 0xd9d3c4, 1.55));
  const sun = new THREE.DirectionalLight(0xfff3e0, 1.9); sun.position.set(-14, 26, 12); sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048); sun.shadow.radius = 5; sun.shadow.bias = -0.0006; sun.shadow.normalBias = 0.04;
  Object.assign(sun.shadow.camera, { left: -27, right: 27, top: 20, bottom: -20, near: 1, far: 70 }); scene.add(sun);

  const disposables = new Set(), keep = (x) => { disposables.add(x); return x; };
  const G = { box: keep(new THREE.BoxGeometry(1, 1, 1)), cyl: keep(new THREE.CylinderGeometry(0.5, 0.5, 1, 14)), cone: keep(new THREE.ConeGeometry(0.5, 1, 7)),
    ball: keep(new THREE.IcosahedronGeometry(0.5, 1)), roof: keep(new THREE.CylinderGeometry(0.5, 0.5, 1, 3)) };

  // ---- groups: one per clickable object, static meshes merged per colour to keep draw calls low
  const groups = {}, bgColor = new THREE.Color(C.bg), hits = [];
  function group(id, tone) { const g = new THREE.Group(); g.userData = { id, tone, mats: {}, parts: {}, lift: 0, dim: 0 }; scene.add(g); groups[id] = g; return g; }
  const mat4 = new THREE.Matrix4(), quat = new THREE.Quaternion(), eul = new THREE.Euler(), pos = new THREE.Vector3(), scl = new THREE.Vector3();
  function part(g, geo, color, x, y, z, sx, sy, sz, ry = 0, rx = 0, rz = 0) {
    mat4.compose(pos.set(x, y, z), quat.setFromEuler(eul.set(rx, ry, rz)), scl.set(sx, sy, sz));
    const n = geo.index ? geo.toNonIndexed() : geo.clone(); n.applyMatrix4(mat4); (g.userData.parts[color] ||= []).push(n);
  }
  const box = (g, c, x, y, z, w, h, d, ry) => part(g, G.box, c, x, y + h / 2, z, w, h, d, ry);
  function material(g, color) {
    return g.userData.mats[color] ||= keep(new THREE.MeshStandardMaterial({ color, roughness: 0.85, metalness: 0, flatShading: true, userData: { base: new THREE.Color(color) } }));
  }
  function bake(g) {
    for (const [color, list] of Object.entries(g.userData.parts)) {
      const total = list.reduce((s, n) => s + n.attributes.position.count, 0), geo = keep(new THREE.BufferGeometry());
      for (const name of ['position', 'normal']) {
        const data = new Float32Array(total * 3); let o = 0;
        list.forEach((n) => { data.set(n.attributes[name].array, o); o += n.attributes[name].array.length; });
        geo.setAttribute(name, new THREE.BufferAttribute(data, 3));
      }
      list.forEach((n) => n.dispose());
      const m = new THREE.Mesh(geo, material(g, +color)); m.castShadow = +color !== C.road && +color !== C.plaza && +color !== C.line; m.receiveShadow = true; g.add(m);
    }
    g.userData.parts = {};
  }
  const hitMat = keep(new THREE.MeshBasicMaterial({ visible: false }));
  function hit(g, x, y, z, w, h, d, r) {
    const m = new THREE.Mesh(G.box, hitMat); m.position.set(x, y + h / 2, z); m.scale.set(w, h, d); m.userData.id = g.userData.id; g.add(m); hits.push(m);
    if (!g.userData.anchor) { g.userData.anchor = new THREE.Vector3(x, y + h, z); g.userData.centre = new THREE.Vector3(x, 0, z); g.userData.radius = r || Math.max(w, d) * 0.62; }
  }
  const person = (g, x, z, c) => { part(g, G.cyl, c, x, 0.34, z, 0.2, 0.42, 0.2); part(g, G.ball, C.skin, x, 0.66, z, 0.2, 0.2, 0.2); };
  const tree = (g, x, z, s = 1) => { part(g, G.cyl, C.trunk, x, 0.25 * s, z, 0.16 * s, 0.5 * s, 0.16 * s); part(g, G.cone, C.tree2, x, 0.95 * s, z, 1.1 * s, 1.1 * s, 1.1 * s); part(g, G.cone, C.tree, x, 1.45 * s, z, 0.8 * s, 0.9 * s, 0.8 * s); };
  const bush = (g, x, z, s = 0.6) => part(g, G.ball, C.tree, x, s * 0.35, z, s, s * 0.8, s);
  function building(g, x, z, w, h, d, roof, wall = C.wall) {
    box(g, wall, x, 0, z, w, h, d); box(g, roof, x, h, z, w + 0.25, 0.22, d + 0.25);
    const n = Math.max(1, Math.round(w / 0.9)), floors = Math.max(1, Math.floor(h / 1.1));
    for (let f = 0; f < floors; f++) for (let i = 0; i < n; i++) box(g, C.blue, x - w / 2 + (i + 0.5) * w / n, 0.35 + f * 1.05, z + d / 2, w / n * 0.55, 0.55, 0.08);
  }

  // ---- land
  const land = group('land', 'none');
  box(land, C.slab, 0, -1.2, -1.2, 46, 0.8, 26); box(land, C.ground, 0, -0.4, -1.2, 45, 0.38, 25);
  [[-19, -9.2, 1.2], [-16.5, -9.8, .9], [-11.6, -10.4, 1.1], [-1.2, -9.4, .85], [-.4, -11.6, 1.2], [10.4, -9.6, 1], [15.5, -9.6, 1.15], [20.3, -8.2, .9], [-19.6, -11.6, 1], [13, -12, 1.1], [18, -11.8, .9], [21, 7.6, 1.1], [17.5, 9.4, .9], [11, 9.7, 1.1], [5, 9.3, .8], [-3.5, 9.8, 1.05], [-9.5, 9.4, .85], [-12.6, 9.9, 1],
    [1, 0.4, .9], [3, -.8, 1.1], [5.2, .8, .85], [7.6, -.2, 1.05], [9.6, 1.4, .9], [-8.6, -.6, .95], [-10.4, .6, .8]].forEach(([x, z, s]) => tree(land, x, z, s));
  [[-.6, -8.8], [9.4, -8.8], [13, -9.1], [8, 9], [1, 9.2], [-7, 9], [4, 1.8], [8.9, -1.4], [-9.6, 1.8], [2, 2.2]].forEach(([x, z]) => bush(land, x, z));
  [[-14, -13, 3], [-.2, -13.6, 3.2], [10.4, -13.2, 3.4]].forEach(([x, z, s]) => part(land, G.ball, C.hill, x, 0, z, s * 1.5, s, s * 0.7));
  part(land, G.cyl, C.blue, 7, -0.01, 2.9, 4.2, 0.06, 1.9); // pond
  bake(land);

  // ---- highway
  const route = group('route', 'both');
  function ribbon(color, a, b, y, from = 0, to = 1, steps = 220) {
    const arr = [], p1 = new THREE.Vector3(), p2 = new THREE.Vector3(), q1 = new THREE.Vector3(), q2 = new THREE.Vector3();
    for (let i = 0; i < steps; i++) {
      const u = from + (to - from) * i / steps, w = from + (to - from) * (i + 1) / steps;
      onLoop(u, a, p1); onLoop(u, b, p2); onLoop(w, a, q1); onLoop(w, b, q2);
      for (const p of [p1, p2, q1, p2, q2, q1]) arr.push(p.x, y, p.z);
    }
    const n = new THREE.BufferGeometry(); n.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3)); n.computeVertexNormals();
    if (n.attributes.normal.getY(0) < 0) { for (let i = 0; i < arr.length; i += 9) for (let k = 0; k < 3; k++) { const t = arr[i + k]; arr[i + k] = arr[i + 3 + k]; arr[i + 3 + k] = t; } n.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3)); n.computeVertexNormals(); }
    (route.userData.parts[color] ||= []).push(n);
  }
  ribbon(C.kerb, -1.6, 1.6, 0.0); ribbon(C.road, -1.4, 1.4, 0.03);
  for (let i = 0; i < 64; i++) ribbon(C.line, -0.05, 0.05, 0.05, i / 64, i / 64 + 0.007, 2);
  const slip = (u0, off) => { // surface under the lay-by that a truck follows
    const pts = []; for (let i = 0; i <= 30; i++) pts.push(u0 - 0.062 + 0.124 * i / 30);
    const arr = [], p = [0, 1, 2, 3].map(() => new THREE.Vector3());
    for (let i = 0; i < 30; i++) {
      const a = pull(pts[i], u0, 0.055) * off + Math.sign(off) * 0.6, b = pull(pts[i + 1], u0, 0.055) * off + Math.sign(off) * 0.6;
      onLoop(pts[i], a - 0.75, p[0]); onLoop(pts[i], a + 0.75, p[1]); onLoop(pts[i + 1], b - 0.75, p[2]); onLoop(pts[i + 1], b + 0.75, p[3]);
      for (const k of [0, 2, 1, 1, 2, 3]) arr.push(p[k].x, 0.02, p[k].z);
    }
    const n = new THREE.BufferGeometry(); n.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3)); n.computeVertexNormals();
    if (n.attributes.normal.getY(0) < 0) { for (let i = 0; i < arr.length; i += 9) for (let k = 0; k < 3; k++) { const t = arr[i + k]; arr[i + k] = arr[i + 3 + k]; arr[i + 3 + k] = t; } n.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3)); n.computeVertexNormals(); }
    (route.userData.parts[C.road] ||= []).push(n);
  };
  slip(HUB_U, BAY.hub + 0.6); slip(REST_U, BAY.rest + 0.6); slip(FUEL_U, BAY.fuel - 0.6);
  // direction sign gantry marks the clickable highway
  const sign = onLoop(0.27, 0, new THREE.Vector3());
  box(route, C.dark, sign.x, 0, sign.z - 1.7, 0.14, 2.5, 0.14); box(route, C.dark, sign.x, 0, sign.z + 1.7, 0.14, 2.5, 0.14);
  box(route, C.dark, sign.x, 2.4, sign.z, 0.12, 0.12, 3.5); box(route, C.evDark, sign.x - 0.05, 1.75, sign.z, 0.1, 0.65, 2.3);
  bake(route); hit(route, sign.x, 0, sign.z, 1.6, 2.6, 3.8, 2.2);
  const flat = (x, z, w, d) => { const m = new THREE.Mesh(G.box, hitMat); m.position.set(x, 0.03, z); m.scale.set(w, 0.06, d); m.userData.id = 'route'; route.add(m); hits.push(m); };
  flat(0, -HD, 2 * (HW - CR), 2.8); flat(0, HD, 2 * (HW - CR), 2.8); flat(HW, 0, 2.8, 3.4); flat(-HW, 0, 2.8, 3.4);

  // ---- depot
  const depot = group('depot', 'both');
  box(depot, C.plaza, -18.4, 0, -1.2, 6.4, 0.06, 9.6);
  building(depot, -20, -3.4, 2.7, 2.5, 4, C.roof);
  box(depot, C.white, -16.4, 0.05, 0, 1.5, 0.14, 7);
  for (const z of [-2.9, 0, 2.9]) { box(depot, C.dark, -16.5, 0.1, z, 0.12, 1.9, 0.12); }
  box(depot, C.roof, -16.5, 1.95, 0, 1.9, 0.14, 7.2); box(depot, C.evSoft, -15.5, 1.8, -1.7, 0.1, 0.3, 2.6); box(depot, C.iceSoft, -15.5, 1.8, 1.7, 0.1, 0.3, 2.6);
  for (const z of [-2, 1.4]) box(depot, C.trunk, -16.9, 0.2, z, 0.3, 0.25, 1.2);
  bush(depot, -21.4, 1.2, .7); bush(depot, -21.2, 2.4, .6);
  bake(depot); hit(depot, -18.2, 0, -1, 6, 2.6, 9, 4.2);

  // ---- maintenance and wash bay
  const maint = group('maintenance', 'none');
  box(maint, C.plaza, -19.2, 0, 7.1, 4.8, 0.06, 4.6);
  box(maint, C.wall, -20.6, 0, 7, 0.2, 2.1, 3.8); box(maint, C.wall, -17.7, 0, 7, 0.2, 2.1, 3.8); box(maint, C.wall, -19.15, 0, 5.2, 3.1, 2.1, 0.2);
  part(maint, G.roof, C.blue, -19.15, 2.45, 7, 3.5, 4.1, 1.3, 0, Math.PI / 2, 0);
  for (const x of [-20.3, -18]) part(maint, G.cyl, C.blue, x, 0.85, 8.6, 0.36, 1.6, 0.36); // wash brushes
  part(maint, G.cyl, C.dark, -16.6, 0.2, 7.8, 0.75, 0.3, 0.75); part(maint, G.cyl, C.dark, -16.6, 0.5, 7.8, 0.75, 0.3, 0.75);
  bake(maint); hit(maint, -19.1, 0, 7, 4.4, 2.7, 4.4, 2.9);

  // ---- charging station, on the highway
  const hub = group('charging', 'ev'), hp = onLoop(HUB_U, BAY.hub, new THREE.Vector3());
  box(hub, C.evSoft, hp.x, 0.03, hp.z + 0.1, 4.6, 0.04, 1.7);
  const cz = hp.z - 1.5; box(hub, C.plaza, hp.x, 0, cz - 0.4, 5.4, 0.08, 2.2);
  for (const dx of [-1.6, 0, 1.6]) { box(hub, C.white, hp.x + dx, 0.08, cz, 0.55, 1.25, 0.42); box(hub, C.ev, hp.x + dx, 0.85, cz + 0.2, 0.4, 0.3, 0.08); box(hub, C.ev, hp.x + dx, 1.33, cz, 0.6, 0.1, 0.46); }
  for (const dx of [-2.5, 2.5]) box(hub, C.dark, hp.x + dx, 0, cz - 1.1, 0.14, 2.5, 0.14);
  part(hub, G.box, C.evDark, hp.x, 2.45, cz - 0.5, 5.6, 0.12, 2.2, 0, 0.16, 0);
  for (let i = -2; i <= 2; i++) part(hub, G.box, C.evSoft, hp.x + i * 1.08, 2.53, cz - 0.5, 0.95, 0.06, 1.9, 0, 0.16, 0);
  bake(hub); hit(hub, hp.x, 0, cz, 5.4, 2.7, 3, 3.1);
  const cable = new THREE.Mesh(keep(new THREE.TubeGeometry(new THREE.QuadraticBezierCurve3(new THREE.Vector3(hp.x - 1.45, 1.0, cz + 0.24), new THREE.Vector3(hp.x - 1.3, 0.15, cz + 0.65), new THREE.Vector3(hp.x - 0.3, 0.45, hp.z - 0.5)), 16, 0.06, 6)), material(hub, C.evDark));
  cable.visible = false; hub.add(cable);

  // ---- rest stop
  const rest = group('rest', 'both'), rp = onLoop(REST_U, BAY.rest, new THREE.Vector3());
  box(rest, C.plaza, rp.x + 0.2, 0, rp.z - 2.1, 5.2, 0.08, 2.6); building(rest, rp.x + 0.7, rp.z - 2.4, 2.8, 1.35, 1.5, C.roof2);
  part(rest, G.cone, C.white, rp.x - 1.7, 1.45, rp.z - 2, 1.5, 0.45, 1.5); part(rest, G.cyl, C.trunk, rp.x - 1.7, 0.7, rp.z - 2, 0.08, 1.4, 0.08); part(rest, G.cyl, C.white, rp.x - 1.7, 0.5, rp.z - 2, 0.8, 0.07, 0.8);
  person(rest, rp.x - 1.1, rp.z - 1.9, C.roof); person(rest, rp.x - 2.2, rp.z - 2.3, C.blue);
  bake(rest); hit(rest, rp.x, 0, rp.z - 1.7, 5.2, 2, 3.4, 3);

  // ---- fuel station, near the depot on the return side
  const fuel = group('fuel', 'ice'), fp = onLoop(FUEL_U, BAY.fuel, new THREE.Vector3());
  box(fuel, C.iceSoft, fp.x, 0.03, fp.z, 4.2, 0.04, 1.6); box(fuel, C.plaza, fp.x, 0, fp.z - 1.7, 4.8, 0.08, 1.9);
  for (const dx of [-0.9, 0.9]) { box(fuel, C.white, fp.x + dx, 0.08, fp.z - 1.3, 0.55, 1.1, 0.4); box(fuel, C.ice, fp.x + dx, 0.75, fp.z - 1.08, 0.42, 0.28, 0.06); box(fuel, C.iceDark, fp.x + dx, 1.18, fp.z - 1.3, 0.6, 0.1, 0.44); }
  for (const dx of [-2, 2]) box(fuel, C.white, fp.x + dx, 0, fp.z - 1.5, 0.18, 2.4, 0.18);
  box(fuel, C.ice, fp.x, 2.4, fp.z - 1.3, 4.7, 0.3, 2.5); box(fuel, C.white, fp.x, 2.5, fp.z - 0.03, 4.72, 0.1, 0.05); building(fuel, fp.x - 0.2, fp.z - 3.1, 2.4, 1.2, 1.2, C.iceSoft);
  bake(fuel); hit(fuel, fp.x, 0, fp.z - 1.7, 4.8, 2.8, 3.6, 3);
  const hose = new THREE.Mesh(keep(new THREE.TubeGeometry(new THREE.QuadraticBezierCurve3(new THREE.Vector3(fp.x + 0.9, 0.9, fp.z - 1.05), new THREE.Vector3(fp.x + 0.6, 0.05, fp.z - 0.8), new THREE.Vector3(fp.x + 0.5, 0.75, fp.z - 0.42)), 14, 0.05, 6)), material(fuel, C.iceDark));
  hose.visible = false; fuel.add(hose);

  // ---- destination terminal
  const term = group('terminal', 'both');
  box(term, C.plaza, 18, 0, 0, 4.8, 0.06, 6.4); building(term, 19, -0.6, 2, 2, 3, C.roof2);
  box(term, C.white, 16.5, 0.05, 0, 1.3, 0.14, 4.6); for (const z of [-1.9, 1.9]) box(term, C.dark, 16.6, 0.1, z, 0.12, 1.7, 0.12); box(term, C.roof2, 16.6, 1.75, 0, 1.6, 0.13, 4.8);
  bake(term); hit(term, 17.8, 0, 0, 4.8, 2.3, 6, 3.3);

  // ---- trucks (model faces +x). Shape and badge differ as well as colour, so the two can be told apart without it.
  const badge = (pts) => { const g = new THREE.ExtrudeGeometry(new THREE.Shape(pts.map(([x, y]) => new THREE.Vector2(x, y))), { depth: 0.04, bevelEnabled: false }); return keep(g); };
  G.bolt = badge([[0.1, 0.5], [-0.3, -0.08], [-0.04, -0.08], [-0.12, -0.5], [0.3, 0.1], [0.04, 0.1]]);
  G.drop = badge(Array.from({ length: 17 }, (_, i) => { const a = Math.PI * (-1.2 + 1.4 * i / 16); return [0.3 * Math.cos(a), -0.16 + 0.3 * Math.sin(a)]; }).concat([[0, 0.5]]));
  function truck(id, tone, main, dark, soft) {
    const g = group(id, tone), ev = id === 'ev', mark = ev ? G.bolt : G.drop;
    box(g, C.dark, -0.05, 0.24, 0, 2.8, 0.14, 0.6);                                                       // chassis
    box(g, main, -0.46, 0.4, 0, 1.98, 1.08, 0.88); box(g, C.white, -0.46, 0.5, 0, 1.99, 0.12, 0.9);       // cargo body
    box(g, dark, -0.46, 1.48, 0, 2.02, 0.05, 0.92); box(g, soft, -1.46, 0.46, 0, 0.03, 0.94, 0.74); box(g, dark, -1.48, 0.46, 0, 0.03, 0.94, 0.04); // roof edge, rear doors
    box(g, main, 1.0, 0.3, 0, 0.7, 0.86, 0.82); box(g, dark, 0.98, 1.16, 0, 0.62, 0.06, 0.8);              // cab
    box(g, C.glass, 1.35, 0.72, 0, 0.03, 0.36, 0.72); box(g, C.glass, 1.06, 0.74, 0, 0.36, 0.3, 0.84);     // windows
    for (const z of [-0.29, 0.29]) box(g, C.white, 1.36, 0.42, z, 0.03, 0.1, 0.16);
    part(g, mark, C.white, -0.46, 1.0, 0.44, 0.78, 0.7, 1); part(g, mark, C.white, -0.46, 1.0, -0.44, 0.78, 0.7, 1, Math.PI);
    part(g, mark, C.white, -0.46, 1.52, 0, 0.9, 0.8, 1, 0, -Math.PI / 2, 0);                               // badge on both sides and the roof
    if (ev) { box(g, soft, -0.02, 0.16, 0, 0.92, 0.24, 0.84); part(g, G.box, main, 0.84, 1.3, 0, 0.42, 0.06, 0.74, 0, 0, -0.5); box(g, soft, 1.36, 0.34, 0, 0.02, 0.05, 0.4); } // battery pack, wind deflector
    else {
      for (const z of [-0.33, 0.33]) { part(g, G.cyl, C.dark, 0.58, 1.12, z, 0.1, 1.2, 0.1); part(g, G.cyl, soft, 0.05, 0.3, z * 1.12, 0.26, 0.62, 0.26, 0, 0, Math.PI / 2); } // exhaust stacks, fuel tanks
      box(g, C.dark, 1.36, 0.4, 0, 0.02, 0.24, 0.34);                                                      // grille
    }
    for (const x of [-1.12, -0.72, 0.98]) for (const z of [-0.36, 0.36]) part(g, G.cyl, C.dark, x, 0.23, z, 0.44, 0.18, 0.44, 0, Math.PI / 2, 0);
    bake(g); hit(g, 0, 0, 0, 3, 1.7, 1.1, 2.1); g.scale.setScalar(1.22); return g;
  }
  const trucks = { ev: truck('ev', 'ev', C.ev, C.evDark, C.evSoft), ice: truck('ice', 'ice', C.ice, C.iceDark, C.iceSoft) };
  const smokeMat = keep(new THREE.MeshBasicMaterial({ color: 0xb9b2a6, transparent: true, opacity: 0.5, depthWrite: false }));
  const smoke = Array.from({ length: 5 }, () => { const m = new THREE.Mesh(G.ball, smokeMat); scene.add(m); return m; });

  // cargo: five crates per truck, shared geometry
  const crates = [];
  for (const id of ['ev', 'ice']) for (let i = 0; i < 5; i++) {
    const g = new THREE.Group(), b = new THREE.Mesh(G.box, material(groups[id], C.crate)), s = new THREE.Mesh(G.box, material(groups[id], id === 'ev' ? C.ev : C.ice));
    b.scale.set(0.42, 0.36, 0.42); b.position.y = 0.18; s.scale.set(0.44, 0.08, 0.44); s.position.y = 0.2; b.castShadow = true; g.add(b, s); scene.add(g); crates.push({ g, id, i });
  }

  // selection ring
  const ringGeo = keep(new THREE.RingGeometry(0.9, 1, 56)); ringGeo.rotateX(-Math.PI / 2);
  const ringMat = keep(new THREE.MeshBasicMaterial({ color: C.ring, transparent: true, opacity: 0.95, side: THREE.DoubleSide }));
  const hoverMat = keep(new THREE.MeshBasicMaterial({ color: C.ring, transparent: true, opacity: 0.4, side: THREE.DoubleSide }));
  const ring = new THREE.Mesh(ringGeo, ringMat), hoverRing = new THREE.Mesh(ringGeo, hoverMat); ring.visible = hoverRing.visible = false; scene.add(ring, hoverRing);

  // ---- camera: orthographic isometric, tightly limited
  const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 200);
  const HOME = new THREE.Vector3(0, 0, -2.6), DIR = new THREE.Vector3().setFromSphericalCoords(60, THREE.MathUtils.degToRad(50), THREE.MathUtils.degToRad(-14));
  cam.position.copy(HOME).add(DIR);
  const onWheel = (e) => { if (!e.ctrlKey) e.stopImmediatePropagation(); }; // plain scrolling belongs to the page
  canvas.addEventListener('wheel', onWheel, { capture: true });
  const controls = new OrbitControls(cam, canvas);
  Object.assign(controls, { enablePan: false, enableDamping: !reducedMotion, dampingFactor: 0.09, rotateSpeed: 0.5, minZoom: 0.85, maxZoom: 3.4, autoRotate: false,
    minPolarAngle: 0.62, maxPolarAngle: 1.12, minAzimuthAngle: -1, maxAzimuthAngle: 0.6 });
  controls.touches = { ONE: null, TWO: THREE.TOUCH.DOLLY_ROTATE }; canvas.style.touchAction = 'pan-y';
  let focus = null, tween = null, size = { w: 1, h: 1 };
  const homeZoom = () => 1;
  function resize() {
    const w = canvas.clientWidth || 1, h = canvas.clientHeight || 1; size = { w, h };
    renderer.setSize(w, h, false);
    const narrow = w / h < 1.15, needW = 49, needH = 25, a = w / h, hh = Math.max(needH / 2, needW / 2 / a) * (narrow ? 0.8 : 1);
    cam.left = -hh * a; cam.right = hh * a; cam.top = hh; cam.bottom = -hh; cam.updateProjectionMatrix(); dirty = true;
  }
  const targetOf = (id) => { const g = groups[id]; return id === 'ev' || id === 'ice' ? g.position.clone().setY(0) : g.userData.centre.clone(); };
  function moveTo(target, zoom, resetAngle) {
    const from = { t: controls.target.clone(), z: cam.zoom, o: cam.position.clone().sub(controls.target) };
    tween = { from, target, zoom, to: resetAngle ? DIR.clone() : from.o.clone(), p: reducedMotion ? 1 : 0 };
  }
  const zoomFor = () => (size.w / size.h < 1.15 ? 2.6 : 1.85);

  // ---- picking
  const ray = new THREE.Raycaster(), ptr = new THREE.Vector2(); let hovered = null, down = null;
  function pick(e) {
    const r = canvas.getBoundingClientRect(); ptr.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1); ray.setFromCamera(ptr, cam);
    const list = ray.intersectObjects(hits, false).map((h) => h.object.userData.id);
    // nearest object wins; the road surface only counts when nothing stands on it
    return list.find((id) => id !== 'route') || list[0] || null;
  }
  const L = (n, f) => { canvas.addEventListener(n, f); return () => canvas.removeEventListener(n, f); };
  const off = [
    L('pointermove', (e) => { if (e.pointerType === 'touch') return; const id = pick(e); if (id !== hovered) { hovered = id; canvas.style.cursor = id ? 'pointer' : 'grab'; } onHover(id, e.offsetX, e.offsetY); }),
    L('pointerleave', () => { hovered = null; onHover(null); }),
    L('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY }; }),
    L('pointerup', (e) => { if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 6) onSelect(pick(e)); down = null; }),
    L('webglcontextlost', (e) => e.preventDefault()),
  ];

  // ---- per-frame state
  let dirty = true, selected = null, mode = 'both';
  const p0 = new THREE.Vector3(), p1 = new THREE.Vector3(), v3 = new THREE.Vector3(), white = new THREE.Color(1, 1, 1);
  const offsetAt = (id, u, charges) => {
    let o = LANE[id];
    if (id === 'ev' && charges) o += (BAY.hub - LANE.ev) * pull(u, HUB_U, 0.055);
    // both trucks use the rest stop, side by side
    o += (BAY.rest - LANE[id]) * pull(u, REST_U, 0.055) * (id === 'ice' ? 0.42 : 1);
    if (id === 'ice') o += (BAY.fuel - LANE.ice) * pull(u, FUEL_U, 0.055);
    return o;
  };
  function place(id, u, charges) {
    const g = trucks[id], e = 0.004; onLoop(u - e, offsetAt(id, wrap(u - e), charges), p0); onLoop(u + e, offsetAt(id, wrap(u + e), charges), p1);
    onLoop(u, offsetAt(id, wrap(u), charges), v3); g.position.x = v3.x; g.position.z = v3.z; g.rotation.y = Math.atan2(-(p1.z - p0.z), p1.x - p0.x);
  }
  /* s: { ev, ice: {u, moving, charging, fuelling, running, charges}, board: 0..1|null, alight: 0..1|null, time } */
  let state = null;
  function setState(s) { state = s; dirty = true; }
  function apply(s, time) {
    for (const id of ['ev', 'ice']) { place(id, s[id].u, s[id].charges); trucks[id].userData.bob = s[id].moving && !reducedMotion ? Math.sin(time * 18 + (id === 'ev' ? 0 : 2)) * 0.012 : 0; }
    cable.visible = !!s.ev.charging; hose.visible = !!s.ice.fuelling;
    crates.forEach(({ g, id, i }) => { // stacked behind the open rear doors: loaded one by one, unloaded further back so the truck does not hide them
      const t = trucks[id], k = s.alight != null ? smooth(s.alight * 1.5 - i * 0.1) : s.board != null ? 1 - smooth(s.board * 1.5 - i * 0.1) : 0;
      const back = 1.6 + k * ((s.alight != null ? 2.7 : 0.75) + Math.floor(i / 2) * 0.55), side = (i % 2 - 0.5) * 0.5 * k, c = Math.cos(t.rotation.y), n = Math.sin(t.rotation.y);
      g.position.set(t.position.x - c * back + n * side, 0.05 + 0.6 * (1 - k) + Math.sin(k * Math.PI) * 0.25, t.position.z + n * back + c * side); g.rotation.y = t.rotation.y; g.visible = k > 0.04;
    });
    const ib = trucks.ice; smoke.forEach((m, i) => {
      const a = (time * 0.7 + i / smoke.length) % 1; m.visible = !!s.ice.running && !reducedMotion && mode !== 'ev';
      const d = 0.7 - a * 1.1; // rises from the exhaust stacks and trails behind the cab
      m.position.set(ib.position.x + Math.cos(ib.rotation.y) * d, 2.1 + a * 0.9, ib.position.z - Math.sin(ib.rotation.y) * d); m.scale.setScalar(0.12 + a * 0.32);
    });
  }
  const project = (v) => { v3.copy(v).project(cam); return { x: (v3.x + 1) / 2 * size.w, y: (1 - v3.y) / 2 * size.h }; };
  function anchor(id) { const g = groups[id]; const a = g.userData.anchor.clone(); if (g === trucks.ev || g === trucks.ice) a.add(g.position); else a.y += g.position.y; return project(a); }

  function render(dt, time) {
    let busy = dirty || !!tween; dirty = false;
    if (state) apply(state, time);
    for (const [id, g] of Object.entries(groups)) {
      const u = g.userData, up = id !== 'route' && id !== 'land' && (hovered === id || selected === id) ? 0.28 : 0, dim = mode !== 'both' && u.tone !== 'both' && u.tone !== 'none' && u.tone !== mode ? 0.78 : 0;
      const k = reducedMotion ? 1 : Math.min(1, dt * 9);
      if (Math.abs(u.lift - up) > 0.002) { u.lift += (up - u.lift) * k; busy = true; } else u.lift = up;
      g.position.y = u.lift + (u.bob || 0);
      if (Math.abs(u.dim - dim) > 0.004 || u.dim !== u.dimApplied) {
        u.dim = Math.abs(u.dim - dim) > 0.004 ? u.dim + (dim - u.dim) * k : dim; u.dimApplied = u.dim; busy = true;
        for (const m of Object.values(u.mats)) m.color.copy(m.userData.base).lerp(bgColor, u.dim);
      }
    }
    for (const [m, id] of [[ring, selected], [hoverRing, hovered !== selected ? hovered : null]]) {
      m.visible = !!id; if (id) { const t = targetOf(id); m.position.set(t.x, 0.09, t.z); m.scale.setScalar(groups[id].userData.radius * (m === ring && !reducedMotion ? 1 + Math.sin(time * 3.2) * 0.025 : 1)); }
    }
    if (tween) {
      tween.p = Math.min(1, tween.p + dt / 0.85); const k = smooth(tween.p), t = tween.target();
      controls.target.lerpVectors(tween.from.t, t, k); cam.position.copy(controls.target).add(v3.lerpVectors(tween.from.o, tween.to, k)); cam.zoom = tween.from.z + (tween.zoom - tween.from.z) * k; cam.updateProjectionMatrix();
      if (tween.p >= 1) tween = null;
    } else if (focus === 'ev' || focus === 'ice') { const d = targetOf(focus).sub(controls.target); controls.target.add(d); cam.position.add(d); }
    controls.update(); renderer.render(scene, cam); return busy;
  }
  const ro = new ResizeObserver(resize); ro.observe(canvas); resize();

  return {
    render, setState, anchor,
    ids: Object.keys(groups).filter((k) => k !== 'land'),
    select(id) { selected = id; focus = id; if (id) moveTo(() => targetOf(id), zoomFor(id)); else moveTo(() => HOME, homeZoom()); dirty = true; },
    reset() { selected = null; focus = null; moveTo(() => HOME, homeZoom(), true); },
    zoom(f) { const z = THREE.MathUtils.clamp(cam.zoom * f, controls.minZoom, controls.maxZoom), t = focus; moveTo(t ? () => targetOf(t) : () => controls.target.clone(), z); },
    setMode(m) { mode = m; dirty = true; },
    hover(id) { hovered = id; dirty = true; },
    info: () => renderer.info,
    dispose() {
      off.forEach((f) => f()); canvas.removeEventListener('wheel', onWheel, { capture: true }); ro.disconnect(); controls.dispose();
      disposables.forEach((d) => d.dispose()); sun.shadow.map?.dispose(); renderer.dispose(); scene.clear();
    },
    FUEL_U,
  };
}
