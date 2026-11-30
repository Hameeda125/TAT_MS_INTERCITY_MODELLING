#!/usr/bin/env node
/*
 * Step 2 of the dashboard build: turn Hameeda's current training pairs (Part 1)
 * and exported models (step 1) into the data files the dashboard pages read.
 *
 *   node tools/dashboard/build_dashboard.js --part1 ../TAT_MS_INTERCITY --modelling . \
 *        --dl build/dl_models.json --out site/data
 *
 * Writes
 *   site/data/model_bundle.js     self.TAT_BUNDLE   -> EV TAT Estimator (method, fitted ratios, DL weights, charging specs)
 *   site/data/trips.js            window.TAT_TRIPS  -> TAT Energy Dashboard (one row per bus trip, energy from the physics model)
 *   build/hybrid_validation.json  per-pair validation -> Model health page (export_dashboard_data.py --hybrid)
 *
 * It uses the dashboard's own engine (dashboard/tat_estimator.js) for every
 * calculation, so the numbers built here and the numbers the browser computes
 * can never drift apart.
 */
"use strict";
const fs = require("fs");
const path = require("path");
const { execSync } = require("child_process");

const args = {};
process.argv.slice(2).forEach((a, i, all) => { if (a.startsWith("--")) args[a.slice(2)] = all[i + 1]; });
const PART1 = path.resolve(args.part1 || "../TAT_MS_INTERCITY");
const MODELLING = path.resolve(args.modelling || ".");
const OUT = path.resolve(args.out || "site/data");
const DLJSON = path.resolve(args.dl || "build/dl_models.json");
const BUILD = path.resolve(args.build || "build");
const HERE = __dirname;
const ROOT = path.resolve(HERE, "..", "..");

const XLSX = require(args.xlsx || "xlsx");
global.XLSX = XLSX;
global.TAT_BUNDLE = {};
const T = require(path.join(ROOT, "dashboard", "tat_estimator.js"));

const cfgPath = path.join(ROOT, "config", "dashboard_config.json");
const CFG = fs.existsSync(cfgPath) ? JSON.parse(fs.readFileSync(cfgPath, "utf8")) : {};
const PRIMARY = (CFG.primary_method || "FULL_DL").toUpperCase();
const DWELL = CFG.dwell_mode || "ratio";              // "ratio" | "median"
const ELEV = CFG.net_elevation_m || {};
const CORRIDOR_NAMES = CFG.corridor_names || {};

// ------------------------------------------------------------------ helpers
const PH = { CHARGING: "CHARGING_REFUELING", STOP: "STOP", IDLE: "IDLE", INCH: "INCHING", ACC: "ACC", DEC: "DEC", CRUISE: "CRUISE" };
const ORDER = ["CHARGING", "STOP", "IDLE", "INCH", "ACC", "DEC", "CRUISE"];
const PLACE = { madhuravoyal: "Maduravoyal", maduravoyal: "Maduravoyal", "silk board": "Silk Board", silkboard: "Silk Board",
  madiwala: "Madiwala", chennai: "Chennai", pondicherry: "Pondicherry", pondi: "Pondicherry" };
function canonDir(s) {
  const parts = String(s).split(/\s*(?:→|->|\bto\b)\s*/i);
  if (parts.length !== 2) return String(s).trim();
  const c = (p) => PLACE[p.trim().toLowerCase()] || p.trim();
  return c(parts[0]) + " → " + c(parts[1]);
}
function corridorOf(dir) {
  if (CORRIDOR_NAMES[dir]) return CORRIDOR_NAMES[dir];
  const [a, b] = dir.split(" → ");
  // keep the naming the dashboard design uses: Chennai first, Maduravoyal first
  const first = [a, b].find((x) => x === "Chennai" || x === "Maduravoyal") || [a, b].sort()[0];
  return first + " ↔ " + (first === a ? b : a);
}
const r4 = (v) => (v == null || !Number.isFinite(v) ? null : Math.round(v * 10000) / 10000);
const isoDate = (s) => { const m = String(s).match(/(\d{1,2})[-\/.](\d{1,2})[-\/.](\d{4})/); return m ? `${m[3]}-${m[2].padStart(2, "0")}-${m[1].padStart(2, "0")}` : null; };
const hours = (v) => { if (typeof v === "number") return (v % 1) * 24; const m = String(v).match(/(\d{1,2}):(\d{2})(?::(\d{2}))?/); return m ? +m[1] + m[2] / 60 + (+(m[3] || 0)) / 3600 : 0; };
const sha256 = (p) => require("crypto").createHash("sha256").update(fs.readFileSync(p)).digest("hex");
const git = (dir, a) => { try { return execSync(`git -C "${dir}" ${a}`, { stdio: ["ignore", "pipe", "ignore"] }).toString().trim(); } catch (e) { return null; } };
const quantile = T.quantile, median = T.median;

// ------------------------------------------------------- 1. training pairs
const TDIR = path.join(PART1, "Data", "Results", "Master_Summary", "Training_Data");
function loadPairs(file, cls) {
  const p = path.join(TDIR, file);
  if (!fs.existsSync(p)) throw new Error("Training file missing: " + p);
  const R = XLSX.utils.sheet_to_json(XLSX.readFile(p).Sheets["01_Training_Data"], { header: 1, raw: true, defval: null });
  const h = R.findIndex((r) => r && r[1] === "Pair ID");
  if (h < 0) throw new Error(file + ": header row with 'Pair ID' not found");
  const H = R[h];
  const need = ["Pair ID", "Route Direction", "EV Date", "ICE Date", "EV Start Time", "ICE Start Time", "EV Total TAT (min)"];
  const lost = need.filter((k) => H.indexOf(k) < 0);
  if (lost.length) throw new Error(file + ": columns missing " + lost.join(", "));
  return R.slice(h + 1).filter((r) => r && r[1]).map((r) => {
    const g = (k) => r[H.indexOf(k)];
    const dir = canonDir(g("Route Direction"));
    const side = (v) => {
      const t = {}, d = {};
      for (const [k, n] of Object.entries(PH)) { t[k] = +g(`${v} ${n} Time (min)`) || 0; d[k] = +g(`${v} ${n} Distance (km)`) || 0; }
      return { t, d, date: g(`${v} Date`), start: g(`${v} Start Time`), direction: dir };
    };
    const ev = side("EV"), ice = side("ICE");
    const p = T.makePair(g("Pair ID"), g("Pair Class") || cls, ev, ice);
    p.dir = dir;
    p.evDay = g("EV Date") + "|" + dir;                        // one physical EV recording
    p.iceTrip = g("ICE Date") + " " + g("ICE Start Time") + "|" + dir;
    p.raw = { ev, ice, evDate: g("EV Date"), iceDate: g("ICE Date"), evStart: g("EV Start Time"), iceStart: g("ICE Start Time") };
    return p;
  });
}
const pairs = [...loadPairs("EV_ICE_Training_STRICT.xlsx", "STRICT"), ...loadPairs("EV_ICE_Training_NONSTRICT.xlsx", "NONSTRICT")]
  .sort((a, b) => a.id.localeCompare(b.id));
const unknownRoute = pairs.filter((p) => !p.route).map((p) => p.id + " (" + p.dir + ")");

// --------------------------------------------- 2. hybrid fit + validation
const DLM = fs.existsSync(DLJSON) ? JSON.parse(fs.readFileSync(DLJSON, "utf8")) : { scopes: {}, problems: ["dl_models.json not found"] };
const CH = Object.assign({ batteryKWh: 423, kWhPerKm: 1.30, chargingEff: 0.90, chargerKW: 180, socStart: 0.90, socMin: 0.20, socTarget: 0.80 }, DLM.charging || {});
function physCharge(km) {
  const e = km * CH.kWhPerKm, u = CH.batteryKWh * (CH.socStart - CH.socMin);
  return Math.max(0, e - u) / CH.chargingEff / CH.chargerKW * 60;
}
function hybridPredict(model, p) {
  const pr = T.predictEV(model, p.ice, p.route, { stationaryMode: DWELL });
  return pr.tat - pr.t.CHARGING + physCharge(p.ice.dist);
}
const strip = (m) => JSON.parse(JSON.stringify(m, (k, v) => (typeof v === "number" && !Number.isFinite(v) ? null : v)));
const SCOPES = { COMBINED: pairs, STRICT: pairs.filter((p) => p.cls === "STRICT"), NONSTRICT: pairs.filter((p) => p.cls === "NONSTRICT") };
const errStats = (e, y) => {
  const a = e.filter(Number.isFinite);
  return { n: a.length, mae: a.reduce((s, x) => s + Math.abs(x), 0) / a.length, medAE: median(a.map(Math.abs)),
    rmse: Math.sqrt(a.reduce((s, x) => s + x * x, 0) / a.length),
    relP10: quantile(e.map((x, i) => x / y[i]), 0.1), relP90: quantile(e.map((x, i) => x / y[i]), 0.9) };
};
const perPair = {};
const hybrid = { method: "HYBRID", dwell_mode: DWELL, scopes: {} };
for (const [sc, set] of Object.entries(SCOPES)) {
  if (set.length < 4) continue;
  // validation: hold out every pair that shares the EV recording (same day, same direction)
  // or the diesel trip; fit on the remaining pairs of the same scope.
  const preds = set.map((p) => {
    const train = SCOPES[sc].filter((q) => q.evDay !== p.evDay && q.iceTrip !== p.iceTrip);
    return hybridPredict(T.fitModel(train), p);
  });
  const y = set.map((p) => p.ev.tat), e = preds.map((v, i) => v - y[i]);
  set.forEach((p, i) => { (perPair[p.id] = perPair[p.id] || {})["hybrid_" + sc] = preds[i]; });
  const ident = errStats(set.map((p) => p.ice.tat - p.ev.tat), y);
  hybrid.scopes[sc] = { model: strip(T.fitModel(set)), n_pairs: set.length, dwell_mode: DWELL,
    n_ev_recordings: new Set(set.map((p) => p.evDay)).size,
    validation: Object.assign(errStats(e, y), { cv: "leave-one-EV-recording-out (pairs sharing the EV recording or the diesel trip held out together)" }),
    identity: ident };
}

// Fewer than 30 pairs is too few for a 10–90% error band: such scopes use the wider of their own band and the combined band.
for (const [sc, h] of Object.entries(hybrid.scopes)) {
  const c = hybrid.scopes.COMBINED;
  if (sc !== "COMBINED" && c && h.n_pairs < 30) {
    h.validation.relP10 = Math.min(h.validation.relP10, c.validation.relP10);
    h.validation.relP90 = Math.max(h.validation.relP90, c.validation.relP90);
    h.validation.band_note = "band widened to the combined band (fewer than 30 pairs)";
  }
}

// ------------------------------------------------- 3. DL scored on today's data
// The DL ensemble sees each pair's diesel phase parameters, exactly as in the browser.
const dlScore = {};
for (const [sc, m] of Object.entries(DLM.scopes || {})) {
  const trainedRows = m.rows;
  const inp = (p) => {
    const s = p.ice, mov = s.t.INCH + s.t.ACC + s.t.DEC + s.t.CRUISE, km = s.d.INCH + s.d.ACC + s.d.DEC + s.d.CRUISE;
    const o = { "ICE Total Distance (km)": s.dist, "ICE Total TAT (min)": s.tat, "ICE Average Moving Speed (km/h)": mov > 0 ? km / mov * 60 : 0 };
    [["STOP", "STOP"], ["IDLE", "IDLE"], ["INCHING", "INCH"], ["ACC", "ACC"], ["DEC", "DEC"], ["CRUISE", "CRUISE"]].forEach(([h, e]) => {
      o["ICE " + h + " Time (min)"] = s.t[e]; o["ICE " + h + " Distance (km)"] = s.d[e]; });
    return o;
  };
  const net = (mm, x) => {
    const xs = mm.inputs.map((k, i) => (x[k] - mm.x.mean[i]) / mm.x.scale[i]);
    const lin = (W, b, v) => W.map((row, i) => row.reduce((s, w, j) => s + w * v[j], b[i]));
    const relu = (v) => v.map((a) => (a > 0 ? a : 0));
    const outs = mm.seeds.map((p) => {
      const L = Object.keys(p).map((k) => k.match(/^(.*?)(\d+)\.weight$/)).filter(Boolean).sort((a, b) => +a[2] - +b[2]);
      let v = xs;
      L.forEach((m2, k) => { v = lin(p[m2[1] + m2[2] + ".weight"], p[m2[1] + m2[2] + ".bias"], v); if (k < L.length - 1) v = relu(v); });
      return v;
    });
    const r = {}; mm.targets.forEach((t, i) => { r[t] = Math.max(0, outs.reduce((s, o) => s + o[i], 0) / outs.length * mm.y.scale[i] + mm.y.mean[i]); });
    return r;
  };
  const set = SCOPES[sc] || [];
  // every input the model asks for must be something the browser engine measures
  if (set.length) {
    const have = Object.keys(inp(set[0]));
    const unknown = m.inputs.filter((k) => have.indexOf(k) < 0);
    if (unknown.length) throw new Error(`${sc} model asks for inputs the dashboard cannot compute from a GPS file: ${unknown.join(", ")}. ` +
      "Add them to iceParams() in dashboard/tat_estimator.js (and to inp() here), or train without them.");
  }
  const p6 = ["STOP", "IDLE", "INCHING", "ACC", "DEC", "CRUISE"];
  const preds = set.map((p) => { const r = net(m, inp(p)); return p6.reduce((s, h) => s + r["EV " + h + " Time (min)"], 0) + physCharge(p.ice.dist); });
  set.forEach((p, i) => { (perPair[p.id] = perPair[p.id] || {})["dl_" + sc] = preds[i]; });
  dlScore[sc] = Object.assign(errStats(preds.map((v, i) => v - set[i].ev.tat), set.map((p) => p.ev.tat)),
    { note: "in-sample for pairs the model was trained on; see saved pair-LOPO accuracy for its own out-of-sample figure", trained_rows: trainedRows });
}

// --------------------------------------------------- 4. trips for the energy dashboard
const P = T.ENERGY_DEFAULTS;
const seen = new Set();
const trips = [];
pairs.forEach((p) => {
  [["EV", p.raw.ev, p.raw.evDate, p.raw.evStart], ["Diesel", p.raw.ice, p.raw.iceDate, p.raw.iceStart]].forEach(([type, s, date, start]) => {
    const t = ORDER.map((k) => s.t[k]), d = ORDER.map((k) => s.d[k]);
    const km = d.reduce((a, b) => a + b, 0), total = t.reduce((a, b) => a + b, 0);
    const op = total - s.t.CHARGING, stat = s.t.STOP + s.t.IDLE, mov = op - stat;
    const movKm = s.d.INCH + s.d.ACC + s.d.DEC + s.d.CRUISE;
    const dh = ELEV[p.dir] != null ? ELEV[p.dir] : (T.ROUTES.find((r) => r.id === p.route) || {}).netElev || 0;
    const e = T.energy(type === "EV" ? "EV" : "Diesel", s.t, s.d, dh, P);
    const key = type + "|" + p.dir + "|" + date + "|" + start;
    const u = seen.has(key) ? 0 : 1; seen.add(key);
    trips.push({
      id: "T" + String(trips.length + 1).padStart(3, "0"), pair: p.id, date: isoDate(date), type,
      cor: corridorOf(p.dir), dir: p.dir, start: Math.round(hours(start) * 1000) / 1000,
      t: t.map(r4), d: d.map(r4), ok: "OK", u, km: r4(km), tripH: r4(total / 60), opH: r4(op / 60), statH: r4(stat / 60), movH: r4(mov / 60),
      spd: r4(mov > 0 ? movKm / (mov / 60) : 0), wheel: r4(e.wheel), prop: r4(e.prop), aux: r4(e.aux), idle: r4(e.idle), regen: r4(e.regen),
      E: r4(e.kWh), L: type === "EV" ? null : r4(e.litres), grid: type === "EV" ? r4(e.gridKWh) : null,
      sec: r4(e.kWh / km), eff: r4(km / e.kWh), kmL: type === "EV" ? null : r4(km / e.litres), pt: r4(e.wheel / e.kWh),
      cost: r4(e.cost), co2: r4(e.co2), cpk: r4(e.cost / km), co2pk: r4(e.co2 / km), dh, ke: r4(e.ke), rl: r4(e.rl), brake: r4(e.brake), cls: p.cls,
    });
  });
});

// ------------------------------------------------------------------ 5. write
const hashes = {};
fs.readdirSync(TDIR).filter((f) => /^EV_ICE_Training_.*\.xlsx$/.test(f)).forEach((f) => { hashes[f] = sha256(path.join(TDIR, f)); });
const meta = {
  generated_utc: new Date().toISOString().replace(/\.\d+Z$/, "Z"),
  data_version: require("crypto").createHash("sha256").update(Object.values(hashes).sort().join("")).digest("hex").slice(0, 12),
  part1_commit: (git(PART1, "rev-parse HEAD") || "").slice(0, 7), part1_date: git(PART1, "log -1 --format=%cI"),
  modelling_commit: (git(MODELLING, "rev-parse HEAD") || "").slice(0, 7), modelling_date: git(MODELLING, "log -1 --format=%cI"),
  pairs: pairs.length, strict: SCOPES.STRICT.length, nonstrict: SCOPES.NONSTRICT.length,
  ev_recordings: new Set(pairs.map((p) => p.evDay)).size, training_sha256: hashes,
  unknown_routes: unknownRoute,
};
const bundle = {
  schema: "tat-bundle/1", meta, primary_method: PRIMARY, charging: CH,
  hybrid, dl: { scopes: DLM.scopes || {}, problems: DLM.problems || [], scored_on_current_pairs: dlScore },
};
fs.mkdirSync(OUT, { recursive: true });
fs.mkdirSync(BUILD, { recursive: true });
fs.writeFileSync(path.join(OUT, "model_bundle.js"), "/* generated by tools/dashboard/build_dashboard.js — do not edit */\nself.TAT_BUNDLE=" + JSON.stringify(bundle) + ";\n");
fs.writeFileSync(path.join(OUT, "trips.js"), "/* generated by tools/dashboard/build_dashboard.js — do not edit */\nwindow.TAT_TRIPS_META=" +
  JSON.stringify({ data_version: meta.data_version, generated_utc: meta.generated_utc, part1_commit: meta.part1_commit, pairs: meta.pairs }) +
  ";\nwindow.TAT_TRIPS=" + JSON.stringify(trips) + ";\n");
fs.writeFileSync(path.join(BUILD, "hybrid_validation.json"), JSON.stringify({ meta, primary: PRIMARY,
  scopes: Object.fromEntries(Object.entries(hybrid.scopes).map(([k, v]) => [k, { n: v.n_pairs, validation: v.validation, identity: v.identity }])),
  dl_scored: dlScore, per_pair: perPair }, null, 1));
const hc = hybrid.scopes.COMBINED, hs = hybrid.scopes.STRICT;
console.log(`built ${OUT}: ${pairs.length} pairs, ${trips.length} trips | primary ${PRIMARY} | hybrid MAE combined ${hc ? hc.validation.mae.toFixed(1) : "–"} min` +
  (hs ? `, strict ${hs.validation.mae.toFixed(1)} min` : "") + (unknownRoute.length ? ` | unknown routes: ${unknownRoute.join("; ")}` : ""));
