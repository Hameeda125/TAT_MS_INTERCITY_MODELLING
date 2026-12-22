/* tat_estimator.js — EV-equivalent TAT from a raw diesel GPS file (automated build).
 * Processing: JavaScript port of TAT_MS_INTERCITY / ice_processing.py rules (verified identical ICE parameters).
 * Prediction: method and all fitted numbers come from data/model_bundle.js (self.TAT_BUNDLE), which
 * GitHub Actions rebuilds from Hameeda's repositories on every push. This file holds no data.
 * Charging + assembly: charging_time.py and final_tat_assembly.py rules. Usage: see the API block at the end. */
/*
 * TAT engine — browser + Node.
 * JavaScript port of the core of the TAT_MS_INTERCITY Python pipeline
 * (telemetry_standardizer, data_cleaner, feature_engineering,
 * phase_segmentation automatic rules, tat_computation, dashboard_builder
 * energy model) plus an EV-equivalent predictor trained on measured pairs.
 *
 * Needs SheetJS (global XLSX in the browser, require('xlsx') in Node) only
 * for readWorkbook / readTrainingWorkbook.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.TAT = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // ---------------------------------------------------------------- constants
  const R_EARTH_M = 6371008.8;                 // feature_engineering.EARTH_RADIUS_M
  const STATIONARY_GAP_SPEED_KMH = 1.0;        // phase_segmentation
  const RECORDED_ZERO_SPEED_MAX_KMH = 0.5;
  const MIN_ZERO_EPISODE_INTERVALS = 2;
  const STOP_THRESHOLD_S = 180;                // INTERCITY STOP vs IDLE
  const INCH_MIN = 1, INCH_MAX = 5;
  const ACC_T = 0.14;
  const SPEED_INTERP_MAX_GAP_S = 60;           // settings.yaml cleaning
  const MAX_TRIP_GAP_S = 3 * 3600;
  const LONG_TRIP_KM = 200;            // unknown routes: EV charging assumed beyond this
  const SPIKE_MIN_JUMP_M = 500, SPIKE_IMPOSSIBLE_KMH = 200, SPIKE_BRIDGE_KMH = 160;
  const PHASES = ["CHARGING", "STOP", "IDLE", "INCH", "ACC", "DEC", "CRUISE"];
  const MOVING = ["INCH", "ACC", "DEC", "CRUISE"];
  const PHASE_LABEL = { CHARGING: "Charging / refuelling", STOP: "Stop", IDLE: "Idle",
    INCH: "Inching", ACC: "Acceleration", DEC: "Deceleration", CRUISE: "Cruise" };

  // ------------------------------------------------------------------ helpers
  const toRad = (d) => (d * Math.PI) / 180;
  function haversine(lat1, lon1, lat2, lon2) {
    const dLat = toRad(lat2 - lat1), dLon = toRad(lon2 - lon1);
    let h = Math.sin(dLat / 2) ** 2 + Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
    h = Math.min(1, Math.max(0, h));
    return R_EARTH_M * 2 * Math.atan2(Math.sqrt(h), Math.sqrt(1 - h));
  }
  const norm = (s) => String(s == null ? "" : s).trim().toLowerCase().replace(/\s+/g, "");
  const num = (v) => {
    if (v == null || v === "") return NaN;
    if (typeof v === "number") return v;
    const n = parseFloat(String(v).replace(/,/g, "").trim());
    return Number.isFinite(n) ? n : NaN;
  };
  const median = (a) => { const s = a.filter(Number.isFinite).sort((x, y) => x - y); if (!s.length) return NaN; const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
  const quantile = (a, q) => { const s = a.filter(Number.isFinite).sort((x, y) => x - y); if (!s.length) return NaN; const p = (s.length - 1) * q, lo = Math.floor(p), hi = Math.ceil(p); return s[lo] + (s[hi] - s[lo]) * (p - lo); };
  const sum = (a) => a.reduce((x, y) => x + (Number.isFinite(y) ? y : 0), 0);

  // Timestamps are handled as "naive local" milliseconds (Date.UTC fields),
  // so no time-zone shifts can creep in.
  function excelSerialToMs(serial) { return Math.round((serial - 25569) * 86400000); }
  function parseTimestamp(v) {
    if (v == null || v === "") return NaN;
    if (typeof v === "number") return v > 20000 && v < 80000 ? excelSerialToMs(v) : NaN;
    if (v instanceof Date) return Date.UTC(v.getFullYear(), v.getMonth(), v.getDate(), v.getHours(), v.getMinutes(), v.getSeconds(), v.getMilliseconds());
    const s = String(v).trim();
    // dd/mm/yyyy hh:mm[:ss[.fff]] [AM|PM]   (pipeline uses dayfirst=True)
    let m = s.match(/^(\d{1,2})[\/\-.](\d{1,2})[\/\-.](\d{2,4})[ T,]+(\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?\s*([AaPp][Mm])?$/);
    if (m) {
      let [, d, mo, y, h, mi, se, fr, ap] = m; y = +y; if (y < 100) y += 2000; h = +h;
      if (ap) { const pm = /p/i.test(ap); if (pm && h < 12) h += 12; if (!pm && h === 12) h = 0; }
      return Date.UTC(y, +mo - 1, +d, h, +mi, +(se || 0), fr ? Math.round(+("0." + fr) * 1000) : 0);
    }
    // ISO yyyy-mm-dd hh:mm:ss
    m = s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})[ T](\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?/);
    if (m) { const [, y, mo, d, h, mi, se, fr] = m; return Date.UTC(+y, +mo - 1, +d, +h, +mi, +(se || 0), fr ? Math.round(+("0." + fr) * 1000) : 0); }
    return NaN;
  }
  function fmtClock(ms) { if (!Number.isFinite(ms)) return ""; const d = new Date(ms); return String(d.getUTCHours()).padStart(2, "0") + ":" + String(d.getUTCMinutes()).padStart(2, "0"); }
  function fmtDate(ms) { if (!Number.isFinite(ms)) return ""; const d = new Date(ms); return String(d.getUTCDate()).padStart(2, "0") + "-" + String(d.getUTCMonth() + 1).padStart(2, "0") + "-" + d.getUTCFullYear(); }
  function fmtHM(min) { if (!Number.isFinite(min)) return "–"; const neg = min < 0; min = Math.abs(Math.round(min)); const h = Math.floor(min / 60), m = min % 60; return (neg ? "−" : "") + (h ? h + "h " + String(m).padStart(2, "0") + "m" : m + " min"); }

  // ------------------------------------------------------- 1. read telemetry
  // Supported schemas (telemetry_standardizer + schema_detector):
  //   DEVICE_RAW        Packet Time, Lat-Lng, Speed  (+ Address)
  //   MOBILE_RAW        Timestamp, Latitude, Longitude, Speed(km/h)
  //   MOBILE_PROCESSED  ... + Speed(m/s)
  //   PIPELINE_CROPPED  Timestamp, Latitude, Longitude, Speed (km/h)  (pipeline output)
  function detectSchema(headers) {
    const h = headers.map(norm);
    const has = (k) => h.indexOf(k) >= 0;
    if (has("packettime") && has("lat-lng") && has("speed")) return "DEVICE_RAW";
    if (has("timestamp") && has("latitude") && has("longitude") && has("speed(km/h)")) return h.indexOf("speed(m/s)") >= 0 ? "MOBILE_PROCESSED" : "MOBILE_RAW";
    if (has("timestamp") && has("latitude") && has("longitude") && has("speed(m/s)")) return "MOBILE_PROCESSED";
    // generic fallback: any lat/lon/time/speed-ish columns
    const find = (re) => h.findIndex((x) => re.test(x));
    if (find(/^(lat|latitude)$/) >= 0 && find(/^(lon|lng|long|longitude)$/) >= 0 && find(/time/) >= 0) return "GENERIC";
    return null;
  }

  function rowsFromSheet(rows2d) {
    // find header row within first 15 rows
    for (let r = 0; r < Math.min(15, rows2d.length); r++) {
      const headers = (rows2d[r] || []).map((x) => (x == null ? "" : String(x)));
      const schema = detectSchema(headers);
      if (schema) return { schema, headers, data: rows2d.slice(r + 1) };
    }
    return null;
  }

  function standardize(found) {
    const h = found.headers.map(norm);
    const col = (...names) => { for (const n of names) { const i = h.indexOf(n); if (i >= 0) return i; } return -1; };
    const fcol = (re) => h.findIndex((x) => re.test(x));
    let iT, iLat, iLon, iLL, iV, iVms, iAddr = col("address");
    if (found.schema === "DEVICE_RAW") { iT = col("packettime"); iLL = col("lat-lng"); iV = col("speed"); }
    else if (found.schema === "GENERIC") {
      iT = fcol(/^(timestamp|packettime|time|datetime|gpstime)$/); if (iT < 0) iT = fcol(/time/);
      iLat = fcol(/^(lat|latitude)$/); iLon = fcol(/^(lon|lng|long|longitude)$/);
      iV = fcol(/^speed(\(km\/h\)|kmh|_kmh)?$/); iVms = col("speed(m/s)");
    } else { iT = col("timestamp"); iLat = col("latitude"); iLon = col("longitude"); iV = col("speed(km/h)"); iVms = col("speed(m/s)"); }
    const out = [];
    found.data.forEach((r, k) => {
      if (!r) return;
      let lat, lon;
      if (iLL >= 0 && iLL !== undefined) { const parts = String(r[iLL] == null ? "" : r[iLL]).split(","); lat = num(parts[0]); lon = num(parts[1]); }
      else { lat = num(r[iLat]); lon = num(r[iLon]); }
      let v = iV >= 0 ? num(r[iV]) : NaN;
      if (!Number.isFinite(v) && iVms >= 0) v = num(r[iVms]) * 3.6;
      out.push({ t: parseTimestamp(r[iT]), lat, lon, v, addr: iAddr >= 0 && r[iAddr] != null ? String(r[iAddr]) : "", src: k + 2 });
    });
    return out;
  }

  // Read the first sheet that matches a telemetry schema. `XLSXlib` is SheetJS.
  function readWorkbook(XLSXlib, data, opts) {
    const wb = XLSXlib.read(data, Object.assign({ type: "array", cellDates: false }, opts || {}));
    const names = wb.SheetNames;
    for (const name of names) {
      const rows2d = XLSXlib.utils.sheet_to_json(wb.Sheets[name], { header: 1, raw: true, defval: null });
      const found = rowsFromSheet(rows2d);
      if (found) return { schema: found.schema, sheet: name, rows: standardize(found), workbook: wb };
    }
    throw new Error("No sheet looks like GPS telemetry. Expected columns such as Packet Time, Lat-Lng, Speed (GPS device export) or Timestamp, Latitude, Longitude, Speed(km/h) (mobile export).");
  }

  // --------------------------------------------------------------- 2. clean
  function clean(rows) {
    const audit = { input: rows.length, invalid: 0, duplicates: 0, spikes: 0, speedRecovered: 0, speedUnresolved: 0 };
    let r = rows.filter((x) => {
      const ok = Number.isFinite(x.t) && Number.isFinite(x.lat) && Number.isFinite(x.lon) && Math.abs(x.lat) <= 90 && Math.abs(x.lon) <= 180 && !(x.lat === 0 && x.lon === 0);
      if (!ok) audit.invalid++;
      return ok;
    });
    r = r.map((x, i) => Object.assign({}, x, { _i: i })).sort((a, b) => a.t - b.t || a._i - b._i);
    const seen = new Set();
    r = r.filter((x) => { const k = x.t + "|" + x.lat + "|" + x.lon + "|" + x.v; if (seen.has(k)) { audit.duplicates++; return false; } seen.add(k); return true; });
    // isolated GPS spikes (data_cleaner.repair_isolated_gps_spikes)
    for (let i = 1; i < r.length - 1; i++) {
      const a = r[i - 1], b = r[i], c = r[i + 1];
      const d1 = haversine(a.lat, a.lon, b.lat, b.lon), d2 = haversine(b.lat, b.lon, c.lat, c.lon), d13 = haversine(a.lat, a.lon, c.lat, c.lon);
      const g1 = (b.t - a.t) / 1000, g2 = (c.t - b.t) / 1000, g13 = (c.t - a.t) / 1000;
      if (g1 <= 0 || g2 <= 0 || g13 <= 0) continue;
      const s1 = d1 / g1 * 3.6, s2 = d2 / g2 * 3.6, s13 = d13 / g13 * 3.6;
      if (d1 >= SPIKE_MIN_JUMP_M && d2 >= SPIKE_MIN_JUMP_M && s1 > SPIKE_IMPOSSIBLE_KMH && s2 > SPIKE_IMPOSSIBLE_KMH && s13 <= SPIKE_BRIDGE_KMH) {
        const f = g1 / g13;
        b.lat = a.lat + (c.lat - a.lat) * f; b.lon = a.lon + (c.lon - a.lon) * f; audit.spikes++;
      }
    }
    // invalid speeds: interpolate by time when bounded by valid values within 60 s
    const valid = (v) => Number.isFinite(v) && v >= 0;
    for (let i = 0; i < r.length; i++) {
      if (valid(r[i].v)) continue;
      let j = i; while (j < r.length && !valid(r[j].v)) j++;
      const L = i - 1, Rr = j;
      for (let k = i; k < j; k++) {
        if (L >= 0 && Rr < r.length && (r[Rr].t - r[L].t) / 1000 <= SPEED_INTERP_MAX_GAP_S && r[Rr].t > r[L].t) {
          r[k].v = r[L].v + (r[Rr].v - r[L].v) * (r[k].t - r[L].t) / (r[Rr].t - r[L].t); audit.speedRecovered++;
        } else audit.speedUnresolved++;
      }
      i = j;
    }
    // device exports carry placeholder points (e.g. a 00:00:00 first row far
    // from the trip). Split at data gaps > 3 h and keep the longest piece.
    const pieces = []; let cur = [];
    for (let i = 0; i < r.length; i++) {
      if (cur.length && (r[i].t - cur[cur.length - 1].t) / 1000 > MAX_TRIP_GAP_S) { pieces.push(cur); cur = []; }
      cur.push(r[i]);
    }
    if (cur.length) pieces.push(cur);
    if (pieces.length > 1) {
      const len = (p) => { let s = 0; for (let i = 1; i < p.length; i++) s += haversine(p[i - 1].lat, p[i - 1].lon, p[i].lat, p[i].lon); return s; };
      let best = pieces[0], bl = len(best);
      for (const p of pieces.slice(1)) { const l = len(p); if (l > bl) { best = p; bl = l; } }
      audit.detached = r.length - best.length; r = best;
    } else audit.detached = 0;
    audit.output = r.length;
    return { rows: r, audit };
  }

  // ------------------------------------------------------- 3. trip window + route
  // Termini learned from the pipeline's verified trips (position at the
  // trip-log start/end). Madiwala and Silk Board are ~1 km apart, so the two
  // Bengaluru corridors share one direction group.
  const ROUTES = [
    { id: "CHN-PDY", direction: "Chennai → Pondicherry", corridor: "Chennai ↔ Pondicherry", origin: [13.0509, 80.2072], dest: [11.9325, 79.8138], netElev: -5,
      training: ["Chennai → Pondicherry"] },
    { id: "PDY-CHN", direction: "Pondicherry → Chennai", corridor: "Chennai ↔ Pondicherry", origin: [11.9368, 79.8118], dest: [13.0611, 80.2062], netElev: 5,
      training: ["Pondicherry → Chennai"] },
    { id: "CHN-BLR", direction: "Maduravoyal → Madiwala / Silk Board", corridor: "Chennai ↔ Bengaluru", origin: [13.0612, 80.1600], dest: [12.9180, 77.6220], netElev: 882,
      training: ["Maduravoyal → Madiwala", "Maduravoyal → Silk Board"] },
    { id: "BLR-CHN", direction: "Madiwala / Silk Board → Maduravoyal", corridor: "Chennai ↔ Bengaluru", origin: [12.9180, 77.6220], dest: [13.0612, 80.1500], netElev: -882,
      training: ["Madiwala → Maduravoyal", "Silk Board → Maduravoyal"] },
  ];
  function routeIdForDirection(dir) {
    const k = String(dir || "").toLowerCase().replace(/madhuravoyal/g, "maduravoyal").replace(/silkboard/g, "silk board").replace(/\s+to\s+/g, " → ").replace(/\s+/g, " ").trim();
    for (const rt of ROUTES) if (rt.training.some((t) => t.toLowerCase() === k)) return rt.id;
    return null;
  }
  function detectRoute(rows, routes, toleranceM) {
    routes = routes || ROUTES; toleranceM = toleranceM || 25000;
    if (!rows.length) return null;
    const a = rows[0], b = rows[rows.length - 1];
    let best = null;
    for (const rt of routes) {
      const dS = haversine(a.lat, a.lon, rt.origin[0], rt.origin[1]), dE = haversine(b.lat, b.lon, rt.dest[0], rt.dest[1]);
      if (dS > toleranceM || dE > toleranceM) continue;
      if (!best || dS + dE < best.score) best = { route: rt, dStart: dS, dEnd: dE, score: dS + dE };
    }
    if (best) return best;
    // partial trip: starts at a known origin and heads clearly towards its destination
    for (const rt of routes) {
      const dS = haversine(a.lat, a.lon, rt.origin[0], rt.origin[1]);
      if (dS > toleranceM) continue;
      const L = haversine(rt.origin[0], rt.origin[1], rt.dest[0], rt.dest[1]);
      const d0 = haversine(a.lat, a.lon, rt.dest[0], rt.dest[1]), d1 = haversine(b.lat, b.lon, rt.dest[0], rt.dest[1]);
      if (d0 - d1 > 0.5 * L && (!best || dS < best.dStart)) best = { route: rt, dStart: dS, dEnd: d1, score: dS + d1, partial: true };
    }
    return best;
  }
  // Trip window: user-supplied departure/arrival (trip log) wins; otherwise
  // parked time at both ends is trimmed automatically.
  function tripWindow(rows, startMs, endMs) {
    let out = rows, method;
    if (Number.isFinite(startMs) || Number.isFinite(endMs)) {
      out = rows.filter((x) => (!Number.isFinite(startMs) || x.t >= startMs) && (!Number.isFinite(endMs) || x.t <= endMs));
      method = "Trip window set from your departure / arrival times";
    } else { out = trimStationaryEnds(rows); method = "Parked time at both ends trimmed automatically"; }
    return { rows: out, method };
  }
  function trimStationaryEnds(rows) {
    if (rows.length < 3) return rows;
    const moving = (i) => i > 0 && haversine(rows[i - 1].lat, rows[i - 1].lon, rows[i].lat, rows[i].lon) > 30 && rows[i].v > 3;
    let a = 1; while (a < rows.length && !moving(a)) a++;
    let b = rows.length - 1; while (b > a && !moving(b)) b--;
    return rows.slice(Math.max(0, a - 1), b + 1);
  }

  // --------------------------------------------------- 4. interval features
  function features(rows) {
    return rows.map((x, i) => {
      if (i === 0) return Object.assign({}, x, { gap: 0, dist: 0, acc: 0 });
      const p = rows[i - 1];
      const gap = (x.t - p.t) / 1000;
      const dist = haversine(p.lat, p.lon, x.lat, x.lon);
      const acc = gap > 0 && Number.isFinite(x.v) && Number.isFinite(p.v) ? (x.v / 3.6 - p.v / 3.6) / gap : 0;
      return Object.assign({}, x, { gap, dist, acc });
    });
  }

  // ---------------------------------------- 5. phase segmentation (automatic)
  // phase_segmentation.segment_vehicle without manual trip-log evidence:
  //   3. recorded-zero episodes -> STOP (>180 s) / IDLE
  //   4. device gaps > 180 s -> STOP
  //   5. remaining stationary-like runs (gap-equivalent speed < 1 km/h) -> STOP/IDLE by run length
  //   7. INCH  1 <= device speed <= 5
  //   8. ACC / DEC / CRUISE  speed > 5, |a| vs 0.14 m/s²
  //   9. fallback when device speed < 1 but GPS shows movement: gap-equivalent speed as proxy
  //  10. anything left -> INCH (very low confidence)
  function segment(f) {
    const n = f.length;
    const phase = new Array(n).fill("");
    const pos = f.map((x) => Number.isFinite(x.gap) && x.gap > 0);
    const gsp = f.map((x, i) => (pos[i] && x.dist >= 0 ? x.dist / x.gap * 3.6 : NaN));
    const gapStat = f.map((x, i) => pos[i] && Number.isFinite(gsp[i]) && gsp[i] < STATIONARY_GAP_SPEED_KMH);
    // recorded-zero episodes: consecutive positive intervals with speed <= 0.5
    const zero = f.map((x, i) => pos[i] && Number.isFinite(x.v) && x.v <= RECORDED_ZERO_SPEED_MAX_KMH);
    const zeroEp = new Array(n).fill(false);
    for (let i = 0; i < n;) {
      if (!zero[i]) { i++; continue; }
      let j = i; while (j < n && zero[j]) j++;
      if (j - i >= MIN_ZERO_EPISODE_INTERVALS) {
        let dur = 0; for (let k = i; k < j; k++) dur += f[k].gap;
        for (let k = i; k < j; k++) { zeroEp[k] = true; phase[k] = dur > STOP_THRESHOLD_S ? "STOP" : "IDLE"; }
      }
      i = j;
    }
    // long device gaps
    for (let i = 0; i < n; i++) if (pos[i] && !phase[i] && f[i].gap > STOP_THRESHOLD_S) phase[i] = "STOP";
    // remaining stationary runs
    for (let i = 0; i < n;) {
      const isS = (k) => pos[k] && !phase[k] && (gapStat[k] || zeroEp[k]);
      if (!isS(i)) { i++; continue; }
      let j = i, dur = 0; while (j < n && isS(j)) { dur += f[j].gap; j++; }
      for (let k = i; k < j; k++) phase[k] = dur > STOP_THRESHOLD_S ? "STOP" : "IDLE";
      i = j;
    }
    const motion = (k, v) => (v > INCH_MAX ? (f[k].acc > ACC_T ? "ACC" : f[k].acc < -ACC_T ? "DEC" : "CRUISE") : "INCH");
    for (let i = 0; i < n; i++) {
      if (!pos[i] || phase[i]) continue;
      const v = f[i].v;
      if (Number.isFinite(v) && v >= INCH_MIN && v <= INCH_MAX) phase[i] = "INCH";
      else if (Number.isFinite(v) && v > INCH_MAX) phase[i] = motion(i, v);
    }
    for (let i = 0; i < n; i++) {
      if (!pos[i] || phase[i]) continue;
      const v = f[i].v;
      if ((!Number.isFinite(v) || v < INCH_MIN) && Number.isFinite(gsp[i]) && gsp[i] >= STATIONARY_GAP_SPEED_KMH) {
        phase[i] = gsp[i] <= INCH_MAX ? "INCH" : (Number.isFinite(f[i].acc) ? motion(i, gsp[i]) : "CRUISE");
      }
    }
    for (let i = 0; i < n; i++) if (pos[i] && !phase[i]) phase[i] = "INCH";
    return f.map((x, i) => Object.assign({}, x, { phase: phase[i] }));
  }

  // ------------------------------------------------------------- 6. summary
  function summarize(seg) {
    const t = {}, d = {};
    PHASES.forEach((p) => { t[p] = 0; d[p] = 0; });
    for (const x of seg) if (x.phase) { t[x.phase] += x.gap / 60; d[x.phase] += x.dist / 1000; }
    const tat = sum(PHASES.map((p) => t[p]));
    const dist = sum(PHASES.map((p) => d[p]));
    const movT = sum(MOVING.map((p) => t[p])), movD = sum(MOVING.map((p) => d[p]));
    return { t, d, tat, dist, movingMin: movT, movingKm: movD, movingSpeed: movT > 0 ? movD / (movT / 60) : NaN,
      stationaryMin: t.STOP + t.IDLE, start: seg.length ? seg[0].t : NaN, end: seg.length ? seg[seg.length - 1].t : NaN };
  }

  // --------------------------------------------------- 7. energy model (Excel)
  // dashboard_builder.write_trip_formulas, Model sheet defaults.
  const ENERGY_DEFAULTS = {
    EV: { kerb: 13780, crr: 0.007, kaero: 0.5 * 1.18 * 0.65 * 8.2, acc: 0.25, etaPT: 0.9 * 0.95 * 0.97, regen: 0.6, auxBase: 3 },
    Diesel: { kerb: 11780, crr: 0.007, kaero: 0.5 * 1.18 * 0.65 * 8.2, acc: 0.25, etaPT: 0.35 * 0.92, etaEng: 0.35, auxBase: 3 },
    pax: 40, paxMass: 68, g: 9.81, descentShare: 0.5, hvacK: 0.85, hvacSet: 24, temp: 30,
    idleFuel: 2.5, lhvKWhL: 35.9 / 3.6, etaCharger: 0.92, tariff: 9.5, dieselPrice: 92, efGrid: 0.71, efDiesel: 2.68,
  };
  function energy(vehicle, t, d, netElevM, P) {
    P = P || ENERGY_DEFAULTS;
    const V = vehicle === "EV" ? P.EV : P.Diesel;
    const mass = V.kerb + P.pax * P.paxMass;
    const aux = V.auxBase + P.hvacK * Math.max(0, P.temp - P.hvacSet);
    const dist = sum(PHASES.map((p) => d[p]));
    const opH = (t.STOP + t.IDLE + t.INCH + t.ACC + t.DEC + t.CRUISE) / 60;
    const statH = (t.STOP + t.IDLE) / 60;
    const movH = (t.INCH + t.ACC + t.DEC + t.CRUISE) / 60;
    const v = (p) => (t[p] > 0 ? d[p] / (t[p] / 60) : 0);
    const AU = (V.crr * mass * P.g * (dist - d.DEC) + V.kaero * ((v("INCH") / 3.6) ** 2 * d.INCH + (v("ACC") / 3.6) ** 2 * d.ACC + (v("CRUISE") / 3.6) ** 2 * d.CRUISE)) / 3600;
    const AV = (V.crr * mass * P.g + V.kaero * (v("DEC") / 3.6) ** 2) * d.DEC / 3600;
    const AW = mass * V.acc * d.ACC / 3600;
    const AX = mass * P.g * (netElevM || 0) / 3600000;
    const AY = AU + Math.max(0, AV - AW);
    const AZ = Math.max(0, AX) - P.descentShare * Math.max(0, -AX);
    const BA = Math.max(0, AW - AV) + (1 - P.descentShare) * Math.max(0, -AX);
    const BB = Math.max(0, AY + AW + AZ);
    const BC = BB / V.etaPT;
    const BD = vehicle === "EV" ? aux * opH : aux * movH / P.Diesel.etaEng;
    const BE = vehicle === "EV" ? 0 : P.idleFuel * statH * P.lhvKWhL;
    const BF = vehicle === "EV" ? P.EV.regen * P.EV.etaPT * BA : 0;
    const kWh = BC + BD + BE - BF;
    const out = { kWh, perKm: dist > 0 ? kWh / dist : NaN, wheel: BB, aux: BD, idle: BE, regen: BF, rl: AU, rlDec: AV, ke: AW, grade: AX, brake: BA, prop: BC };
    if (vehicle === "EV") { out.gridKWh = kWh / P.etaCharger; out.cost = out.gridKWh * P.tariff; out.co2 = out.gridKWh * P.efGrid; }
    else { out.litres = kWh / P.lhvKWhL; out.cost = out.litres * P.dieselPrice; out.co2 = out.litres * P.efDiesel; }
    return out;
  }

  // ------------------------------------------------------ 8. EV predictor
  // Trained on measured EV–diesel pairs (Trip_Input of TAT_All_Data_Summary).
  //  moving phases: EV phase time = diesel phase distance / (diesel phase speed × r_phase,dir)
  //  stop + idle:   EV = diesel × s_dir  (stationary behaviour carries over)
  //  charging:      median measured EV charging on that direction
  // Ratios are medians over pairs; STRICT (same-day, ±2 h) pairs get weight 2.
  function wmedian(vals, wts) {
    const a = vals.map((v, i) => [v, wts[i]]).filter((x) => Number.isFinite(x[0])).sort((x, y) => x[0] - y[0]);
    if (!a.length) return NaN; const W = sum(a.map((x) => x[1])); let c = 0;
    for (const [v, w] of a) { c += w; if (c >= W / 2) return v; } return a[a.length - 1][0];
  }
  const phaseSpeed = (t, d, p) => (t[p] > 0.05 ? d[p] / (t[p] / 60) : NaN);

  function fitModel(pairs) {
    const dirs = Array.from(new Set(pairs.map((p) => p.route).filter(Boolean)));
    const fitSet = (set) => {
      const w = set.map((p) => (p.cls === "STRICT" ? 2 : 1));
      const m = { r: {}, s: NaN, charge: NaN, n: set.length, nStrict: set.filter((p) => p.cls === "STRICT").length };
      MOVING.forEach((ph) => { m.r[ph] = wmedian(set.map((p) => phaseSpeed(p.ev.t, p.ev.d, ph) / phaseSpeed(p.ice.t, p.ice.d, ph)), w); });
      m.s = wmedian(set.map((p) => (p.ice.t.STOP + p.ice.t.IDLE > 1 ? (p.ev.t.STOP + p.ev.t.IDLE) / (p.ice.t.STOP + p.ice.t.IDLE) : NaN)), w);
      m.charge = median(uniqueBy(set, (p) => p.evKey).map((p) => p.ev.t.CHARGING));
      m.statMed = median(uniqueBy(set, (p) => p.evKey).map((p) => p.ev.t.STOP + p.ev.t.IDLE));
      m.chargePerKm = median(uniqueBy(set, (p) => p.evKey).map((p) => p.ev.t.CHARGING / Math.max(1, p.ev.dist)));
      return m;
    };
    const model = { all: fitSet(pairs), byDir: {} };
    const charged = uniqueBy(pairs, (p) => p.evKey).filter((p) => p.ev.t.CHARGING > 0);
    model.all.chargePerKmLong = median(charged.map((p) => p.ev.t.CHARGING / p.ev.dist));
    dirs.forEach((rid) => { const set = pairs.filter((p) => p.route === rid); model.byDir[rid] = fitSet(set); });
    return model;
  }
  function uniqueBy(a, key) { const s = new Set(); return a.filter((x) => { const k = key(x); if (s.has(k)) return false; s.add(k); return true; }); }

  function predictEV(model, ice, routeId, opts) {
    opts = opts || {};
    const dm = routeId ? model.byDir[routeId] : null;
    const use = dm && dm.n >= 3 ? dm : model.all;
    const pick = (k, ph) => { const v = ph ? use.r[ph] : use[k]; if (Number.isFinite(v)) return v; return ph ? model.all.r[ph] : model.all[k]; };
    const t = {}, d = {};
    PHASES.forEach((p) => { t[p] = 0; d[p] = ice.d[p]; });
    MOVING.forEach((ph) => {
      const r = pick(null, ph), v = phaseSpeed(ice.t, ice.d, ph);
      t[ph] = Number.isFinite(v) && Number.isFinite(r) && r > 0 ? ice.d[ph] / (v * r) * 60 : ice.t[ph];
    });
    const s = pick("s");
    if ((opts.stationaryMode || model.stationaryMode) === "median" && Number.isFinite(use.statMed)) {
      const tot = ice.t.STOP + ice.t.IDLE, share = tot > 0 ? ice.t.STOP / tot : 0.8;
      t.STOP = use.statMed * share; t.IDLE = use.statMed * (1 - share);
    } else {
      t.STOP = ice.t.STOP * (Number.isFinite(s) ? s : 1);
      t.IDLE = ice.t.IDLE * (Number.isFinite(s) ? s : 1);
    }
    let charging;
    if (opts.chargingMin != null && Number.isFinite(opts.chargingMin)) charging = opts.chargingMin;
    else if (dm && dm.n >= 3) charging = dm.charge;
    else charging = ice.dist > LONG_TRIP_KM && Number.isFinite(model.all.chargePerKmLong) ? model.all.chargePerKmLong * ice.dist : 0;
    t.CHARGING = charging; d.CHARGING = 0;
    const tat = sum(PHASES.map((p) => t[p]));
    const movingMin = sum(MOVING.map((p) => t[p]));
    return { t, d, tat, dist: ice.dist, movingMin, movingKm: ice.movingKm, movingSpeed: movingMin > 0 ? ice.movingKm / (movingMin / 60) : NaN,
      stationaryMin: t.STOP + t.IDLE, basis: use === model.all ? "all routes" : routeId, nPairs: use.n, nStrict: use.nStrict };
  }

  // Leave-one-out check: drop every pair that shares the EV trip or the diesel
  // trip of the held-out pair, refit, predict. Gives honest error bands.
  function validate(pairs, opts) {
    const res = pairs.map((p) => {
      const train = pairs.filter((q) => q.evKey !== p.evKey && q.iceKey !== p.iceKey);
      const m = fitModel(train);
      const pr = predictEV(m, p.ice, p.route, opts);
      const base = median(uniqueBy(train.filter((q) => q.route === p.route), (q) => q.evKey).map((q) => q.ev.tat));
      return { id: p.id, route: p.route, direction: p.direction, cls: p.cls, actual: p.ev.tat, predicted: pr.tat, baseline: base, err: pr.tat - p.ev.tat, baseErr: base - p.ev.tat, ice: p.ice.tat };
    });
    const mae = (k) => median(res.map((r) => Math.abs(r[k]))) ;
    const mean = (a) => sum(a) / a.length;
    const byRoute = {};
    Array.from(new Set(res.map((r) => r.route))).forEach((rid) => { const rr = res.filter((r) => r.route === rid); if (rr.length >= 6) byRoute[rid] = { n: rr.length, medianAbsErr: median(rr.map((r) => Math.abs(r.err))), relP10: quantile(rr.map((r) => r.err / r.actual), 0.1), relP90: quantile(rr.map((r) => r.err / r.actual), 0.9) }; });
    return { rows: res, byRoute,
      medianAbsErr: mae("err"), meanAbsErr: mean(res.map((r) => Math.abs(r.err))), baselineMedianAbsErr: mae("baseErr"), baselineMeanAbsErr: mean(res.map((r) => Math.abs(r.baseErr))),
      errP10: quantile(res.map((r) => r.err), 0.1), errP90: quantile(res.map((r) => r.err), 0.9),
      relP10: quantile(res.map((r) => r.err / r.actual), 0.1), relP90: quantile(res.map((r) => r.err / r.actual), 0.9) };
  }

  // ------------------------------------ 9. training data from summary workbook
  // Reads Trip_Input (A:U) of TAT_All_Data_Summary.xlsx and the pair class
  // from 01_All_Pairs.
  const T_COLS = ["CHARGING", "STOP", "IDLE", "INCH", "ACC", "DEC", "CRUISE"];
  function readTrainingWorkbook(XLSXlib, data) {
    const wb = XLSXlib.read(data, { type: "array", cellDates: false });
    const ti = wb.Sheets["Trip_Input"];
    if (!ti) throw new Error("This workbook has no Trip_Input sheet. Use TAT_All_Data_Summary.xlsx after running the pipeline and dashboard_builder.py.");
    const rows = XLSXlib.utils.sheet_to_json(ti, { header: 1, raw: true, defval: null });
    let h = rows.findIndex((r) => r && r[0] === "Trip ID");
    if (h < 0) throw new Error("Trip_Input header row not found.");
    const cls = {};
    const ap = wb.Sheets["01_All_Pairs"];
    if (ap) XLSXlib.utils.sheet_to_json(ap, { header: 1, raw: true, defval: null }).forEach((r) => { if (r && /^PAIR_/.test(r[1] || "") && !cls[r[1]] && /^(NON)?STRICT$/.test(r[2] || "")) cls[r[1]] = r[2]; });
    const trips = {};
    rows.slice(h + 1).forEach((r) => {
      if (!r || !r[1] || !r[3]) return;
      const t = {}, d = {};
      T_COLS.forEach((p, i) => { t[p] = num(r[7 + i]) || 0; d[p] = num(r[14 + i]) || 0; });
      const date = typeof r[2] === "number" ? excelSerialToMs(r[2]) : parseTimestamp(r[2]);
      const start = typeof r[6] === "number" ? r[6] : NaN;
      (trips[r[1]] = trips[r[1]] || {})[r[3] === "EV" ? "ev" : "ice"] = { t, d, date, start, corridor: r[4], direction: r[5] };
    });
    return Object.keys(trips).filter((k) => trips[k].ev && trips[k].ice).map((k) => makePair(k, cls[k] || "NONSTRICT", trips[k].ev, trips[k].ice));
  }
  function makePair(id, cls, ev, ice) {
    const fin = (x) => { const tat = sum(T_COLS.map((p) => x.t[p])); const dist = sum(T_COLS.map((p) => x.d[p])); const mm = sum(MOVING.map((p) => x.t[p])); const mk = sum(MOVING.map((p) => x.d[p])); return Object.assign({}, x, { tat, dist, movingMin: mm, movingKm: mk }); };
    return { id, cls, corridor: ev.corridor, direction: ev.direction, route: routeIdForDirection(ev.direction), ev: fin(ev), ice: fin(ice),
      evKey: ev.direction + "|" + ev.date + "|" + ev.start, iceKey: ice.direction + "|" + ice.date + "|" + ice.start };
  }

  // ------------------------------------------------------------- pipeline
  function analyse(rawRows, ctx) {
    ctx = ctx || {};
    const c = clean(rawRows);
    if (c.rows.length < 10) throw new Error("Only " + c.rows.length + " usable GPS points after cleaning — too few to analyse a trip.");
    const win = tripWindow(c.rows, ctx.startMs, ctx.endMs);
    if (win.rows.length < 10) throw new Error("The chosen trip window contains only " + win.rows.length + " GPS points.");
    let match = detectRoute(win.rows, ctx.routes);
    if (ctx.routeId) { const rt = (ctx.routes || ROUTES).find((r) => r.id === ctx.routeId); if (rt) match = { route: rt, manual: true }; }
    const seg = segment(features(win.rows));
    const ice = summarize(seg);
    const rt = match ? match.route : null;
    const ev = predictEV(ctx.model, ice, rt ? rt.id : null, ctx.opts);
    const P = ctx.energy || ENERGY_DEFAULTS;
    const netElev = rt ? rt.netElev : 0;
    const eIce = energy("Diesel", ice.t, ice.d, netElev, P);
    const eEv = energy("EV", ev.t, ev.d, netElev, P);
    let band = null;
    const v = ctx.validation && (ctx.validation.byRoute && rt && ctx.validation.byRoute[rt.id] || ctx.validation);
    if (v && Number.isFinite(v.relP10)) band = { lo: ev.tat * (1 + v.relP10), hi: ev.tat * (1 + v.relP90) };
    return { audit: c.audit, cleaned: c.rows, window: win, match, route: rt, seg, ice, ev, eIce, eEv, band };
  }

  return { PHASES, MOVING, PHASE_LABEL, ENERGY_DEFAULTS, haversine, parseTimestamp, readWorkbook, standardize, rowsFromSheet,
    clean, detectRoute, features, segment, summarize, energy, fitModel, predictEV, validate,
    readTrainingWorkbook, makePair, analyse, ROUTES, tripWindow, routeIdForDirection, fmtHM, fmtClock, fmtDate, median, quantile, sum };
});

/* ======================================================================
 * TAT ESTIMATOR v3 — automated build
 * github.com/Hameeda125/TAT_MS_INTERCITY_MODELLING  (dashboard/)
 *
 *   raw diesel (ICE) GPS file
 *     -> ice_processing.py rules (clean, phases, ICE parameters)      [JS port above, unchanged]
 *     -> PRIMARY METHOD (set in data/model_bundle.js, rebuilt by GitHub Actions):
 *          "HYBRID"  : moving phases  = diesel phase distance / (diesel phase speed x EV/diesel speed ratio)
 *                      stop + idle    = diesel stop + idle x EV/diesel dwell ratio
 *                      charging       = charging_time.py rule (90% start, 20% minimum, recharge to 80%)
 *                      ratios fitted on the CURRENT training pairs; error band from
 *                      leave-one-EV-trip-day-out validation (no EV recording in train and test)
 *          "FULL_DL" : Hameeda's Selected_Final 5-seed DNN ensemble (weights exported from the .pt files)
 *     -> the other method is still computed and shown as a comparison.
 *
 * Nothing in this file holds data. Every number comes from self.TAT_BUNDLE,
 * which tools/dashboard/build_dashboard.js writes on every GitHub Actions run.
 *   await TAT.estimateFile(file, options)   TAT.estimateRows(rows, options, specs)   TAT.MODEL_INFO
 * options: scope "COMBINED" | "NONSTRICT" | "STRICT"; specs {batteryKWh,kWhPerKm,chargingEff,chargerKW};
 *          startMs/endMs; trim
 * ==================================================================== */
(function (T) {
  var B = (typeof self !== "undefined" && self.TAT_BUNDLE) || (typeof global !== "undefined" && global.TAT_BUNDLE) || {};
  var DL = (B.dl && B.dl.scopes) || {};
  var HY = (B.hybrid && B.hybrid.scopes) || {};
  var PH_H = ["STOP", "IDLE", "INCHING", "ACC", "DEC", "CRUISE"];
  var PH_E = { STOP: "STOP", IDLE: "IDLE", INCHING: "INCH", ACC: "ACC", DEC: "DEC", CRUISE: "CRUISE" };
  var SCOPES = ["COMBINED", "NONSTRICT", "STRICT"];
  var CH = B.charging || {};
  var DEFAULT_SPECS = { batteryKWh: CH.batteryKWh || 423, kWhPerKm: CH.kWhPerKm || 1.30,
    chargingEff: CH.chargingEff || 0.90, chargerKW: CH.chargerKW || 180 };
  var SOC = { start: CH.socStart || 0.90, min: CH.socMin || 0.20, target: CH.socTarget || 0.80 };
  // Hameeda's deep-learning model is the estimator's logic. The calibrated hybrid
  // is computed beside it as a benchmark, and takes over only if no model exists.
  var PRIMARY = B.primary_method === "HYBRID" || !DL.COMBINED ? "HYBRID" : "FULL_DL";
  if (PRIMARY === "HYBRID" && !HY.COMBINED && DL.COMBINED) PRIMARY = "FULL_DL";

  // Any feed-forward ReLU network saved by full_dl.py: the linear layers are found
  // from the weight names (network.0, network.3, network.6, ... in order), so a
  // retrained model with more or wider layers loads without code changes.
  function layersOf(seed) {
    return Object.keys(seed).map(function (k) { var m = k.match(/^(.*?)(\d+)\.weight$/); return m ? { pre: m[1], i: +m[2] } : null; })
      .filter(Boolean).sort(function (a, b) { return a.i - b.i; })
      .map(function (o) { return [seed[o.pre + o.i + ".weight"], seed[o.pre + o.i + ".bias"]]; });
  }
  function fullDL(m, inputs) {
    var x = m.inputs.map(function (k, i) { return (inputs[k] - m.x.mean[i]) / m.x.scale[i]; });
    var lin = function (W, b, v) { return W.map(function (row, i) { var s = b[i]; for (var j = 0; j < row.length; j++) s += row[j] * v[j]; return s; }); };
    var relu = function (v) { return v.map(function (a) { return a > 0 ? a : 0; }); };
    var outs = m.seeds.map(function (p) {
      var L = layersOf(p), v = x;
      L.forEach(function (wb, k) { v = lin(wb[0], wb[1], v); if (k < L.length - 1) v = relu(v); });
      return v;
    });
    var res = {};
    m.targets.forEach(function (t, i) {
      var mean = outs.reduce(function (s, o) { return s + o[i]; }, 0) / outs.length;
      res[t] = Math.max(0, mean * m.y.scale[i] + m.y.mean[i]);
    });
    return res;
  }

  T.predictModelInputs = function(scope, inputs) { return fullDL(DL[scope], inputs); };

  function iceParams(s) {   // the 15 DL inputs, named as in feature_schema.json
    var p = { "ICE Total Distance (km)": s.dist, "ICE Total TAT (min)": s.tat, "ICE Average Moving Speed (km/h)": s.movingSpeed };
    PH_H.forEach(function (h) { p["ICE " + h + " Time (min)"] = s.t[PH_E[h]]; p["ICE " + h + " Distance (km)"] = s.d[PH_E[h]]; });
    return p;
  }

  function charging(distKm, sp) {   // charging_time._calculate_from_spec
    var tripE = distKm * sp.kWhPerKm, initUsable = sp.batteryKWh * (SOC.start - SOC.min);
    var enroute = Math.max(0, tripE - initUsable), windowE = sp.batteryKWh * (SOC.target - SOC.min);
    var stops = enroute < 1e-12 ? 0 : Math.ceil(enroute / windowE);
    var minutes = enroute / sp.chargingEff / sp.chargerKW * 60;
    return { minutes: minutes, stops: stops, tripEnergyKWh: tripE, initialRangeKm: initUsable / sp.kWhPerKm, enrouteBatteryKWh: enroute, soc: SOC };
  }
  T.chargingFor = charging;   // read-only access for the depot view's what-if

  function readSpecs(wb) {         // Sheet 2 key/value: Battery Capacity, Energy Consumption, Charging Efficiency, Charger Power
    var out = {}, found = 0;
    wb.SheetNames.forEach(function (n) {
      XLSX.utils.sheet_to_json(wb.Sheets[n], { header: 1, raw: true }).forEach(function (r) {
        if (!r || r.length < 2) return;
        var k = String(r[0] || "").toLowerCase().replace(/[^a-z]/g, ""), v = parseFloat(String(r[1]).replace(/[^0-9.\-]/g, ""));
        if (!isFinite(v)) return;
        if (k.indexOf("batterycapacity") === 0) { out.batteryKWh = v; found++; }
        else if (k.indexOf("energyconsumption") === 0) { out.kWhPerKm = v; found++; }
        else if (k.indexOf("chargingefficiency") === 0) { out.chargingEff = v > 1 ? v / 100 : v; found++; }
        else if (k.indexOf("chargerpower") === 0) { out.chargerKW = v; found++; }
      });
    });
    return found ? out : null;
  }

  function shape(sc, t, d, ch, extra) {
    t.CHARGING = ch.minutes; d.CHARGING = 0;
    var six = PH_H.reduce(function (s, h) { return s + t[PH_E[h]]; }, 0);
    var movT = t.INCH + t.ACC + t.DEC + t.CRUISE, movD = d.INCH + d.ACC + d.DEC + d.CRUISE;
    var dist = PH_H.reduce(function (s, h) { return s + d[PH_E[h]]; }, 0);
    return Object.assign({ scope: sc, t: t, d: d, tat: six + ch.minutes, tatBeforeCharging: six, dist: dist, movingMin: movT, movingKm: movD,
      movingSpeed: movT > 0 ? movD / movT * 60 : NaN, stationaryMin: t.STOP + t.IDLE }, extra);
  }

  function assembleDL(sc, inputs, ch) {
    var m = DL[sc]; if (!m) return null;
    var p = fullDL(m, inputs), t = {}, d = {};
    PH_H.forEach(function (h) { t[PH_E[h]] = p["EV " + h + " Time (min)"]; d[PH_E[h]] = p["EV " + h + " Distance (km)"]; });
    var acc = m.accuracy || {};
    var r = shape(sc, t, d, ch, { method: "FULL_DL", direct: { tat: p["EV Total TAT (min)"], dist: p["EV Total Distance (km)"], movingSpeed: p["EV Average Moving Speed (km/h)"] },
      accuracy: { mae: acc.mae, medAE: acc.medAE, rmse: acc.rmse, cv: acc.cv }, trainingRows: m.rows, status: m.status });
    // physical sanity: an EV on the same road cannot drive a very different distance
    r.distanceRatio = inputs["ICE Total Distance (km)"] > 0 ? r.dist / inputs["ICE Total Distance (km)"] : NaN;
    r.outOfRange = !(r.distanceRatio > 0.8 && r.distanceRatio < 1.25);
    return r;
  }

  function assembleHybrid(sc, ice, routeId, ch) {
    var h = HY[sc]; if (!h) return null;
    var p = T.predictEV(h.model, ice, routeId, { stationaryMode: h.dwell_mode || "ratio" });
    var t = {}, d = {};
    PH_H.forEach(function (k) { t[PH_E[k]] = p.t[PH_E[k]]; d[PH_E[k]] = p.d[PH_E[k]]; });
    var v = h.validation || {};
    return shape(sc, t, d, ch, { method: "HYBRID", direct: { tat: NaN, dist: ice.dist, movingSpeed: NaN },
      accuracy: { mae: v.mae, medAE: v.medAE, rmse: v.rmse, cv: v.cv, relP10: v.relP10, relP90: v.relP90 },
      trainingRows: h.n_pairs, basis: p.basis, status: "CURRENT" });
  }

  T.estimateRows = function (rows, o, fileSpecs) {
    o = o || {};
    var scope = SCOPES.indexOf(o.scope) >= 0 ? o.scope : "COMBINED";
    var c = T.clean(rows);
    if (c.rows.length < 10) throw new Error("Only " + c.rows.length + " usable GPS points after cleaning — too few to analyse a trip.");
    var win = (isFinite(o.startMs) || isFinite(o.endMs) || o.trim) ? T.tripWindow(c.rows, o.startMs, o.endMs)
      : { rows: c.rows, method: "Whole file used as the trip, as in Hameeda's ice_processing.py" };
    if (win.rows.length < 10) throw new Error("The chosen trip window contains only " + win.rows.length + " GPS points.");
    var seg = T.segment(T.features(win.rows)), ice = T.summarize(seg);
    var match = T.detectRoute(win.rows), route = match ? match.route : null;
    var inputs = iceParams(ice);

    var specs = Object.assign({}, DEFAULT_SPECS, fileSpecs || {}, o.specs || {});
    var specsSource = o.specs ? "entered" : fileSpecs ? "from the file's spec sheet" : "default (charging_time.py reference bus)";
    for (var key of ["batteryKWh", "kWhPerKm", "chargerKW", "chargingEff"]) {
      if (!Number.isFinite(specs[key]) || specs[key] <= 0 || (key === "chargingEff" && specs[key] > 1)) {
        throw new Error("Invalid charging specification: " + key + ". Check the vehicle specifications.");
      }
    }
    var ch = charging(ice.dist, specs);

    var hy = {}, dl = {};
    SCOPES.forEach(function (sc) {
      hy[sc] = assembleHybrid(sc, ice, route ? route.id : null, ch);
      dl[sc] = assembleDL(sc, inputs, ch);
    });
    var primary = PRIMARY === "FULL_DL" ? dl : hy, other = PRIMARY === "FULL_DL" ? hy : dl;
    SCOPES.forEach(function (sc) { if (!primary[sc]) primary[sc] = primary.COMBINED || other[sc]; });
    var ev = primary[scope];
    var a = ev.accuracy || {};
    var band = isFinite(a.relP10) ? { lo: ev.tat * (1 + a.relP10), hi: ev.tat * (1 + a.relP90) }
      : { lo: ev.tat - (a.medAE || 0), hi: ev.tat + (a.medAE || 0) };
    var netElev = route ? route.netElev : 0;
    var energyParameters = Object.assign({}, T.ENERGY_DEFAULTS, o.energy || {});
    energyParameters.EV = Object.assign({}, T.ENERGY_DEFAULTS.EV, (o.energy || {}).EV);
    energyParameters.Diesel = Object.assign({}, T.ENERGY_DEFAULTS.Diesel, (o.energy || {}).Diesel);
    var res = { route: route, match: match, window: win, audit: c.audit, cleaned: c.rows, seg: seg, ice: ice, iceInputs: inputs,
      ev: ev, all: primary, scope: scope, charging: ch, specs: specs, specsSource: specsSource, band: band,
      eIce: T.energy("Diesel", ice.t, ice.d, netElev, energyParameters), eEv: T.energy("EV", ev.t, ev.d, netElev, energyParameters),
      energyParameters: energyParameters, scenario: o.scenario || "Project defaults",
      method: ev.method,
      warning: ev.outOfRange ? "Check this estimate: predicted electric distance is " + Math.round(ev.dist) + " km vs " + Math.round(ice.dist) + " km measured diesel. Electric TAT, energy and cost depend on these predicted phases and may be unreliable." : "",
      model: (ev.method === "HYBRID" ? "Calibrated hybrid (" + scope + ", " + ev.trainingRows + " pairs)"
        : "FULL_DL deep-learning model (" + scope + ", " + ev.trainingRows + " training pairs)"),
      comparison: other[scope] || null };
    return res;
  };

  T.estimateFile = function (file, o) {
    if (typeof XLSX === "undefined") return Promise.reject(new Error("SheetJS (XLSX) is not loaded on this page."));
    return file.arrayBuffer().then(function (buf) {
      var parsed = T.readWorkbook(XLSX, new Uint8Array(buf));
      var r = T.estimateRows(parsed.rows, o, readSpecs(parsed.workbook));
      r.file = file.name; r.schema = parsed.schema; r.rows = parsed.rows;
      return r;
    });
  };

  var acc = {}, scopes = {};
  SCOPES.forEach(function (sc) {
    var src = PRIMARY === "FULL_DL" ? DL[sc] : HY[sc];
    if (!src) return;
    var v = PRIMARY === "FULL_DL" ? (src.accuracy || {}) : (src.validation || {});
    acc[sc] = { mae: v.mae, medAE: v.medAE, rmse: v.rmse, r2: v.r2 };
    scopes[sc] = PRIMARY === "FULL_DL" ? src.rows : src.n_pairs;
  });
  var meta = B.meta || {};
  T.MODEL_INFO = {
    primary: PRIMARY,
    short: PRIMARY === "FULL_DL" ? "FULL_DL" : "Hybrid",
    methodLabel: PRIMARY === "FULL_DL" ? "FULL_DL deep-learning model, " + DL.COMBINED.seeds.length + "-seed ensemble, trained on " + DL.COMBINED.rows + " pairs"
      : "calibrated hybrid (EV/diesel phase-speed ratios + dwell ratio, fitted on current pairs)",
    model: PRIMARY === "FULL_DL" ? "FULL_DL: " + DL.COMBINED.inputs.length + "→" + layersOf(DL.COMBINED.seeds[0]).map(function (l) { return l[0].length; }).join("→") + " ReLU DNN, " + DL.COMBINED.seeds.length + "-seed ensemble" : "Hybrid: phase-speed ratios, dwell ratio, charging_time.py",
    scopes: scopes, accuracy: acc,
    dlStatus: DL.COMBINED ? DL.COMBINED.status : "MISSING",
    dlTrainedRows: DL.COMBINED ? DL.COMBINED.rows : 0,
    dlScriptVersion: DL.COMBINED ? DL.COMBINED.script_version : "",
    dataVersion: meta.data_version || "", built: meta.generated_utc || "", commit: meta.modelling_commit || "",
    charging: "charging_time.py: departure SOC " + Math.round(SOC.start * 100) + "%, minimum " + Math.round(SOC.min * 100) + "%, recharge to " + Math.round(SOC.target * 100) + "%",
    defaultSpecs: DEFAULT_SPECS,
  };
})(typeof self !== "undefined" ? self.TAT : module.exports);
