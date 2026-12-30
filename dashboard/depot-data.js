/* Depot view: every number the 3D section shows is computed here, from the same
 * trip rows and with the same averaging as the "Recorded trips" charts below it.
 * tripView / tripObjects do the same for one uploaded trip on the Trip dashboard:
 * diesel measured from its GPS file, electric predicted by tat_estimator.js.
 * No scene or DOM code, so tools/dashboard/test_depot.js can check it in Node.
 * Field-by-field sources: DATA_MAPPING.md. */
(function (root) {
  'use strict';
  // Order of TAT_TRIPS[].t and .d (build_dashboard.js ORDER). Labels follow PHASE_LABEL in tat_estimator.js.
  const PHASES = [
    // `rule` restates section B of phase_segmentation.py in the pipeline repository (intercity routes).
    { key: 'CHARGING', label: 'Charging / refuelling', short: 'Charging', what: 'Standing still to charge or refuel. Counted only when the trip log has an entry for it.', rule: 'Trip log entry, matched to the recording' },
    { key: 'STOP', label: 'Stop', short: 'Stop', what: 'Standing still for a longer halt.', rule: 'Stationary for more than 180 seconds' },
    { key: 'IDLE', label: 'Idle', short: 'Idle', what: 'Standing still briefly, for example in traffic or at a signal.', rule: 'Stationary for 180 seconds or less' },
    { key: 'INCH', label: 'Inching', short: 'Inching', what: 'Creeping along very slowly.', rule: 'Speed from 1 to 5 km/h' },
    { key: 'ACC', label: 'Acceleration', short: 'Accel', what: 'Speeding up.', rule: 'Above 5 km/h, gaining more than 0.14 m/s²' },
    { key: 'DEC', label: 'Deceleration', short: 'Decel', what: 'Slowing down.', rule: 'Above 5 km/h, losing more than 0.14 m/s²' },
    { key: 'CRUISE', label: 'Cruise', short: 'Cruise', what: 'Driving at a steady speed.', rule: 'Above 5 km/h, speed changing by 0.14 m/s² or less' },
  ];
  const [CHARGING, STOP, IDLE, INCH, ACC, DEC, CRUISE] = [0, 1, 2, 3, 4, 5, 6];
  // Where the replay places its two halts, as a share of the route. Schematic: the
  // trip rows hold phase totals, not the position of each stop.
  const HUB_AT = 0.4, REST_AT = 0.66;

  const sum = (a, f) => a.reduce((s, x) => s + (f(x) || 0), 0);
  const mean = (a, f) => (a.length ? sum(a, f) / a.length : null);
  const uniq = (a) => [...new Set(a)];

  function vehicle(rows) {
    const km = sum(rows, (r) => r.km), litres = sum(rows, (r) => r.L), n = rows.length;
    return {
      n, days: uniq(rows.map((r) => r.date)).length, rows,
      tat: mean(rows, (r) => r.tripH * 60),
      t: PHASES.map((_, i) => mean(rows, (r) => r.t[i]) || 0),
      d: PHASES.map((_, i) => mean(rows, (r) => r.d[i]) || 0),
      km: mean(rows, (r) => r.km), moving: mean(rows, (r) => r.movH * 60), speed: mean(rows, (r) => r.spd),
      kWh: mean(rows, (r) => r.E), perKm: km ? sum(rows, (r) => r.E) / km : null,
      litres: n ? litres / n : null, litresTotal: litres, kmL: litres ? km / litres : null,
      replenished: rows.filter((r) => r.t[CHARGING] > 0).length,
    };
  }

  /* Same selection as energy.html: unique trips (u = 1), or every STRICT row when "Same-day pairs" is on. */
  function select(trips, strict) {
    return (strict ? trips.filter((t) => t.cls === 'STRICT') : trips.filter((t) => t.u === 1));
  }
  function corridors(trips) { return uniq(trips.map((t) => t.cor)).sort(); }

  function view(trips, cor, strict) {
    const rows = select(trips, strict).filter((t) => t.cor === cor);
    const ev = vehicle(rows.filter((t) => t.type === 'EV')), ice = vehicle(rows.filter((t) => t.type !== 'EV'));
    const ok = ev.n > 0 && ice.n > 0, gap = ok ? ev.tat - ice.tat : null;
    // Several pairs can crop the same EV recording differently, so charging stops are counted per recording.
    const rec = {};
    ev.rows.forEach((r) => { const k = r.date + '|' + r.dir; rec[k] = Math.max(rec[k] || 0, r.t[CHARGING]); });
    const all = Object.values(rec), stops = all.filter((m) => m > 0);
    return {
      cor, strict: !!strict, rows, ev, ice, ok, gap, pct: ok ? gap / ice.tat * 100 : null,
      winner: !ok || Math.round(gap) === 0 ? null : gap < 0 ? 'EV' : 'ICE',
      charging: { recordings: all.length, stops: stops.length, mean: mean(stops, (x) => x), min: stops.length ? Math.min(...stops) : null, max: stops.length ? Math.max(...stops) : null },
      directions: uniq(rows.map((r) => r.dir)).sort().map((dir) => {
        const of = (f) => vehicle(rows.filter((r) => r.dir === dir && f(r)));
        return { dir, dh: rows.find((r) => r.dir === dir).dh, ev: of((r) => r.type === 'EV'), ice: of((r) => r.type !== 'EV') };
      }),
      dates: rows.map((r) => r.date).sort().filter((_, i, a) => i === 0 || i === a.length - 1),
    };
  }

  /* Replay: recorded phase durations, laid out in a schematic order. The driving phases are split
   * between legs in proportion to leg length, so every phase still totals its recorded minutes. */
  function timeline(v) {
    const halts = [];
    if (v.t[CHARGING] > 0) halts.push({ at: HUB_AT, phases: [CHARGING] });
    halts.push({ at: REST_AT, phases: [STOP, IDLE] });
    const driveKm = v.d[INCH] + v.d[ACC] + v.d[DEC] + v.d[CRUISE] || 1;
    const segs = []; let t = 0, s = 0;
    const add = (phase, minutes, ds, place) => {
      if (minutes <= 0) return;
      segs.push({ phase, t0: t, t1: t + minutes, s0: s, s1: s + ds, place }); t += minutes; s += ds;
    };
    // Inching normally only happens at the two ends. An uploaded file can be mostly inching; then it is spread over every leg.
    const creeping = v.d[INCH] / driveKm > 0.3, inch = creeping ? 0 : v.d[INCH] / driveKm / 2;
    let from = 0;
    [...halts, { at: 1, phases: [] }].forEach((h, i, a) => {
      const first = i === 0, last = i === a.length - 1, leg = h.at - from;
      const room = leg - (first ? inch : 0) - (last ? inch : 0), whole = 1 - 2 * inch;
      if (first && !creeping) add(INCH, v.t[INCH] / 2, inch);
      (creeping ? [INCH, ACC, CRUISE, DEC] : [ACC, CRUISE, DEC]).forEach((p) => add(p, v.t[p] * room / whole, v.d[p] / driveKm * room / whole));
      if (last && !creeping) add(INCH, v.t[INCH] / 2, inch);
      h.phases.forEach((p) => add(p, v.t[p], 0, p === CHARGING ? 'hub' : 'rest'));
      from = h.at;
    });
    return { segs, total: t };
  }
  function at(tl, min) {
    const last = tl.segs[tl.segs.length - 1];
    if (!last) return { phase: -1, s: 0, done: true, place: null, p: 1 };
    if (min >= tl.total) return { phase: -1, s: 1, done: true, place: null, p: 1 };
    const g = tl.segs.find((x) => min < x.t1) || last, p = Math.max(0, (min - g.t0) / (g.t1 - g.t0));
    return { phase: g.phase, s: g.s0 + (g.s1 - g.s0) * p, done: false, place: g.place || null, p };
  }
  /* Minutes of each phase already elapsed at replay minute `min`. */
  function elapsed(tl, min) {
    const out = PHASES.map(() => 0);
    tl.segs.forEach((g) => { out[g.phase] += Math.max(0, Math.min(min, g.t1) - g.t0); });
    return out;
  }

  /* What-if: recorded non-charging phases + the project's own charging rule (charging_time.py,
   * as already implemented for the Estimator). Nothing here is a new formula. */
  function whatIf(v, specs, chargingRule) {
    const c = chargingRule(v.chargeKm ?? v.ev.km, specs), rest = v.ev.tat - v.ev.t[CHARGING];
    return { charging: c.minutes, stops: c.stops, rest, tat: rest + c.minutes, gap: rest + c.minutes - v.ice.tat };
  }

  /* One estimate from tat_estimator.js in the shape view() returns, so the same section can draw it.
   * r.ice is measured, r.ev is predicted; the charging minutes come from the charging rule. */
  function tripView(r) {
    const fin = (x) => (Number.isFinite(x) ? x : null);
    const one = (x, e) => ({
      n: 1, days: 1, rows: [], tat: x.tat, t: PHASES.map((p) => x.t[p.key] || 0), d: PHASES.map((p) => x.d[p.key] || 0),
      km: x.dist, moving: x.movingMin, speed: fin(x.movingSpeed), kWh: fin(e.kWh), perKm: fin(e.perKm), cost: fin(e.cost),
      litres: fin(e.litres), kmL: e.litres > 0 ? x.dist / e.litres : null,
    });
    const ev = one(r.ev, r.eEv), ice = one(r.ice, r.eIce), c = r.charging, need = c.tripEnergyKWh / r.specs.batteryKWh;
    const gap = ev.tat - ice.tat, ends = r.route ? r.route.direction.split(' → ') : [null, null];
    return {
      trip: true, cor: r.route ? r.route.direction : 'this trip', corridor: r.route ? r.route.corridor : null, from: ends[0], to: ends[1],
      ev, ice, ok: ev.tat > 0 && ice.tat > 0, gap, pct: ice.tat > 0 ? gap / ice.tat * 100 : 0,
      winner: Math.round(gap) === 0 ? null : gap < 0 ? 'EV' : 'ICE',
      chargeKm: r.ice.dist, // tat_estimator.js applies the charging rule to the measured distance
      charging: { stops: c.stops, minutes: c.minutes, tripEnergyKWh: c.tripEnergyKWh, rangeKm: c.initialRangeKm, enrouteKWh: c.enrouteBatteryKWh },
      // Battery level implied by the same rule: only as much is added on the way as the trip still needs.
      soc: c.stops ? { start: c.soc.start, low: c.soc.min, peak: Math.min(c.soc.target, c.soc.min + c.enrouteBatteryKWh / r.specs.batteryKWh), end: c.soc.min }
        : { start: c.soc.start, low: null, peak: null, end: c.soc.start - need },
      warning: r.warning || '', medAE: fin((r.ev.accuracy || {}).medAE), method: r.model || r.method, points: r.window.rows.length,
      file: r.file || 'the GPS file', start: r.ice.start, end: r.ice.end, dh: r.route ? r.route.netElev : null,
    };
  }
  /* Battery level at route share s; p = progress through the charging stop, or null while driving. */
  function socAt(v, s, p) {
    const c = v.soc; if (c.low == null) return c.start - (c.start - c.end) * s;
    if (p != null) return c.low + (c.peak - c.low) * p;
    return s < HUB_AT ? c.start - (c.start - c.low) * s / HUB_AT : c.peak - (c.peak - c.end) * (s - HUB_AT) / (1 - HUB_AT);
  }

  const hm = (m) => { m = Math.round(m); return Math.floor(m / 60) + ' h ' + String(m % 60).padStart(2, '0') + ' m'; };
  const f0 = (x) => Math.round(x).toLocaleString('en-IN'), f1 = (x) => x.toFixed(1), f2 = (x) => x.toFixed(2);
  const min = (x) => f0(x) + ' min';
  const signed = (x) => (Math.round(x) > 0 ? '+' : Math.round(x) < 0 ? '−' : '') + Math.abs(Math.round(x));
  const plural = (n, w) => n + ' ' + w + (n === 1 ? '' : 's');

  /* kind: rec = recorded, est = estimated by the project's physics model, asm = project assumption, no = not in the data */
  const R = (label, value, kind) => ({ label, value, kind: kind || 'rec' });
  const NO = (label) => R(label, 'Not recorded', 'no');

  function objects(v, ctx) {
    const { ev, ice, charging: c } = v, sp = ctx.specs, soc = ctx.soc, e = ctx.energy;
    const pc = (x) => Math.round(x * 100) + '%';
    const names = v.cor.split(' ↔ ');
    const haltRow = (x) => x.t[STOP] + x.t[IDLE];
    const list = [
      { id: 'ev', name: 'Electric truck', tone: 'ev', head: [hm(ev.tat), 'average TAT'], rows: [
        R('Total TAT', min(ev.tat)), R('Charging time', min(ev.t[CHARGING])), R('Moving time', min(ev.moving)),
        R('Stop + idle time', min(haltRow(ev))), R('Energy used', f0(ev.kWh) + ' kWh per trip', 'est'), R('Energy per km', f2(ev.perKm) + ' kWh/km', 'est'),
        R('Departure SoC', pc(soc.start), 'asm'), NO('Arrival SoC'), R('Trips recorded', f0(ev.n)), NO('Trips per day') ],
        note: 'The trackers log GPS, speed and ignition, not battery level. The ' + pc(soc.start) + ' departure SoC is the assumption in charging_time.py. The scene draws a truck, but these trips were recorded on an electric bus.' },
      { id: 'ice', name: 'Diesel truck', tone: 'ice', head: [hm(ice.tat), 'average TAT'], rows: [
        R('Total TAT', min(ice.tat)), R('Refuelling time', min(ice.t[CHARGING])), R('Moving time', min(ice.moving)),
        R('Idle time', min(ice.t[IDLE])), R('Stop time', min(ice.t[STOP])), R('Fuel used', f1(ice.litres) + ' L per trip', 'est'),
        R('Fuel economy', f2(ice.kmL) + ' km/L', 'est'), R('Trips recorded', f0(ice.n)), NO('Trips per day') ],
        note: 'Fuel is estimated from the driving phases by the project’s physics model. It was not metered. The scene draws a truck, but these trips were recorded on a diesel bus.' },
      { id: 'charging', name: 'Charging station', tone: 'ev', head: c.stops ? [min(c.mean), 'average charging stop'] : ['No stop', 'needed on this corridor'], rows: [
        R('Trips that charged en route', c.stops + ' of ' + plural(c.recordings, 'EV recording')),
        ...(c.stops ? [R('Average charging stop', min(c.mean)), R('Shortest to longest', f0(c.min) + ' to ' + min(c.max)), R('Share of average EV TAT', pc(ev.t[CHARGING] / ev.tat))] : []),
        R('Charger power', f0(sp.chargerKW) + ' kW', 'asm'), R('Battery capacity', f0(sp.batteryKWh) + ' kWh', 'asm'),
        NO('Charger utilisation'), NO('Wait / queue time'), NO('Peak load') ],
        note: 'It stands on the highway because the logged charging stops happened during the trip, not at the depot.' + (c.stops && c.stops < c.recordings ? ' ' + plural(c.recordings - c.stops, 'recording') + ' on this corridor has no charging entry in the trip log.' : '') },
      { id: 'rest', name: 'Rest stop', tone: 'both', head: [min(haltRow(ev)) + ' EV', min(haltRow(ice)) + ' ICE'], rows: [
        R('EV stop time', min(ev.t[STOP])), R('EV idle time', min(ev.t[IDLE])), R('ICE stop time', min(ice.t[STOP])), R('ICE idle time', min(ice.t[IDLE])),
        R('Difference, EV against ICE', signed(haltRow(ev) - haltRow(ice)) + ' min') ],
        note: 'Added because stop and idle time is a large recorded part of TAT. The trips halt in several places; the scene groups them into one.' },
      { id: 'route', name: 'Highway', tone: 'both', head: [f0((ev.km + ice.km) / 2) + ' km', v.cor], rows: [
        R('Distance, EV / ICE', f0(ev.km) + ' / ' + f0(ice.km) + ' km'), R('Moving time, EV / ICE', f0(ev.moving) + ' / ' + min(ice.moving)),
        R('Average moving speed, EV', f1(ev.speed) + ' km/h'), R('Average moving speed, ICE', f1(ice.speed) + ' km/h'),
        R('Net elevation change', f0(Math.max(...v.directions.map((d) => Math.abs(d.dh)))) + ' m', 'asm'), R('Trips recorded, EV / ICE', ev.n + ' / ' + ice.n) ] },
      { id: 'depot', name: 'Depot and loading bays', tone: 'both', head: [plural(v.rows.length, 'departure'), 'recorded on this corridor'], rows: [
        R('EV departures', f0(ev.n)), R('ICE departures', f0(ice.n)), R('Recording days, EV / ICE', ev.days + ' / ' + ice.days),
        R('First to last recording', v.dates.map((d) => d.split('-').reverse().join('/')).join(' to ')),
        NO('Bay occupancy'), NO('Loading time'), NO('Unloading time') ],
        note: 'Loading and unloading are animated for context only. They are outside TAT in this project, so the clock does not run.' },
      { id: 'terminal', name: 'Destination terminal', tone: 'both', head: [names[1] || v.cor, 'other end of the corridor'],
        rows: v.directions.flatMap((d) => [
          ...(d.ev.n ? [R(d.dir + ', EV', min(d.ev.tat) + ' (' + plural(d.ev.n, 'trip') + ')')] : []),
          ...(d.ice.n ? [R(d.dir + ', ICE', min(d.ice.tat) + ' (' + plural(d.ice.n, 'trip') + ')')] : [])]),
        note: 'Average TAT by direction. Both directions are combined in the headline figures.' },
      { id: 'fuel', name: 'Fuel station', tone: 'ice', head: [plural(ice.replenished, 'refuelling stop'), 'in ' + plural(ice.n, 'ICE trip')], rows: [
        R('Refuelling stops recorded', f0(ice.replenished)), R('Average refuelling time in TAT', min(ice.t[CHARGING])),
        R('Fuel burned, trips listed', f0(ice.litresTotal) + ' L', 'est'), R('Diesel price', '₹' + e.dieselPrice + '/L', 'asm'),
        NO('Pump utilisation'), NO('Fuel dispensed') ],
        note: ice.replenished ? undefined : 'No diesel trip here includes a refuelling stop. The refuelling animation is illustrative and adds nothing to TAT.' },
      { id: 'maintenance', name: 'Maintenance and wash bay', tone: 'none', head: ['No data', 'scenery only'], rows: [NO('Downtime'), NO('Vehicles serviced'), NO('Washing time')],
        note: 'Neither repository holds maintenance data. A service log with vehicle, start time, end time and job type would fill this card.' },
    ];
    return list;
  }

  const clock = (ms) => { const d = new Date(ms); return [d.getUTCHours(), d.getUTCMinutes()].map((x) => String(x).padStart(2, '0')).join(':'); };
  const day = (ms) => { const d = new Date(ms); return [d.getUTCDate(), d.getUTCMonth() + 1].map((x) => String(x).padStart(2, '0')).join('/') + '/' + d.getUTCFullYear(); };
  /* Object cards for one uploaded trip. kind adds: pred = predicted by the model. ctx.recorded = recorded averages in the same direction, if any. */
  function tripObjects(v, ctx) {
    const { ev, ice, charging: c } = v, sp = ctx.specs, e = ctx.energy, rec = ctx.recorded, pc = (x) => Math.round(x * 100) + '%';
    const P = (l, x) => R(l, x, 'pred'), E = (l, x) => R(l, x, 'est'), A = (l, x) => R(l, x, 'asm'), or = (x, f) => (x == null ? '–' : f(x)), halt = (x) => x.t[STOP] + x.t[IDLE];
    return [
      { id: 'ev', name: 'Electric truck', tone: 'ev', head: [hm(ev.tat), 'predicted TAT'], rows: [
        P('Total TAT', min(ev.tat)), E('Charging time', min(ev.t[CHARGING])), P('Moving time', min(ev.moving)), P('Stop + idle time', min(halt(ev))), P('Distance', f0(ev.km) + ' km'),
        E('Energy used', or(ev.kWh, (x) => f0(x) + ' kWh')), E('Energy per km', or(ev.perKm, (x) => f2(x) + ' kWh/km')), E('Energy cost', or(ev.cost, (x) => '₹' + f0(x))),
        A('Departure SoC', pc(v.soc.start)), E('Arrival SoC', pc(v.soc.end)) ],
        note: 'Phase times are predicted from your diesel trip. Charging time and battery level come from the project’s charging rule, using the measured distance. The scene draws a truck, but the model learnt from buses.' },
      { id: 'ice', name: 'Diesel truck', tone: 'ice', head: [hm(ice.tat), 'measured TAT'], rows: [
        R('Total TAT', min(ice.tat)), R('Moving time', min(ice.moving)), R('Idle time', min(ice.t[IDLE])), R('Stop time', min(ice.t[STOP])), R('Distance', f0(ice.km) + ' km'),
        E('Fuel used', or(ice.litres, (x) => f1(x) + ' L')), E('Fuel economy', or(ice.kmL, (x) => f2(x) + ' km/L')), E('Fuel cost', or(ice.cost, (x) => '₹' + f0(x))) ],
        note: 'Times and distance are measured from your GPS file. Fuel is estimated by the project’s physics model, which is set up for a bus.' },
      { id: 'charging', name: 'Charging station', tone: 'ev', head: c.stops ? [min(c.minutes), 'in ' + plural(c.stops, 'charging stop')] : ['No stop', 'needed on this trip'], rows: [
        E('Charging stops', f0(c.stops)), E('Charging time', min(c.minutes)), E('Energy needed for the trip', f0(c.tripEnergyKWh) + ' kWh'), E('Range at departure', f0(c.rangeKm) + ' km'),
        A('Charger power', f0(sp.chargerKW) + ' kW'), A('Battery capacity', f0(sp.batteryKWh) + ' kWh'), A('Energy use', f2(sp.kWhPerKm) + ' kWh/km'), A('Charging efficiency', pc(sp.chargingEff)), NO('Wait / queue time') ],
        note: 'Worked out with the project’s charging rule (charging_time.py). Waiting for a free charger is not included.' + (c.stops > 1 ? ' The scene shows the ' + c.stops + ' stops as one.' : '') },
      { id: 'rest', name: 'Rest stop', tone: 'both', head: [min(halt(ev)) + ' EV', min(halt(ice)) + ' ICE'], rows: [
        P('EV stop time', min(ev.t[STOP])), P('EV idle time', min(ev.t[IDLE])), R('ICE stop time', min(ice.t[STOP])), R('ICE idle time', min(ice.t[IDLE])), P('Difference, EV against ICE', signed(halt(ev) - halt(ice)) + ' min') ],
        note: 'The scene groups all stops and idling into one place.' },
      { id: 'route', name: 'Highway', tone: 'both', head: [f0(ice.km) + ' km', v.from ? v.cor : 'route not recognised'], rows: [
        R('Distance, ICE', f0(ice.km) + ' km'), P('Distance, EV', f0(ev.km) + ' km'), R('Moving time, ICE', min(ice.moving)), P('Moving time, EV', min(ev.moving)),
        R('Average moving speed, ICE', or(ice.speed, (x) => f1(x) + ' km/h')), P('Average moving speed, EV', or(ev.speed, (x) => f1(x) + ' km/h')), ...(v.dh == null ? [] : [A('Net elevation change', f0(Math.abs(v.dh)) + ' m')]) ],
        note: v.warning || undefined },
      { id: 'depot', name: 'Depot and loading bays', tone: 'both', head: Number.isFinite(v.start) ? [clock(v.start), 'departure on ' + day(v.start)] : ['Departure', 'time not recorded'], rows: [
        ...(v.from ? [R('Departs from', v.from)] : []), R('GPS points used', f0(v.points)), NO('Bay occupancy'), NO('Loading time'), NO('Unloading time') ],
        note: 'Loading and unloading are animated for context only. They are outside TAT in this project, so the clock does not run.' },
      { id: 'terminal', name: 'Destination terminal', tone: 'both', head: [v.to || 'Trip end', Number.isFinite(v.end) ? 'diesel arrived ' + clock(v.end) : 'end of the trip'], rows: [
        R('This trip, ICE', min(ice.tat)), P('This trip, EV', min(ev.tat)),
        ...(rec && rec.ice.n ? [R('Recorded average, ICE', min(rec.ice.tat) + ' (' + plural(rec.ice.n, 'trip') + ')')] : []), ...(rec && rec.ev.n ? [R('Recorded average, EV', min(rec.ev.tat) + ' (' + plural(rec.ev.n, 'trip') + ')')] : []) ],
        note: rec ? 'Recorded averages are for the same direction, from the Recorded trips page.' : 'There are no recorded trips to compare with on this route.' },
      { id: 'fuel', name: 'Fuel station', tone: 'ice', head: [or(ice.litres, (x) => f1(x) + ' L'), 'estimated fuel for this trip'], rows: [
        E('Fuel burned', or(ice.litres, (x) => f1(x) + ' L')), A('Diesel price', '₹' + e.dieselPrice + '/L'), E('Fuel cost', or(ice.cost, (x) => '₹' + f0(x))), NO('Refuelling time') ],
        note: 'A GPS file does not say when a vehicle refuels. The refuelling animation is illustrative and adds nothing to TAT.' },
      { id: 'maintenance', name: 'Maintenance and wash bay', tone: 'none', head: ['No data', 'scenery only'], rows: [NO('Downtime'), NO('Vehicles serviced'), NO('Washing time')], note: 'A GPS file holds no maintenance data.' },
    ];
  }

  const api = { PHASES, HUB_AT, REST_AT, select, corridors, view, timeline, at, elapsed, whatIf, objects, tripView, tripObjects, socAt, hm, signed, f0 };
  root.DepotData = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof window !== 'undefined' ? window : globalThis);
