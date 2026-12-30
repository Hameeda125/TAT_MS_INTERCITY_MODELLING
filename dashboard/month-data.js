/* Turns what the dashboard already knows into legs for FleetMath. No calculation of its own beyond averages.
 * estimator.html loads this file too: it saves a small summary of each finished estimate for this browser tab.
 * The GPS points are never stored. */
(function (root) {
  'use strict';
  const KEY = 'tat-month-trips-v1', copy = (o) => ({ ...o });
  const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length, sum = (a) => a.reduce((s, x) => s + x, 0);

  function summarise(id, r) {
    return { id, file: r.file || '', direction: r.route ? r.route.direction : null, netElev: r.route ? r.route.netElev : 0,
      dieselMin: r.ice.tat, electricDriveMin: r.ev.tatBeforeCharging, km: r.ice.dist, electricKm: r.ev.dist,
      ice: { t: copy(r.ice.t), d: copy(r.ice.d) }, ev: { t: copy(r.ev.t), d: copy(r.ev.d) },
      specs: copy(r.specs), medAE: r.ev.accuracy && Number.isFinite(r.ev.accuracy.medAE) ? r.ev.accuracy.medAE : null,
      status: r.ev.status || '', blocked: !!r.ev.outOfRange, warning: r.warning || '' };
  }
  function save(items, sel) {
    try { if (items.length) root.sessionStorage.setItem(KEY, JSON.stringify({ sel, items: items.map((x) => summarise(x.id, x.r)) })); else root.sessionStorage.removeItem(KEY); } catch (_) { /* storage blocked: the page offers the other sources */ }
  }
  function load() { try { const s = JSON.parse(root.sessionStorage.getItem(KEY) || 'null'); return s && Array.isArray(s.items) && s.items.length ? s : null; } catch (_) { return null; } }

  const power = (specs, soc) => ({ ...specs, socStart: soc.start, socMin: soc.min });

  /* Uploaded trips. opt = TATScenario.options(); TAT = the estimator engine. Energy is recalculated with the current assumptions. */
  function fromEstimates(items, opt, TAT) {
    const bad = items.filter((s) => s.blocked);
    if (bad.length) return { blocked: bad[0].warning || 'The forecast for this trip is not reliable.' };
    const specs = opt.specs || items[0].specs, soc = TAT.chargingFor(1, specs).soc;
    const ice = items.map((s) => TAT.energy('Diesel', s.ice.t, s.ice.d, s.netElev, opt.energy)), ev = items.map((s) => TAT.energy('EV', s.ev.t, s.ev.d, s.netElev, opt.energy));
    return { legs: items.map((s) => ({ Td: s.dieselMin / 60, TeDrive: s.electricDriveMin / 60, enroute: null, D: s.km, Tpm: (s.medAE || 0) / 60 })),
      power: power(specs, soc), kmPerLitre: sum(items.map((s) => s.km)) / sum(ice.map((e) => e.litres)),
      gridKWhPerKm: sum(ev.map((e) => e.gridKWh)) / sum(items.map((s) => s.electricKm)), dieselPrice: opt.energy.dieselPrice, tariff: opt.energy.tariff,
      basis: { diesel: 'Measured', electric: 'Predicted', energy: 'Estimated' }, stale: items.some((s) => s.status && s.status !== 'CURRENT') };
  }

  /* Recorded averages of one corridor: unique recordings only (u = 1). rows = TATScenario.trips(TAT_TRIPS). */
  function fromRecorded(rows, corridor, opt, TAT) {
    const R = rows.filter((x) => x.u === 1 && x.cor === corridor), d = R.filter((x) => x.type === 'Diesel'), e = R.filter((x) => x.type === 'EV');
    if (!d.length || !e.length) return { blocked: 'This corridor has no recorded trips for one of the two buses.' };
    const specs = opt.specs || TAT.MODEL_INFO.defaultSpecs, soc = TAT.chargingFor(1, specs).soc, ch = mean(e.map((x) => x.t[0])) / 60;
    return { legs: [{ Td: mean(d.map((x) => x.tripH)), TeDrive: mean(e.map((x) => x.tripH)) - ch, enroute: ch, D: mean(d.map((x) => x.km)), Tpm: 0 }],
      power: power(specs, soc), kmPerLitre: sum(d.map((x) => x.km)) / sum(d.map((x) => x.L)), gridKWhPerKm: sum(e.map((x) => x.grid)) / sum(e.map((x) => x.km)),
      dieselPrice: opt.energy.dieselPrice, tariff: opt.energy.tariff, counts: { diesel: d.length, electric: e.length },
      basis: { diesel: 'Recorded', electric: 'Recorded', energy: 'Estimated' } };
  }

  /* The example truck used on the ECV Dialogue slides. Every figure is an example, not a finding. */
  const EXAMPLE = Object.freeze({
    legs: [{ Td: 30, TeDrive: 27, enroute: 0, D: 400, Tpm: 0 }], power: null, kmPerLitre: 3, gridKWhPerKm: 1.3, dieselPrice: 90, tariff: 10, ratePerTrip: 15000,
    plan: { hoursPerDay: 24, daysPerMonth: 25, gap: 0, chargeWhileWaiting: true, allChargingIncluded: true, wholeTripsPerDay: false, trucks: 1 },
    basis: { diesel: 'Example', electric: 'Example', energy: 'Example' } });

  if (root.addEventListener) root.addEventListener('tat-estimate', (ev) => save(ev.detail.items, ev.detail.sel));
  const api = { KEY, summarise, save, load, fromEstimates, fromRecorded, EXAMPLE };
  if (typeof module === 'object' && module.exports) module.exports = api;
  root.MonthData = api;
})(typeof window !== 'undefined' ? window : globalThis);
