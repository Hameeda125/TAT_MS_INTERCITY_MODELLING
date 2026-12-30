/* node tools/dashboard/test_month.js <site>   Checks the five operator metrics and their link to the dashboard. */
const assert = require('node:assert/strict'), fs = require('node:fs'), vm = require('node:vm'), path = require('node:path');
const site = path.resolve(process.argv[2] || 'site'), ctx = { self: {}, window: {} };
for (const f of ['model_bundle.js', 'trips.js']) vm.runInNewContext(fs.readFileSync(path.join(site, 'data', f), 'utf8'), ctx);
global.TAT_BUNDLE = ctx.self.TAT_BUNDLE; global.TAT = require('../../dashboard/tat_estimator.js'); global.XLSX = require('xlsx');
require('../../dashboard/scenario.js');
const F = require('../../dashboard/fleet-math.js'), M = require('../../dashboard/month-data.js'), S = global.TATScenario;
const near = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: got ${a}, expected ${b}`);
const clone = (o) => JSON.parse(JSON.stringify(o));
const plan = (o) => ({ hoursPerDay: 20, daysPerMonth: 25, gap: 1, chargeWhileWaiting: true, allChargingIncluded: false, wholeTripsPerDay: false, trucks: 1, ...o });
const run = (x, p, extra) => F.calculate({ legs: x.legs, plan: p, power: x.power, money: { ratePerTrip: null, rateElectric: null, paidShare: 1, ...x, ...extra } });

// 1. The slide example, exactly.
const ex = run(M.EXAMPLE, M.EXAMPLE.plan);
near(ex.TE, 111.1111, 1e-3, 'TE'); near(ex.diesel.N, 20, 1e-9, 'diesel trips'); near(ex.electric.N, 22.2222, 1e-3, 'electric trips'); near(ex.UE, 111.1111, 1e-3, 'UE');
near(ex.diesel.km, 8000, 1e-6, 'diesel km'); near(ex.electric.km, 8888.8889, 1e-3, 'electric km');
near(ex.diesel.revenue, 300000, 1e-6, 'diesel revenue'); near(ex.electric.revenue, 333333.33, 0.01, 'electric revenue');
near(ex.diesel.litres, 2666.6667, 1e-3, 'litres'); near(ex.diesel.bill, 240000, 1e-6, 'diesel bill'); near(ex.electric.kWh, 11555.5556, 1e-3, 'kWh'); near(ex.electric.bill, 115555.56, 0.01, 'electric bill');
near(F.calculate({ legs: M.EXAMPLE.legs, plan: { ...M.EXAMPLE.plan, trucks: 100 }, power: null, money: M.EXAMPLE }).fleet.electricTrips, 2222.2222, 1e-3, 'fleet trips');

// 2. A forecast-shaped trip: 242.2 min diesel, 212.9 min electric, 142.6 km (the 17 July diesel recording). Fixed inputs, so retraining cannot break it.
const pondy = { legs: [{ Td: 242.2167 / 60, TeDrive: 212.8516 / 60, enroute: null, D: 142.5995, Tpm: 16.7264 / 60 }], power: { batteryKWh: 423, kWhPerKm: 1.3, chargingEff: 0.9, chargerKW: 180, socStart: 0.9, socMin: 0.2 }, kmPerLitre: 4.419664, gridKWhPerKm: 1.016955, dieselPrice: 92, tariff: 9.5 };
near(F.charging(142.5995, pondy.power).between * 60, 68.66, 0.01, 'recharge minutes');
const cases = [[0, 123.857, 106.558, 86.03, 'behind'], [0.5, 110.203, 106.558, 96.69, 'close'], [1, 99.262, 106.558, 107.35, 'ahead'], [1.5, 90.296, 99.060, 109.71, 'ahead']];
for (const [gap, nd, ne, ue, verdict] of cases) { const o = run(pondy, plan({ gap })); near(o.TE, 113.796, 0.01, 'TE'); near(o.diesel.N, nd, 0.02, 'Nd ' + gap); near(o.electric.N, ne, 0.02, 'Ne ' + gap); near(o.UE, ue, 0.02, 'UE ' + gap); assert.equal(o.verdict, verdict, 'verdict at ' + gap); }
const one = run(pondy, plan()); near(one.levers.breakEvenGap * 60, 39.29, 0.05, 'break-even wait'); near(one.levers.chargerToHide, 205.98, 0.05, 'charger that hides charging');
near(run(pondy, plan({ gap: one.levers.breakEvenGap })).UE, 100, 1e-6, 'UE at break-even');
near(one.diesel.bill, 294659, 60, 'diesel bill'); near(one.electric.bill, 146815, 60, 'electric bill');
assert.ok(run(pondy, plan({ chargeWhileWaiting: false })).UE < one.UE, 'charging after the wait must be slower than charging during it');

// 3. Whole trips only: a quicker trip may add nothing, and the page must be able to say how far off it is.
const w = run(pondy, plan({ gap: 1, wholeTripsPerDay: true })); assert.equal(w.diesel.perDay, 4); assert.equal(w.electric.perDay, 4); assert.ok(w.electric.shortBy > 0);
const w2 = run(pondy, plan({ gap: 1.5, wholeTripsPerDay: true })); assert.equal(w2.diesel.perDay, 3); assert.equal(w2.electric.perDay, 4);
assert.equal(F.month(4, 0, plan({ hoursPerDay: 20, wholeTripsPerDay: true })).perDay, 5, 'an exact fit counts');
assert.equal(F.month(0.1, 0, plan({ hoursPerDay: 0.3, wholeTripsPerDay: true })).perDay, 3, 'rounding noise must not lose a trip');

// 4. Rules that must always hold.
near(run({ ...pondy, legs: pondy.legs.map((l) => ({ ...l, enroute: 0 })) }, plan({ gap: 0, allChargingIncluded: true })).UE, one.TE, 1e-9, 'no waits: UE equals TE');
near(run({ ...pondy, legs: [pondy.legs[0], pondy.legs[0]] }, plan()).UE, one.UE, 1e-9, 'the same trip twice changes nothing');
const slower = run({ ...pondy, legs: pondy.legs.map((l) => ({ ...l, TeDrive: l.Td * 1.2, Tpm: 0 })) }, plan()); assert.equal(slower.verdict, 'behind'); assert.equal(slower.levers.breakEvenGap, null);
assert.equal(one.diesel.revenue, null, 'no rate, no revenue'); near(run(pondy, plan(), { ratePerTrip: 8000, paidShare: 0.5 }).diesel.revenue, one.diesel.N * 4000, 1e-6, 'paid share');
assert.equal(run(pondy, plan(), { kmPerLitre: null }).diesel.bill, null, 'no fuel use, no bill');
for (const bad of [{ hoursPerDay: 25 }, { hoursPerDay: 0 }, { daysPerMonth: 32 }, { gap: -1 }, { trucks: 0 }, { trucks: 1.5 }, { gap: NaN }]) assert.ok(run(pondy, plan(bad)).errors.length, JSON.stringify(bad));

// 5. The link to the dashboard: same charging rule, same energy, unreliable forecasts blocked.
const specs = TAT.MODEL_INFO.defaultSpecs, soc = TAT.chargingFor(1, specs).soc;
for (const km of [50, 143, 228, 330, 600]) near(F.charging(km, { ...specs, socStart: soc.start, socMin: soc.min }).enroute * 60, TAT.chargingFor(km, specs).minutes, 1e-9, 'en-route charging ' + km);
const rows = TAT.readWorkbook(XLSX, fs.readFileSync(path.join(site, 'test_gps_sample.csv'))).rows, r = TAT.estimateRows(rows, { scope: 'COMBINED', ...S.options() });
const s = JSON.parse(JSON.stringify(M.summarise(1, r))), size = JSON.stringify(s).length; assert.ok(size < 4000, 'summary holds GPS points? ' + size);
if (r.ev.outOfRange) assert.ok(M.fromEstimates([s], S.options(), TAT).blocked, 'unreliable forecast must be blocked');
const open = M.fromEstimates([{ ...s, blocked: false }], S.options(), TAT); near(open.kmPerLitre, r.ice.dist / r.eIce.litres, 1e-9, 'km per litre'); near(open.gridKWhPerKm, r.eEv.gridKWh / r.ev.dist, 1e-9, 'grid kWh per km');
S.set({ ...S.defaults(), tariff: 19 }); assert.equal(M.fromEstimates([{ ...s, blocked: false }], S.options(), TAT).tariff, 19); S.set(null);
const trips = ctx.window.TAT_TRIPS, before = JSON.stringify(trips);
for (const cor of new Set(trips.map((t) => t.cor))) {
  const x = M.fromRecorded(S.trips(trips), cor, S.options(), TAT); assert.ok(!x.blocked, cor);
  const o = run(x, plan()); assert.deepEqual(o.errors, []); near(o.diesel.T, clone(trips).filter((t) => t.cor === cor && t.u === 1 && t.type === 'Diesel').reduce((a, t, i, all) => a + t.tripH / all.length, 0), 1e-9, cor);
  console.log(`  ${cor}: ${(o.diesel.T * 60).toFixed(0)} / ${(o.electric.T * 60).toFixed(0)} min, TE ${o.TE.toFixed(1)}, UE ${o.UE.toFixed(1)} with 1 h between trips`);
}
assert.equal(JSON.stringify(trips), before);
const html = path.join(site, 'month.html');
if (fs.existsSync(html)) for (const p of ['study', 'estimator', 'energy', 'checks', 'month']) assert.ok(/href="month\.html"/.test(fs.readFileSync(path.join(site, p + '.html'), 'utf8')), p + ' has no link to Trips to Rupees');
console.log('PASS: slide example, real trip, whole-trip days, charging between trips, ranges, blocked forecasts, link to dashboard');
