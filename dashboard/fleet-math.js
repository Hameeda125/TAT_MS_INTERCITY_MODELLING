/* Trips to Rupees: one month of work for one vehicle, diesel against electric.
 * Pure functions: no page, no storage, no rounding. Times in hours, distance in km, money in rupees.
 *
 * leg   = one trip from A to B: { Td, TeDrive, enroute, D, Tpm }
 *           Td       diesel trip time, measured (h)
 *           TeDrive  electric trip time without charging (h)
 *           enroute  electric charging time already known (h); null = use the charging rule
 *           D        distance measured on the diesel trip (km); used for BOTH vehicles
 *           Tpm      typical forecast error (h); 0 for typed or recorded times
 * plan  = { hoursPerDay, daysPerMonth, gap, chargeWhileWaiting, allChargingIncluded, wholeTripsPerDay, trucks }
 * power = { batteryKWh, kWhPerKm, chargingEff, chargerKW, socStart, socMin }
 * money = { ratePerTrip, rateElectric, paidShare, kmPerLitre, dieselPrice, gridKWhPerKm, tariff }  null = not known
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(); else root.FleetMath = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  const EPS = 1e-9;
  const ok = (x) => typeof x === 'number' && Number.isFinite(x);
  const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
  const times = (...xs) => (xs.every(ok) ? xs.reduce((p, x) => p * x, 1) : null);

  /* Same rule as charging_time.py: leave at socStart, never go below socMin, add on the way only what is missing. */
  function charging(D, p) {
    const need = D * p.kWhPerKm, onBoard = p.batteryKWh * (p.socStart - p.socMin), rate = p.chargingEff * p.chargerKW;
    return { enroute: Math.max(0, need - onBoard) / rate, between: Math.min(need, onBoard) / rate };
  }

  /* One vehicle: average trip time T, average wait G, then trips in the month. */
  function month(T, G, plan) {
    const H = plan.hoursPerDay * plan.daysPerMonth, C = T + G;
    if (!plan.wholeTripsPerDay) return { T, G, C, H, N: H / C, perDay: null, shortBy: null };
    const n = Math.floor((plan.hoursPerDay + G) / C + EPS);              // n trips have n - 1 waits between them
    return { T, G, C, H, N: n * plan.daysPerMonth, perDay: n, shortBy: (n + 1) * T + n * G - plan.hoursPerDay };
  }

  function electricTimes(legs, plan, power, shift) {
    const rows = legs.map((l) => {
      const ch = plan.allChargingIncluded ? { enroute: 0, between: 0 } : charging(l.D, power);
      const T = l.TeDrive + (l.enroute == null ? ch.enroute : l.enroute) + (shift || 0) * (l.Tpm || 0);
      const G = plan.chargeWhileWaiting ? Math.max(plan.gap, ch.between) : plan.gap + ch.between;
      return { T, G, between: ch.between };
    });
    return { T: mean(rows.map((r) => r.T)), G: mean(rows.map((r) => r.G)), between: mean(rows.map((r) => r.between)) };
  }

  function check(legs, plan, power) {
    const bad = [];
    if (!legs.length) bad.push('Choose a trip first.');
    legs.forEach((l) => { if (!(l.Td > 0 && l.TeDrive > 0 && l.D > 0)) bad.push('Trip times and distance must be more than zero.'); });
    if (!(plan.hoursPerDay > 0 && plan.hoursPerDay <= 24)) bad.push('Hours a day must be between 0 and 24.');
    if (!(plan.daysPerMonth > 0 && plan.daysPerMonth <= 31)) bad.push('Days a month must be between 1 and 31.');
    if (!(plan.gap >= 0)) bad.push('Time between trips cannot be negative.');
    if (!(plan.trucks >= 1 && Number.isInteger(plan.trucks))) bad.push('Number of vehicles must be a whole number, 1 or more.');
    if (!plan.allChargingIncluded && !(power && power.batteryKWh > 0 && power.kWhPerKm > 0 && power.chargerKW > 0 && power.chargingEff > 0 && power.chargingEff <= 1)) bad.push('Check the battery and charger settings.');
    return [...new Set(bad)];
  }

  function calculate({ legs, plan, power, money }) {
    const errors = check(legs, plan, power); if (errors.length) return { errors };
    const D = mean(legs.map((l) => l.D)), Td = mean(legs.map((l) => l.Td));
    const d = month(Td, plan.gap, plan), e0 = electricTimes(legs, plan, power, 0), e = month(e0.T, e0.G, plan);
    e.between = e0.between;
    const share = money.paidShare == null ? 1 : money.paidShare, rateE = money.rateElectric == null ? money.ratePerTrip : money.rateElectric, F = plan.trucks;
    const side = (m, rate) => ({ ...m, km: m.N * D, revenue: times(m.N, share, rate) });
    const diesel = side(d, money.ratePerTrip), electric = side(e, rateE);
    diesel.litres = ok(money.kmPerLitre) && money.kmPerLitre > 0 ? diesel.km / money.kmPerLitre : null;
    diesel.bill = times(diesel.litres, money.dieselPrice);
    electric.kWh = times(electric.km, money.gridKWhPerKm);
    electric.bill = times(electric.kWh, money.tariff);
    const ratio = (a, b) => (b > 0 ? (a / b) * 100 : null);
    const out = { errors: [], D, diesel, electric,
      TE: ratio(Td, e.T),                       // metric 1: diesel trip time / electric trip time x 100
      UE: ratio(electric.km, diesel.km),        // metric 3: electric km a month / diesel km a month x 100
      billPerKm: { diesel: times(diesel.bill, diesel.km > 0 ? 1 / diesel.km : null), electric: times(electric.bill, electric.km > 0 ? 1 / electric.km : null) },
      fleet: { trucks: F, dieselTrips: diesel.N * F, electricTrips: electric.N * F, dieselRevenue: times(diesel.revenue, F), electricRevenue: times(electric.revenue, F), dieselBill: times(diesel.bill, F), electricBill: times(electric.bill, F) } };
    // Range: the forecast is moved by its typical error, slower and quicker.
    const at = (s) => { const x = electricTimes(legs, plan, power, s), m = month(x.T, x.G, plan); return { T: x.T, TE: ratio(Td, x.T), N: m.N, UE: ratio(m.N, d.N) }; };
    out.range = legs.some((l) => l.Tpm > 0) ? { slow: at(1), quick: at(-1) } : null;
    const lo = out.range ? out.range.slow.UE : out.UE, hi = out.range ? out.range.quick.UE : out.UE;
    out.verdict = out.UE == null ? 'none' : lo > 100 + 1e-6 ? 'ahead' : hi < 100 - 1e-6 ? 'behind' : Math.abs(hi - lo) < 1e-6 ? 'level' : 'close';
    out.levers = levers(legs, plan, power, d, e);
    return out;
  }

  /* What would make electric at least level on trips? Answers in the operator's own terms. */
  function levers(legs, plan, power, d, e) {
    const L = { tripTimeSaved: d.T - e.T, waitAdded: e.G - d.G, breakEvenGap: null, chargerToHide: null };
    if (plan.allChargingIncluded || !plan.chargeWhileWaiting) return L;
    // Smallest time between trips at which the electric cycle is no longer than the diesel cycle.
    const slack = (g) => mean(legs.map((l) => Math.max(g, charging(l.D, power).between))) + e.T - d.T - g;
    if (slack(0) <= EPS) L.breakEvenGap = 0;
    else if (d.T > e.T) { let lo = 0, hi = 48; for (let i = 0; i < 60; i++) { const m = (lo + hi) / 2; if (slack(m) > 0) lo = m; else hi = m; } L.breakEvenGap = hi; }
    // Charger power that finishes charging inside the wait the operator already has.
    if (plan.gap > 0) L.chargerToHide = Math.max(...legs.map((l) => charging(l.D, { ...power, chargerKW: 1 }).between)) / plan.gap;
    return L;
  }

  return { charging, month, calculate, check };
});
