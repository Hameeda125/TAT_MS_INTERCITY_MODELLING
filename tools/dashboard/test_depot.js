/* The depot section must agree with the source trips and with the charts below it. */
const assert = require('node:assert/strict'), fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const site = path.resolve(process.argv[2] || 'site'), ctx = {self: {}, window: {}};
for (const f of ['model_bundle', 'trips']) vm.runInNewContext(fs.readFileSync(path.join(site, 'data', f + '.js'), 'utf8'), ctx);
global.TAT_BUNDLE = ctx.self.TAT_BUNDLE;
const T = require('../../dashboard/tat_estimator.js'), D = require('../../dashboard/depot-data.js');
const trips = ctx.window.TAT_TRIPS, near = (a, b, e = 1e-6) => assert.ok(Math.abs(a - b) < e, a + ' vs ' + b);
const avg = (a) => a.reduce((s, x) => s + x, 0) / a.length;
for (const strict of [false, true]) for (const cor of D.corridors(trips)) {
  const v = D.view(trips, cor, strict);
  const rows = trips.filter((t) => t.cor === cor && (strict ? t.cls === 'STRICT' : t.u === 1));
  if (!v.ok) { assert.ok(!rows.some((t) => t.type === 'EV') || !rows.some((t) => t.type !== 'EV')); continue; }
  for (const [k, type] of [['ev', 'EV'], ['ice', 'Diesel']]) {
    near(v[k].tat, avg(rows.filter((t) => t.type === type).map((t) => t.tripH * 60)));
    near(v[k].t.reduce((a, b) => a + b, 0), v[k].tat, 0.02);        // phases add up to TAT
    const tl = D.timeline(v[k]); near(tl.total, v[k].tat, 0.02);    // the replay keeps every recorded minute
    D.elapsed(tl, 1e9).forEach((m, i) => near(m, v[k].t[i], 1e-6));
    near(tl.segs.at(-1).s1, 1, 1e-6);
    let prev = 0; for (let m = 0; m <= tl.total; m += 5) { const s = D.at(tl, m).s; assert.ok(s >= prev - 1e-9); prev = s; }
  }
  const w = D.whatIf(v, T.MODEL_INFO.defaultSpecs, T.chargingFor);
  near(w.tat, v.ev.tat - v.ev.t[0] + w.charging);
  assert.ok(D.whatIf(v, {...T.MODEL_INFO.defaultSpecs, chargerKW: 360}, T.chargingFor).charging <= w.charging);
  const text = JSON.stringify(D.objects(v, {specs: T.MODEL_INFO.defaultSpecs, soc: global.TAT_BUNDLE.charging && T.chargingFor(1, T.MODEL_INFO.defaultSpecs).soc, energy: T.ENERGY_DEFAULTS}));
  assert.ok(!/NaN|undefined|Infinity/.test(text), text);
  console.log((strict ? 'same-day ' : 'all      ') + cor, 'EV', v.ev.tat.toFixed(1), 'ICE', v.ice.tat.toFixed(1), 'gap', v.gap.toFixed(1), 'what-if', w.tat.toFixed(1));
}
// Trip dashboard: the depot shows exactly what the estimator returned, for short, long, unknown-route and creeping trips.
const X = require('xlsx'), sample = T.readWorkbook(X, fs.readFileSync(path.join(site, 'test_gps_sample.csv'))).rows;
const scaled = (r, k) => { // the same estimate with k times the distance, so the charging rule needs stops
  const dist = r.ice.dist * k, charging = T.chargingFor(dist, r.specs), t = {...r.ev.t, CHARGING: charging.minutes};
  return {...r, charging, ice: {...r.ice, dist}, ev: {...r.ev, t, tat: r.ev.tatBeforeCharging + charging.minutes}};
};
const base = T.estimateRows(sample, {}), only = (s, p) => ({...s, tat: 60, t: {...Object.fromEntries(T.PHASES.map((k) => [k, 0])), [p]: 60}, d: {...Object.fromEntries(T.PHASES.map((k) => [k, 0])), [p]: 3}});
const cases = {sample: base, 'one stop': scaled(base, 2.5), 'many stops': scaled(base, 8), 'unknown route': {...base, route: null}, creeping: {...base, ice: only(base.ice, 'INCH')}, standing: {...base, ice: only(base.ice, 'IDLE')}};
for (const [name, r] of Object.entries(cases)) {
  const v = D.tripView(r); assert.ok(v.ok && v.trip);
  near(v.ev.tat, r.ev.tat); near(v.ice.tat, r.ice.tat); near(v.gap, r.ev.tat - r.ice.tat); assert.equal(v.warning, r.warning);
  D.PHASES.forEach((p, i) => { near(v.ev.t[i], r.ev.t[p.key]); near(v.ice.t[i], r.ice.t[p.key]); });
  for (const k of ['ev', 'ice']) {
    const tl = D.timeline(v[k]); near(tl.total, v[k].tat, 0.02); D.elapsed(tl, 1e9).forEach((m, i) => near(m, v[k].t[i], 1e-6));
    let prev = 0; for (let m = 0; m <= tl.total; m += 1) { const s = D.at(tl, m).s; assert.ok(s >= prev - 1e-9 && s <= 1 + 1e-9, name + ' position ' + s); prev = s; }
  }
  near(D.whatIf(v, r.specs, T.chargingFor).tat, v.ev.tat); // project values reproduce the prediction
  const c = r.charging.soc; near(D.socAt(v, 0, null), c.start); near(D.socAt(v, 1, null), v.soc.end);
  for (let s = 0; s <= 1; s += 0.05) { const b = D.socAt(v, s, null); assert.ok(b >= c.min - 1e-9 && b <= c.start + 1e-9, name + ' battery ' + b); }
  if (r.charging.stops) { near(D.socAt(v, D.HUB_AT, 0), c.min); assert.ok(D.socAt(v, D.HUB_AT, 1) <= c.target + 1e-9); }
  const cards = D.tripObjects(v, {specs: r.specs, soc: c, energy: r.energyParameters, recorded: null});
  assert.deepEqual(cards.map((o) => o.id), D.objects(D.view(trips, D.corridors(trips)[0], false), {specs: r.specs, soc: c, energy: T.ENERGY_DEFAULTS}).map((o) => o.id));
  assert.ok(!/NaN|undefined|Infinity|null/.test(cards.flatMap((o) => [...o.head, ...o.rows.map((x) => x.label + x.value), o.note || '']).join('|')), name);
  assert.ok(cards[0].rows.filter((x) => x.kind === 'rec').length === 0, 'predicted figures must not be labelled as recorded');
  console.log('trip     ' + name.padEnd(13), 'EV', v.ev.tat.toFixed(1), 'ICE', v.ice.tat.toFixed(1), 'charging', v.charging.minutes.toFixed(1), 'stops', v.charging.stops);
}
// Pop-ups: every phase is explained, and every trigger in the built pages has something to open.
D.PHASES.forEach((p) => assert.ok(p.what && p.rule, p.key + ' has no explanation'));
const read = (f) => fs.readFileSync(path.join(site, f), 'utf8'), pages = ['energy.html', 'estimator.html', 'checks.html', 'study.html', 'month.html'];
const code = pages.map(read).join('') + read('smooth.js') + read('depot-ui.js') + read('month-ui.js');
for (const f of pages) assert.ok(/smooth\.js/.test(read(f)) && /smooth\.css/.test(read(f)), f + ' does not load the shared pop-ups');
const defined = new Set([...code.matchAll(/(?:defs\.|P\.define\('|^  )(\w+)(?: = |', |:\[')/gm)].map((m) => m[1]));
for (const [, id] of code.matchAll(/<\w+[^>]*? data-pop="(\w+)"/g)) assert.ok(defined.has(id), 'no pop-up called ' + id);
assert.ok(/id="depot"[^>]*data-source="estimate"/.test(read('estimator.html')) && /depot-ui\.js/.test(read('estimator.html')), 'Trip dashboard has no truck simulation');
// Layout: corridor comparison only on Recorded trips; what-if is the last card on both pages.
assert.ok(!/id="recorded"/.test(read('estimator.html')) && /id="recorded"/.test(read('energy.html')), 'Corridor comparison must be on Recorded trips only');
for (const f of ['energy.html', 'estimator.html']) { const h = read(f), at = h.indexOf('id="whatif"'); assert.ok(at > 0 && at > h.lastIndexOf('<section', at - 40) && !/<section/.test(h.slice(at, h.indexOf('</main>', at))), f + ': what-if must be the last card'); }
for (const f of ['energy.html', 'estimator.html']) assert.ok(read(f).indexOf('id="scenario-panel"') > read(f).indexOf('</x-dc>'), f + ': operating assumptions must be at the bottom');
assert.ok(read('month.html').indexOf('id="scenario-panel"') > read('month.html').lastIndexOf('</section>'), 'month.html: operating assumptions must be at the bottom');
for (const f of ['energy.html', 'estimator.html']) for (const [, id] of read(f).matchAll(/href="#([\w-]+)"/g)) assert.ok(code.includes('id="' + id + '"'), f + ' links to a missing section: ' + id);
// The scene draws trucks, but the data is from buses: both truck cards and both captions must say so.
{ const v = D.view(trips, D.corridors(trips)[0], false), c = { specs: T.MODEL_INFO.defaultSpecs, soc: T.chargingFor(1, T.MODEL_INFO.defaultSpecs).soc, energy: T.ENERGY_DEFAULTS };
  for (const [id, name] of [['ev', 'Electric truck'], ['ice', 'Diesel truck']]) { const o = D.objects(v, c).find((x) => x.id === id); assert.strictEqual(o.name, name); assert.ok(/recorded on an? (electric|diesel) bus/.test(o.note), name + ' does not say its data is from a bus'); }
  assert.strictEqual((read('depot-ui.js').match(/Trucks are drawn for illustration: [^']*bus/g) || []).length, 2, 'Scene caption does not say the data is from buses'); }
console.log('PASS: depot averages, phase totals, replay clock, charging what-if and object cards');
