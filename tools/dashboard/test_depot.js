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
// Pop-ups: every phase is explained, and every trigger in the built pages has something to open.
D.PHASES.forEach((p) => assert.ok(p.what && p.rule, p.key + ' has no explanation'));
const read = (f) => fs.readFileSync(path.join(site, f), 'utf8'), pages = ['energy.html', 'estimator.html', 'checks.html', 'study.html'];
const code = pages.map(read).join('') + read('smooth.js') + read('depot-ui.js');
for (const f of pages) assert.ok(/smooth\.js/.test(read(f)) && /smooth\.css/.test(read(f)), f + ' does not load the shared pop-ups');
const defined = new Set([...code.matchAll(/(?:defs\.|P\.define\('|^  )(\w+)(?: = |', |:\[')/gm)].map((m) => m[1]));
for (const [, id] of code.matchAll(/<\w+[^>]*? data-pop="(\w+)"/g)) assert.ok(defined.has(id), 'no pop-up called ' + id);
console.log('PASS: depot averages, phase totals, replay clock, charging what-if and object cards');
