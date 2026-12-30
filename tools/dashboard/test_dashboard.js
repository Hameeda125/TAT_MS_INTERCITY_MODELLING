const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const site = path.resolve(process.argv[2] || 'site');
const ctx = {self: {}, window: {}};
vm.runInNewContext(fs.readFileSync(path.join(site, 'data/model_bundle.js'), 'utf8'), ctx);
vm.runInNewContext(fs.readFileSync(path.join(site, 'data/trips.js'), 'utf8'), ctx);
global.TAT_BUNDLE = ctx.self.TAT_BUNDLE;
const T = require('../../dashboard/tat_estimator.js');
const XLSX = require('xlsx');
const data = JSON.parse(fs.readFileSync(path.join(site, 'data/dashboard_data.json'), 'utf8'));
assert.equal(global.TAT_BUNDLE.primary_method, 'FULL_DL');
assert.equal(T.MODEL_INFO.primary, 'FULL_DL');
assert.equal(ctx.window.TAT_TRIPS.length, data.dataset.rows.COMBINED * 2);
assert.equal(global.TAT_BUNDLE.meta.pairs, data.dataset.rows.COMBINED);
const sample = T.readWorkbook(XLSX, fs.readFileSync(path.join(site, 'test_gps_sample.csv')));
for (const scope of ['STRICT', 'NONSTRICT', 'COMBINED']) {
  const r = T.estimateRows(sample.rows, {scope});
  assert.equal(r.method, 'FULL_DL');
  assert.ok(Number.isFinite(r.ev.tat) && r.ev.tat > 0);
  assert.ok(Math.abs(Object.values(r.ev.t).reduce((a,b)=>a+b,0)-r.ev.tat) < 1e-7);
  assert.equal(r.ev.trainingRows, global.TAT_BUNDLE.dl.scopes[scope].rows);
  const expected = T.energy('EV', r.ev.t, r.ev.d, r.route?.netElev || 0, r.energyParameters);
  assert.equal(r.eEv.kWh, expected.kWh);
  assert.ok(Math.abs(r.eEv.perKm * r.ev.dist - r.eEv.kWh) < 1e-7);
  assert.equal(r.ev.tat, r.ev.tatBeforeCharging + r.charging.minutes);
  console.log(scope, 'GPS prediction:', r.ev.tat.toFixed(3), 'minutes; model:', r.ev.status);
}
assert.throws(() => T.estimateRows(sample.rows, {}, {chargerKW: 0}), /Invalid charging specification/);
assert.throws(() => T.estimateRows([], {}), /too few/);
for (const name of ['index.html','estimator.html','energy.html','checks.html','month.html']) {
  const html = fs.readFileSync(path.join(site,name),'utf8');
  assert.ok(html.includes('live-update.js'));
  for (const match of html.matchAll(/(?:src|href)="([^"?#]+)(?:\?[^"#]*)?"/g)) {
    if (/^(https?:|#|data:)/.test(match[1])) continue;
    assert.ok(fs.existsSync(path.join(site,match[1])), name + ': missing ' + match[1]);
  }
}
assert.ok(JSON.parse(fs.readFileSync(path.join(site,'version.json'))).version.length === 64);
console.log('PASS: all scopes, GPS prediction, empty input, phase totals, trip counts, links, live-update/version contract');
