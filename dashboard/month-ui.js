/* Trips to Rupees page: collects inputs and shows results. The calculations are in fleet-math.js, the data in month-data.js.
 * Everything here still works with the Example truck when storage, the model or the recorded trips are missing. */
(function () {
  'use strict';
  const M = window.MonthData, F = window.FleetMath, KEY = 'tat-month-inputs-v1';
  const P = window.TATPop || { define() {}, enter() {}, esc: (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c])) };
  const $ = (id) => document.getElementById('mo-' + id), esc = P.esc, ok = (x) => typeof x === 'number' && Number.isFinite(x);

  // ---------------------------------------------------------------- numbers as text; nothing is rounded before this point
  const fmt = (x, d = 0) => x.toLocaleString('en-IN', { maximumFractionDigits: d });
  const trips = (x) => fmt(x, 1), rs = (x, d = 0) => '₹' + x.toLocaleString('en-IN', { minimumFractionDigits: d, maximumFractionDigits: d });
  const time = (h) => { const m = Math.round(h * 60), a = Math.floor(m / 60), b = m % 60; return a ? a + ' h' + (b ? ' ' + String(b).padStart(2, '0') + ' min' : '') : b + ' min'; };
  const plural = (n, w) => n + ' ' + w + (n === '1' || n === 1 ? '' : 's');
  const avg = (a) => a.reduce((s, x) => s + x, 0) / a.length;

  // ---------------------------------------------------------------- inputs
  const FIELDS = [
    { k: 'hours', label: 'Working hours a day', unit: 'h', start: 20, max: 24, need: true },
    { k: 'days', label: 'Working days a month', unit: 'days', start: 25, max: 31, need: true },
    { k: 'gap', label: 'Time between trips', unit: 'min', start: 60, max: 1440, need: true, say: 'Time between trips must be between 0 and 1,440 minutes.' },
    { k: 'rate', label: 'Rate for one trip', unit: '₹', max: 1e9, say: 'Enter a rate of 0 or more, or leave it empty.' },
    { k: 'trucks', label: 'Number of vehicles', unit: '', start: 1, max: 1e5, need: true, step: 1, say: 'Enter a whole number from 1 to 1,00,000.' },
    { k: 'wait', label: 'Charges while it waits?', start: 'yes', options: [['yes', 'Yes'], ['no', 'No']] },
    { k: 'mode', label: 'Trips are counted', start: 'run', options: [['run', 'Runs day and night'], ['whole', 'Whole trips each day']] },
    { k: 'kmpl', more: true, label: 'Diesel: km for each litre', unit: 'km', max: 100, above: 0, say: 'Enter a number above 0, up to 100.' },
    { k: 'kwh', more: true, label: 'Electric: kWh for each km, as billed at the charger', unit: 'kWh', max: 20, above: 0, say: 'Enter a number above 0, up to 20.' },
    { k: 'rateE', more: true, label: 'Electric rate for one trip, if different', unit: '₹', max: 1e9, say: 'Enter a rate of 0 or more, or leave it empty.' },
    { k: 'paid', more: true, label: 'Share of trips that are paid', unit: '%', max: 100, say: 'Enter a share from 0 to 100.' },
  ];
  const field = (k) => FIELDS.find((f) => f.k === k), input = (k) => document.getElementById('mo-i-' + k);
  const EX = { hours: M.EXAMPLE.plan.hoursPerDay, days: M.EXAMPLE.plan.daysPerMonth, gap: M.EXAMPLE.plan.gap * 60, trucks: M.EXAMPLE.plan.trucks, rate: M.EXAMPLE.ratePerTrip };
  // Typed values only, kept apart for the example so that it never mixes with the user's own month.
  const s = { src: 'example', trip: null, cor: null, typed: { mine: {}, example: {} }, trial: null };
  let saved = null, last = null, focusTo = null;
  try { const t = JSON.parse(localStorage.getItem(KEY) || 'null'); for (const g of ['mine', 'example']) for (const f of FIELDS) { const v = t && t[g] && t[g][f.k]; if (typeof v === 'string' && !bad(f, v)) s.typed[g][f.k] = v; } } catch (_) { /* storage blocked: start values */ }
  const group = () => s.typed[s.src === 'example' ? 'example' : 'mine'];
  const start = (k) => { const v = s.src === 'example' && k in EX ? EX[k] : field(k).start; return v == null ? '' : String(v); };
  const raw = (k) => (k in group() ? group()[k] : start(k));
  const yours = (k) => k in group();
  const num = (k) => (raw(k) === '' ? null : Number(raw(k)));
  function bad(f, v) {
    if (f.options) return f.options.some((o) => o[0] === v) ? '' : 'x';
    if (v === '') return f.need ? 'x' : '';
    const n = Number(v); return Number.isFinite(n) && n >= 0 && n <= f.max && !(f.above === 0 && n <= 0) && !(f.step === 1 && !(Number.isInteger(n) && n >= 1)) ? '' : 'x';
  }
  const keep = () => { try { localStorage.setItem(KEY, JSON.stringify(s.typed)); } catch (_) { /* storage blocked */ } };

  function buildFields() {
    for (const more of [false, true]) $(more ? 'fields-more' : 'fields').innerHTML = FIELDS.filter((f) => !!f.more === more).map((f) => (f.options
      ? `<fieldset class="mo-f ${f.k}"><legend>${f.label} <em data-tag="${f.k}"></em></legend><div class="mo-seg">${f.options.map(([v, t]) => `<label><input type="radio" name="mo-${f.k}" value="${v}" data-k="${f.k}"><span>${t}</span></label>`).join('')}</div><small id="mo-e-${f.k}"></small></fieldset>`
      : `<div class="mo-f"><label for="mo-i-${f.k}">${f.label} <em data-tag="${f.k}"></em></label><div class="mo-in">${f.unit === '₹' ? '<span>₹</span>' : ''}<input id="mo-i-${f.k}" data-k="${f.k}" type="number" inputmode="decimal" min="0" max="${f.max}" step="${f.step || 'any'}" aria-describedby="mo-e-${f.k}">${f.unit && f.unit !== '₹' ? `<span>${f.unit}</span>` : ''}</div><small id="mo-e-${f.k}"></small></div>`)).join('');
  }
  function fillFields() {
    FIELDS.forEach((f) => { if (f.options) document.querySelectorAll(`[name="mo-${f.k}"]`).forEach((r) => { r.checked = r.value === raw(f.k); }); else input(f.k).value = raw(f.k); });
  }

  // ---------------------------------------------------------------- where the trip comes from
  const scenario = () => window.TATScenario.options();
  const corridors = () => { try { return window.TAT && window.TATScenario ? [...new Set((window.TAT_TRIPS || []).map((t) => t.cor))] : []; } catch (_) { return []; } };
  const tripName = (t) => (t.direction ? t.direction + ' · ' : '') + (t.file || 'trip');
  function source() {
    try {
      if (s.src === 'example') return { name: 'Example truck: 400 km', x: M.EXAMPLE };
      if (s.src === 'recorded') { if (!s.cor) return { none: 'Recorded trips did not load. Reload the page, or use the example truck.' }; return { name: s.cor + ', recorded averages', x: M.fromRecorded(window.TATScenario.trips(window.TAT_TRIPS), s.cor, scenario(), window.TAT) }; }
      if (!saved) return { none: 'No trip yet. Upload a trip to see your own.', link: true };
      const items = s.trip === 'all' ? saved.items : saved.items.filter((t) => String(t.id) === s.trip), x = M.fromEstimates(items, scenario(), window.TAT);
      return { name: s.trip === 'all' ? 'Average of ' + items.length + ' uploaded trips' : tripName(items[0]), x, items };
    } catch (_) { return { none: 'This trip could not be loaded. Reload the page, or use the example truck.' }; }
  }
  function readTrips() {
    saved = M.load(); if (saved && !saved.items.every((t) => t && t.ice && t.ev && t.specs && t.dieselMin > 0 && t.km > 0)) saved = null;
    if (saved && s.trip !== 'all' && !saved.items.some((t) => String(t.id) === s.trip)) s.trip = String((saved.items.find((t) => t.id === saved.sel) || saved.items[0]).id);
  }

  // ---------------------------------------------------------------- calculate, then draw
  const FIT = [[/^Hours/, 'hours'], [/^Days/, 'days'], [/^Time between/, 'gap'], [/^Number of/, 'trucks']];
  function calculate(S) {
    const x = S.x, errors = {}, over = (k, v) => (num(k) == null ? v : num(k));
    FIELDS.forEach((f) => { const el = input(f.k); if (!f.options && f.say && ((el && el.validity.badInput) || bad(f, raw(f.k)))) errors[f.k] = f.say; });
    const plan = { hoursPerDay: num('hours') ?? NaN, daysPerMonth: num('days') ?? NaN, gap: (num('gap') ?? NaN) / 60, trucks: num('trucks') ?? NaN,
      chargeWhileWaiting: raw('wait') === 'yes', wholeTripsPerDay: raw('mode') === 'whole', allChargingIncluded: !!(x.plan && x.plan.allChargingIncluded) };
    const money = { ratePerTrip: num('rate'), rateElectric: num('rateE'), paidShare: num('paid') == null ? null : num('paid') / 100, kmPerLitre: over('kmpl', x.kmPerLitre), gridKWhPerKm: over('kwh', x.gridKWhPerKm), dieselPrice: x.dieselPrice, tariff: x.tariff };
    const power = x.power && s.trial ? { ...x.power, chargerKW: s.trial } : x.power;
    const r = F.calculate({ legs: x.legs, plan, power, money });
    r.errors.forEach((e) => { const hit = FIT.find((p) => p[0].test(e)); if (hit) errors[hit[1]] = errors[hit[1]] || e; else errors.other = e; });
    return { errors, r, plan, money, power, x, name: S.name, src: s.src, items: S.items };
  }

  function update() {
    const S = source(), x = S.x, stop = S.none || (x && x.blocked);
    document.querySelectorAll('[name=source]').forEach((r) => { r.checked = r.value === s.src; });
    drawPick(S); $('inputs').hidden = !!stop; $('results').hidden = !!stop; last = stop ? null : last;
    $('blocked').innerHTML = x && x.blocked ? blocked(S) : '';
    if (stop) return say(S.none ? { big: esc(S.none), small: '' } : { big: S.items && S.items.length > 1 ? 'No electric result for these trips together.' : 'No electric result for this trip.', small: S.items && S.items.length > 1 ? 'At least one forecast is not reliable enough to turn into a month.' : s.src === 'recorded' ? '' : 'The forecast is not reliable enough to turn into a month.' });
    const c = calculate(S), wrong = Object.keys(c.errors).length > 0;
    drawInputs(c);
    if (!wrong) last = c;
    const mine = last && last.name === c.name && last.src === c.src;
    $('results').classList.toggle('old', wrong); $('verdict').classList.toggle('old', wrong); $('results').hidden = !mine;
    $('old').textContent = wrong ? (c.errors.other || 'Check the marked box.') + (mine ? ' These are the last good results.' : '') : '';
    if (!mine) return say({ big: 'Check the marked box to see the answer.', small: '' });
    if (wrong) return;
    keep(); say(verdict(c)); drawChain(c); drawDay(c); drawHelp(c); drawFleet(c); drawNotes(c);
    if (focusTo) { const el = document.querySelector(focusTo); focusTo = null; if (el) el.focus(); }
  }
  function say({ big, small }) { const h = `<p class="mo-big">${big}</p>${small ? `<p class="mo-small">${small}</p>` : ''}`, v = $('verdict'); if (v.dataset.h !== h) { v.dataset.h = h; v.innerHTML = h; } }

  function drawPick(S) {
    const x = S.x, opt = (v, t, on) => `<option value="${esc(v)}"${on ? ' selected' : ''}>${esc(t)}</option>`; let h = '';
    if (s.src === 'trip') h = !saved ? '<p>Estimate a trip on the Trip dashboard first. It then appears here.</p><a class="mo-btn main" href="estimator.html">Go to the Trip dashboard</a>'
      : saved.items.length > 1 ? `<label for="mo-which">Trip</label><select id="mo-which">${opt('all', 'All trips (average)', s.trip === 'all')}${saved.items.map((t) => opt(String(t.id), tripName(t), String(t.id) === s.trip)).join('')}</select>` : `<p><b>${esc(tripName(saved.items[0]))}</b></p>`;
    if (s.src === 'trip' && x && !x.blocked) h += `<p>Diesel <em class="tag">Measured</em> from your GPS file. Electric <em class="tag">Predicted</em> by the model.</p>${x.stale ? '<p class="mo-warn">The model needs retraining: it was trained on older data. Treat this forecast with care.</p>' : ''}`;
    if (s.src === 'recorded' && s.cor) h = `<label for="mo-which">Corridor</label><select id="mo-which">${corridors().map((c) => opt(c, c, c === s.cor)).join('')}</select>${x && x.counts ? `<p><em class="tag">Recorded</em> averages of ${plural(x.counts.diesel, 'diesel trip')} and ${plural(x.counts.electric, 'electric trip')}, both directions together.</p>` : ''}`;
    if (s.src === 'example') h = `<p><em class="tag">Example values</em> 400 km, 30 h by diesel, 27 h by electric with all charging and stops included. These are not findings from this study.</p>${saved ? '' : '<p>Upload a trip to see your own. <a href="estimator.html">Go to the Trip dashboard</a></p>'}`;
    if ($('pick').dataset.h !== h) { const had = document.activeElement && document.activeElement.id === 'mo-which'; $('pick').dataset.h = h; $('pick').innerHTML = h; if (had && $('which')) $('which').focus(); }
  }
  function blocked(S) {
    const rows = (S.items || []).map((t) => `<li>${esc(tripName(t))}: <b>${time(t.dieselMin / 60)}</b> by diesel <em class="tag">Measured</em>${S.items.length > 1 && t.blocked ? ' <b>Forecast not reliable</b>' : ''}</li>`).join('');
    return `<div class="mo-warn"><b>${esc(S.x.blocked)}</b></div>${rows ? `<ul class="mo-list">${rows}</ul>` : ''}<p>${S.items && S.items.length > 1 ? 'Choose another trip above, or use' : 'Use'} one of these instead.</p><button type="button" class="mo-btn" data-src="recorded">See a recorded route</button> <button type="button" class="mo-btn" data-src="example">See the example truck</button>`;
  }
  const label = (k) => (yours(k) ? 'Yours' : s.src === 'example' ? 'Example' : raw(k) === '' ? '' : 'Assumed');
  function drawInputs(c) {
    const x = c.x, ex = s.src === 'example', given = c.plan.allChargingIncluded;
    FIELDS.forEach((f) => {
      const err = c.errors[f.k], note = $('e-' + f.k), el = input(f.k);
      let t = label(f.k); if (f.more && !yours(f.k)) t = { kmpl: x.basis.energy, kwh: x.basis.energy }[f.k] || ''; if (f.k === 'wait' && given) t = '';
      const tag = document.querySelector(`[data-tag="${f.k}"]`); tag.textContent = t; tag.hidden = !t;
      note.textContent = err || { rate: raw('rate') === '' ? 'Needed for revenue.' : '', wait: given ? 'Not used: the example’s 27 h already includes all charging.' : raw('wait') === 'yes' ? 'It charges while it loads, unloads or waits.' : 'It charges after the time between trips.', mode: raw('mode') === 'whole' ? 'The vehicle starts fresh every morning.' : 'Trips run on past the end of the day.', kwh: given ? '' : `Used for the bill. Charging time uses ${fmt(c.power.kWhPerKm, 2)} kWh for each km, from Operating assumptions.` }[f.k] || '';
      note.className = err ? 'bad' : '';
      if (el) { if (err) el.setAttribute('aria-invalid', 'true'); else el.removeAttribute('aria-invalid'); }
    });
    document.querySelectorAll('[name="mo-wait"]').forEach((r) => { r.disabled = given; });
    input('rate').placeholder = 'Add your rate'; input('kmpl').placeholder = ok(x.kmPerLitre) ? fmt(x.kmPerLitre, 2) : ''; input('kwh').placeholder = ok(x.gridKWhPerKm) ? fmt(x.gridKWhPerKm, 2) : '';
    input('rateE').placeholder = raw('rate') === '' ? 'Same as diesel' : fmt(Number(raw('rate')), 2); input('paid').placeholder = '100';
    $('assume').textContent = ex ? `The example uses ₹${x.dieselPrice} a litre and ₹${x.tariff} a kWh. Operating assumptions below do not change it.` : `Prices, battery and charger come from Operating assumptions below: ₹${fmt(x.dieselPrice, 2)} a litre, ₹${fmt(x.tariff, 2)} a kWh, ${fmt(c.power.batteryKWh)} kWh battery, ${fmt(x.power.chargerKW)} kW charger.`;
  }

  function verdict({ r, plan }) {
    const d = r.electric.N - r.diesel.N, n = trips(Math.abs(d)), out = [];
    let big;
    if (r.verdict === 'none') big = r.electric.N > 0 ? `No diesel trip fits inside your working day. Electric fits <b class="e">${r.electric.perDay} a day</b>.` : 'No whole trip fits inside your working day.';
    else if (r.verdict === 'close') big = '<b>Too close to call.</b> The forecast could go either way.';
    else if (r.verdict === 'level' || n === '0') big = 'Both do <b>the same number of trips</b>.';
    else if (r.verdict === 'ahead') big = `Electric does <b class="e">${n} more ${n === '1' ? 'trip' : 'trips'} a month</b>, from the same working hours.`;
    else big = `Electric does <b class="d">${n} fewer ${n === '1' ? 'trip' : 'trips'} a month</b> with these settings.`;
    if (r.verdict === 'none' && !(r.electric.N > 0)) out.push('Choose “Runs day and night”, or allow more working hours.');
    if (r.verdict === 'close') out.push(`With diesel at 100, electric scores between ${fmt(r.range.slow.UE)} and ${fmt(r.range.quick.UE)}.`);
    if (r.TE > 100 && r.UE != null && r.UE < 100) out.push('Electric finishes each trip sooner, but recharging between trips uses up the time.');
    if (plan.wholeTripsPerDay && r.electric.N === r.diesel.N) out.push(`Electric needs ${time(r.electric.shortBy)} less a day to fit ${r.electric.perDay ? 'one more' : 'its first'} trip.`);
    return { big, small: out.join(' ') };
  }

  // ---------------------------------------------------------------- the five cards
  const tag = (what, t) => `<span>${what} <em class="tag">${t}</em></span>`;
  function cards({ r, plan, money, x }) {
    const d = r.diesel, e = r.electric, B = x.basis, g = r.range, ex = x === M.EXAMPLE, hrs = ['hours', 'days', 'gap', 'mode', 'wait'].some(yours) ? 'Yours' : ex ? 'Example' : 'Assumed';
    const range = (a, b, f) => (!g ? '' : f(a) === f(b) ? 'The typical error does not change this' : `Typical range ${f(a)} to ${f(b)}`), dT = (e.T - d.T) * 60, dN = e.N - d.N, dR = e.revenue - d.revenue;
    const each = r.billPerKm, pc = each.diesel > 0 && ok(each.electric) ? Math.round((1 - each.electric / each.diesel) * 100) : null, times = tag('Diesel time', B.diesel) + tag('Electric time', B.electric) + tag('Working month', hrs);
    const ue = r.UE == null ? null : Math.round(r.UE) - 100;
    return [
      { id: 'clock', word: 'Clock', name: 'Turnaround time and efficiency', d: [time(d.T), d.T, 'Score 100'], e: [time(e.T), e.T, 'Score ' + fmt(r.TE)], range: g ? range(g.slow.TE, g.quick.TE, fmt) : '',
        diff: Math.abs(dT) < 0.5 ? 'The same time' : `${time(Math.abs(dT) / 60)} ${dT < 0 ? 'quicker' : 'slower'} each trip`, tags: tag('Diesel', B.diesel) + tag('Electric', B.electric) },
      { id: 'count', word: 'Count', name: 'Trips a month', d: [trips(d.N), d.N, plan.wholeTripsPerDay ? plural(d.perDay, 'trip') + ' a day' : ''], e: [trips(e.N), e.N, plan.wholeTripsPerDay ? plural(e.perDay, 'trip') + ' a day' : ''],
        range: g ? range(g.slow.N, g.quick.N, trips) : '', diff: trips(Math.abs(dN)) === '0' ? 'The same number' : `${trips(Math.abs(dN))} ${dN > 0 ? 'more' : 'fewer'} ${trips(Math.abs(dN)) === '1' ? 'trip' : 'trips'}`, tags: times },
      { id: 'compare', word: 'Compare', name: 'Utilisation efficiency', d: [r.UE == null ? '–' : '100', d.km, fmt(d.km) + ' km'], e: [r.UE == null ? '–' : fmt(r.UE), e.km, fmt(e.km) + ' km'], range: g && g.slow.UE != null ? range(g.slow.UE, g.quick.UE, fmt) : '',
        diff: ue == null ? 'No diesel trip to compare with' : ue === 0 ? 'The same road covered' : `${Math.abs(ue)}% ${ue > 0 ? 'more' : 'less'} road covered`, tags: times },
      { id: 'cash', word: 'Cash', name: 'Revenue a month', d: ok(d.revenue) ? [rs(d.revenue), d.revenue, ''] : null, e: ok(e.revenue) ? [rs(e.revenue), e.revenue, ''] : null, range: '',
        diff: ok(d.revenue) && ok(e.revenue) ? (Math.abs(dR) < 0.5 ? 'The same revenue' : `${rs(Math.abs(dR))} ${dR > 0 ? 'more' : 'less'}`) : '', tags: ok(d.revenue) ? tag('Rate', yours('rate') || yours('rateE') ? 'Yours' : 'Example') + tag('Trips', ex ? 'Example' : 'Estimated') : '' },
      { id: 'charge', word: 'Charge', name: 'Energy consumed', d: ok(d.bill) ? [rs(d.bill), each.diesel, (ok(each.diesel) ? rs(each.diesel, 2) + ' for each km, ' : '') + fmt(d.litres) + ' litres'] : null, e: ok(e.bill) ? [rs(e.bill), each.electric, (ok(each.electric) ? rs(each.electric, 2) + ' for each km, ' : '') + fmt(e.kWh) + ' kWh'] : null, range: 'Bars show the cost for each km, because the distances differ.',
        diff: pc == null ? '' : pc === 0 ? 'The same for each km' : `${Math.abs(pc)}% ${pc > 0 ? 'less' : 'more'} for each km`, tags: tag('Diesel use', yours('kmpl') ? 'Yours' : B.energy) + tag('Electric use', yours('kwh') ? 'Yours' : B.energy) },
    ];
  }
  function drawChain(c) {
    $('chain').innerHTML = cards(c).map((k) => {
      const top = Math.max(k.d ? k.d[1] || 0 : 0, k.e ? k.e[1] || 0 : 0) || 1;
      const side = (v, cls, name) => (v ? `<div class="mo-v ${cls}"><span>${name}</span><strong${v[0].length > 10 ? ' class="long"' : ''}>${v[0]}</strong><i style="width:${Math.max(0, (v[1] || 0) / top * 100).toFixed(1)}%"></i><small>${v[2]}</small></div>` : '');
      return `<li class="mo-card" id="mo-c-${k.id}"><h3><b>${k.word}</b>${k.name}</h3><div class="mo-vs">${k.d && k.e ? side(k.d, 'd', 'Diesel') + side(k.e, 'e', 'Electric') : k.id === 'cash' ? '<p class="mo-add"><button type="button" class="mo-link" data-focus="rate">Add your rate per trip</button></p>' : '<p>Not known</p>'}</div>${k.diff ? `<p class="mo-diff">${k.diff}</p>` : ''}${k.range ? `<p class="mo-range">${k.range}</p>` : ''}<p class="mo-tags">${k.tags}</p><button type="button" class="mo-link" data-pop="month" data-id="${k.id}">How is this worked out?<span class="mo-sr"> ${k.name}</span></button></li>`;
    }).join('');
  }

  // ---------------------------------------------------------------- how is this worked out?
  P.define('month', (el) => {
    const c = last; if (!c) return null;
    const { r, plan, money, x, power } = c, d = r.diesel, e = r.electric, h = (v) => fmt(v, 3), many = x.legs.length > 1, inc = plan.allChargingIncluded, drive = avg(x.legs.map((l) => l.TeDrive)), way = e.T - drive;
    const line = (n, cls, t) => `<p class="rule"><b class="${cls}">${n}</b><br>${t}</p>`, two = (a, b) => line('Diesel', 'ice-t', a) + line('Electric', 'ev-t', b), rule = (t) => `<p class="rule">${t}</p><h3>With your numbers</h3>`;
    const share = money.paidShare == null ? 1 : money.paidShare, rateE = money.rateElectric == null ? money.ratePerTrip : money.rateElectric, N = (v) => fmt(v, 2), sub = c.name + (many ? ' · averages of ' + x.legs.length + ' trips' : '');
    const typical = r.range ? avg(x.legs.map((l) => l.Tpm)) * 60 : 0, rng = (k, f) => (r.range && r.range.slow[k] != null ? `<p>The forecast is typically off by about ${Math.round(typical)} min. ${f(r.range.slow[k]) === f(r.range.quick[k]) ? 'Moving the electric time by that much does not change this result.' : `Moving the electric time by that much gives ${f(r.range.slow[k])} to ${f(r.range.quick[k])}.`} This is a typical error, not a guaranteed limit.</p>` : '');
    const D = {
      clock: () => ({ title: 'Clock: turnaround time and efficiency', body: `<p>Divide the diesel trip time by the electric trip time and multiply by 100. Diesel is always 100. Above 100, electric finishes sooner.</p>${rule('Efficiency = diesel trip time ÷ electric trip time × 100')}<p class="rule">${h(d.T)} h ÷ ${h(e.T)} h × 100 = <b>${fmt(r.TE, 1)}</b></p>${inc ? '<p>The electric time already includes all charging.</p>' : way * 60 >= 0.5 ? `<p>The electric time is ${time(drive)} of driving and stops plus ${time(way)} of charging on the way.</p>` : '<p>No charging is needed on the way.</p>'}${rng('TE', (v) => fmt(v, 1))}<p class="note">A trip is one way, from departure to arrival. The recharge before the next trip is counted in the next card.</p>` }),
      count: () => {
        const w = plan.wholeTripsPerDay, one = (m) => (w ? `Cycle: ${h(m.T)} + ${h(m.G)} = ${h(m.C)} h<br>(${h(plan.hoursPerDay)} + ${h(m.G)}) ÷ ${h(m.C)} = ${h((plan.hoursPerDay + m.G) / m.C)}, so ${plural(m.perDay, 'whole trip')} a day<br>${m.perDay} × ${fmt(plan.daysPerMonth, 1)} days = <b>${trips(m.N)} trips</b>` : `Cycle: ${h(m.T)} + ${h(m.G)} = ${h(m.C)} h<br>${fmt(m.H, 1)} h ÷ ${h(m.C)} h = <b>${trips(m.N)} trips</b>`);
        return { title: 'Count: trips a month', body: `<p>Add the time between trips to the trip time. ${w ? 'Count how many whole trips fit in one working day, then multiply by the days.' : 'Divide the working hours in the month by that.'}</p>${rule(w ? 'Trips a day = whole part of ((hours a day + time between trips) ÷ cycle)<br>Trips a month = trips a day × days' : 'Cycle = trip time + time between trips<br>Trips = working hours in the month ÷ cycle')}${two(one(d), one(e))}${inc ? '<p>All charging is already inside the electric trip time, so nothing is added between trips.</p>' : `<h3>Electric time between trips</h3><p class="rule">Recharge = energy to put back ÷ (charger efficiency × charger power) = <b>${time(e.between)}</b><br>${plan.chargeWhileWaiting ? `The larger of ${time(plan.gap)} and ${time(e.between)}` : `${time(plan.gap)} + ${time(e.between)}`} = <b>${time(e.G)}</b></p>${many && plan.chargeWhileWaiting ? '<p class="note">With several trips, this is worked out for each trip and then averaged.</p>' : ''}<p>It puts back what the trip used, up to the battery between ${Math.round(power.socStart * 100)}% and ${Math.round(power.socMin * 100)}%, with a ${fmt(power.chargerKW)} kW charger. The Trip dashboard does not count this, because it covers one trip only.</p>`}${rng('N', trips)}` };
      },
      compare: () => ({ title: 'Compare: utilisation efficiency', body: `<p>Compare the kilometres each vehicle covers in a month. Both use the same trip distance, measured on the diesel trip.</p>${rule('Distance = trips × trip distance<br>Efficiency = electric distance ÷ diesel distance × 100')}${two(`${N(d.N)} × ${fmt(r.D, 1)} km = <b>${fmt(d.km)} km</b>`, `${N(e.N)} × ${fmt(r.D, 1)} km = <b>${fmt(e.km)} km</b>`)}${r.UE == null ? '' : `<p class="rule">${fmt(e.km)} ÷ ${fmt(d.km)} × 100 = <b>${fmt(r.UE, 1)}</b></p>`}${rng('UE', (v) => fmt(v, 1))}${r.UE == null ? '' : `<p>The trip score is ${fmt(r.TE, 1)} and the month score is ${fmt(r.UE, 1)}. ${Math.abs(r.TE - r.UE) < 0.05 ? 'They are equal here because waiting changes nothing. With waits and recharging, a vehicle can win the trip and lose the month.' : plan.wholeTripsPerDay ? 'They differ because a month counts the time between trips, and only whole trips each day.' : 'They differ because a month also counts the time between trips. A vehicle can win the trip and lose the month.'}</p>`}` }),
      cash: () => ({ title: 'Cash: revenue a month', body: `<p>Multiply the paid trips by the rate for one trip.</p>${ok(d.revenue) && ok(e.revenue) ? rule('Revenue = trips × share of trips paid × rate') + two(`${N(d.N)} × ${fmt(share * 100, 1)}% × ${rs(money.ratePerTrip)} = <b>${rs(d.revenue)}</b>`, `${N(e.N)} × ${fmt(share * 100, 1)}% × ${rs(rateE)} = <b>${rs(e.revenue)}</b>`) : '<p class="rule">Revenue = trips × share of trips paid × rate</p><p>Add your rate per trip to see the result.</p>'}<p class="note">This is revenue, not profit. Loan, driver, tolls, tyres and maintenance are not included.</p>` }),
      charge: () => ({ title: 'Charge: energy consumed', body: `<p>Multiply the kilometres by the energy for each kilometre, then by the price.</p>${ok(d.bill) && ok(e.bill) ? rule('Energy = distance × energy for each km<br>Bill = energy × price') + two(`${fmt(d.km)} km ÷ ${fmt(money.kmPerLitre, 2)} km a litre = ${fmt(d.litres)} litres<br>${fmt(d.litres)} × ${rs(money.dieselPrice, 2)} = <b>${rs(d.bill)}</b>`, `${fmt(e.km)} km × ${fmt(money.gridKWhPerKm, 3)} kWh = ${fmt(e.kWh)} kWh<br>${fmt(e.kWh)} × ${rs(money.tariff, 2)} = <b>${rs(e.bill)}</b>`) : ''}<p>The two bills cover different distances, so compare the cost for each km.</p><p class="note">Units billed at the charger include charging losses. ${x === M.EXAMPLE ? 'All figures are examples.' : 'The dashboard’s energy figures are estimated for an intercity bus. For a truck, type your own.'}</p>` }),
    }[el.dataset.id]();
    D.sub = sub; return D;
  });

  // ---------------------------------------------------------------- one working day, drawn to scale
  function drawDay({ r, plan }) {
    const d = r.diesel, e = r.electric, long = d.T > plan.hoursPerDay + 1e-9 || e.T > plan.hoursPerDay + 1e-9, whole = plan.wholeTripsPerDay && !long, span = long ? 2 * d.C : plan.hoursPerDay;
    const fits = (m) => (whole ? m.perDay : Math.floor((span + m.G) / m.C + 1e-9)), box = $('day'), nd = fits(d), ne = fits(e);
    const text = `In ${time(span)}, diesel finishes ${plural(nd, 'trip')} and electric finishes ${plural(ne, 'trip')}.` + (whole ? ` Diesel has ${time(d.shortBy)} too little time for one more, electric ${time(e.shortBy)}.` : ' A trip that fades out at the edge carries on after it.') + (e.between > 0 ? ` Electric charges for ${time(e.between)} between trips.` : '') + (long && plan.wholeTripsPerDay ? ' At least one of the two cannot finish a trip inside your working day.' : '');
    if (!box.firstChild) box.innerHTML = '<h2></h2><p class="mo-note"></p><div class="mo-svg"></div><p class="mo-key"><span><i class="d"></i>Diesel trip</span><span><i class="e"></i>Electric trip</span><span><i class="w"></i>Time between trips</span><span class="ck"><i class="c"></i>Charging between trips</span></p>';
    box.querySelector('h2').textContent = long ? 'Two full diesel cycles, drawn to scale' : 'One working day, drawn to scale'; box.querySelector('p').textContent = text; box.querySelector('.ck').hidden = !(e.between > 0);
    const host = box.querySelector('.mo-svg'), W = Math.max(240, host.clientWidth), X = (t) => t / span * W, step = [0.5, 1, 2, 3, 4, 6, 8, 12, 24, 48, 96].find((q) => X(q) >= 46) || Math.ceil(46 / W * span), f = (v) => v.toFixed(2);
    const lane = (m, k, y, charge) => {
      const out = [], n = whole ? m.perDay : 600, rect = (a, b, cls) => { const x0 = X(a), x1 = X(Math.min(b, span)); if (x1 - x0 > 0.05) out.push(`<rect class="${cls}" x="${f(x0)}" y="${y}" width="${f(Math.max(0.5, x1 - x0 - 1))}" height="42" rx="${Math.min(6, (x1 - x0) / 4).toFixed(1)}"/>`); };
      for (let i = 0; i < n && i * m.C < span - 1e-9; i++) {
        const a = i * m.C, b = a + m.T, cut = b > span + 1e-9;
        rect(a, b, k + (cut ? ' cut' : '')); if (X(Math.min(b, span)) - X(a) > 26) out.push(`<text class="in ${k}" x="${f(X(a) + 8)}" y="${y + 26}">${i + 1}</text>`);
        if (cut || (whole && i === n - 1)) break;
        rect(b, a + m.C, 'w ' + k); if (charge) { const from = plan.chargeWhileWaiting ? b : b + plan.gap; rect(from, Math.min(from + charge, a + m.C), 'c'); }
      }
      return out.join('');
    };
    const ticks = []; for (let t = 0; t <= span + 1e-9; t += step) { const x = X(t), last = x > W - 24; ticks.push(`<line x1="${f(Math.min(W - 0.5, Math.max(0.5, x)))}" x2="${f(Math.min(W - 0.5, Math.max(0.5, x)))}" y1="24" y2="152"/><text x="${f(last ? W : x)}" y="170" text-anchor="${last ? 'end' : t ? 'middle' : 'start'}">${fmt(t, 1)} h</text>`); }
    host.innerHTML = `<svg role="img" aria-label="${esc(text)}" width="${W}" height="176" viewBox="0 0 ${W} 176"><defs>${['d', 'e'].map((k) => `<linearGradient id="mo-g-${k}"><stop offset="0" class="${k}"/><stop offset="1" class="${k}" stop-opacity="0.08"/></linearGradient>`).join('')}<pattern id="mo-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" class="hb"/><rect width="3" height="6" class="hf"/></pattern></defs><g class="ax">${ticks.join('')}</g><text class="nm" x="0" y="16">Diesel</text>${lane(d, 'd', 26, 0)}<text class="nm" x="0" y="96">Electric</text>${lane(e, 'e', 106, e.between)}</svg>`;
  }

  // ---------------------------------------------------------------- what would help most
  function drawHelp({ r, plan, x }) {
    const L = r.levers, e = r.electric, now = plan.gap * 60, out = [], trying = s.trial ? `<div class="mo-tip"><p>You are trying a <b>${fmt(s.trial)} kW</b> charger on this page. Operating assumptions have not changed.</p><button type="button" class="mo-btn" id="mo-undo">Go back to ${fmt(x.power.chargerKW)} kW</button></div>` : '';
    if (L.breakEvenGap > 0) { const m = L.breakEvenGap * 60, to = Math.floor(m + 1e-9) + 1;
      out.push(`<div class="mo-tip"><p>Electric ${plan.wholeTripsPerDay ? 'is ready for its next trip sooner than diesel' : 'does more trips'} when the time between trips is longer than <b>${time(L.breakEvenGap)}</b>.</p>${now < to && to <= 1440 ? `<button type="button" class="mo-btn" data-gap="${to}">Try ${to} min</button>` : `<p class="mo-note">Yours is ${time(plan.gap)}, so you are already past it.</p>`}</div>`); }
    if (L.waitAdded * 60 > 0.5 && L.chargerToHide != null) { const kW = Math.ceil(L.chargerToHide - 1e-9); out.push(`<div class="mo-tip"><p>A <b>${fmt(kW)} kW</b> charger would finish charging in the time you already wait.</p><p class="mo-note">Check that the vehicle can accept that much power.</p><button type="button" class="mo-btn" data-kw="${kW}">Try ${fmt(kW)} kW</button></div>`); }
    if (plan.wholeTripsPerDay && e.shortBy > 0) out.push(`<div class="mo-tip"><p>You are <b>${time(e.shortBy)} a day</b> short of ${e.perDay ? 'one more' : 'a first'} electric trip.</p></div>`);
    if (L.tripTimeSaved * 60 < -0.5 && r.UE != null && r.UE < 100) out.unshift(`<div class="mo-tip"><p>The electric trip itself takes <b>${time(-L.tripTimeSaved)}</b> longer. It needs a quicker trip, for example less charging or stopping on the way, to catch up.</p></div>`);
    else if (r.UE != null && r.UE < 100 && !plan.chargeWhileWaiting && !plan.allChargingIncluded) out.unshift(`<div class="mo-tip"><p>Charging <b>while</b> it loads, unloads or waits would save time between trips.</p><button type="button" class="mo-btn" data-wait>Try it</button></div>`);
    $('help').hidden = !(out.length || trying); $('help').innerHTML = `<h2 tabindex="-1" id="mo-help-h">What would help most?</h2><div class="mo-tips">${trying}${out.slice(0, 3).join('')}</div>`;
  }

  function sameWork(r) { const n = r.fleet.trucks, w = n * r.UE / 100; return { n, w: w >= n ? Math.floor(w + 1e-9) : Math.ceil(w - 1e-9) }; }
  function drawFleet({ r, plan }) {
    const f = r.fleet, n = f.trucks; $('fleet').hidden = n < 2; if (n < 2) return;
    const row = (l, a, b) => `<tr><th scope="row">${l}</th><td>${a}</td><td>${b}</td></tr>`, k = r.UE == null ? null : sameWork(r);
    $('fleet').innerHTML = `<h2>The whole fleet: ${fmt(n)} vehicles</h2>${k ? `<p class="mo-line">${fmt(k.n)} electric vehicles do the work of <b>${fmt(k.w)} diesel ${k.w === 1 ? 'vehicle' : 'vehicles'}</b>.${r.verdict === 'close' ? ' The forecast could go either way.' : ''}</p>` : ''}<div class="mo-scroll"><table class="mo-table"><thead><tr><th scope="col">In a month</th><th scope="col">Diesel</th><th scope="col">Electric</th></tr></thead><tbody>${row('Trips', trips(f.dieselTrips), trips(f.electricTrips))}${ok(f.dieselRevenue) && ok(f.electricRevenue) ? row('Revenue', rs(f.dieselRevenue), rs(f.electricRevenue)) : ''}${ok(f.dieselBill) && ok(f.electricBill) ? row('Energy bill', rs(f.dieselBill), rs(f.electricBill)) : ''}</tbody></table></div>`;
  }

  // ---------------------------------------------------------------- notes and the plain-text copy
  const NOTES = ['The model learnt from intercity buses, and the energy settings are for a bus. For a truck, type your own km for each litre and kWh for each km.', 'Revenue and energy bill are not profit. Loan, driver, tolls, tyres and maintenance are not included.'];
  const version = () => { const m = (window.TAT_BUNDLE || {}).meta || {}; return m.data_version || 'not loaded'; };
  function drawNotes() {
    $('notes').innerHTML = `<h2>Read this with the result</h2><ul class="mo-list">${NOTES.map((n) => `<li>${n}</li>`).join('')}<li>Not counted: waiting in a queue for a charger, diesel refuelling, lower payload and battery ageing. If a diesel vehicle refuels between trips, include it in the time between trips.</li></ul><p class="mo-note">Data version ${esc(version())}</p><button type="button" class="mo-btn main" id="mo-copy">Copy summary</button> <span id="mo-copied" role="status"></span>`;
  }
  function summary(c) {
    const { r, plan, money, x } = c, strip = (h) => { const t = document.createElement('div'); t.innerHTML = h.replace(/<\/span>/g, '; '); return t.textContent.replace(/; $/, '').replace(/\s+/g, ' ').trim(); }, v = verdict(c), L = [];
    L.push('Trips to Rupees: one vehicle, one month', strip(v.big + ' ' + v.small), '', 'Source: ' + c.name + ' (diesel ' + x.basis.diesel + ', electric ' + x.basis.electric + ')');
    if (x.stale) L.push('The model needs retraining: it was trained on older data.');
    L.push('', 'Inputs');
    const inp = (l, t, k) => L.push(`- ${l}: ${t}${k ? ` (${yours(k) ? 'Yours' : x === M.EXAMPLE ? 'Example' : 'Assumed'})` : ''}`);
    inp('Working hours a day', fmt(plan.hoursPerDay, 2), 'hours'); inp('Working days a month', fmt(plan.daysPerMonth, 2), 'days'); inp('Time between trips', time(plan.gap), 'gap');
    if (!plan.allChargingIncluded) inp('Charges', plan.chargeWhileWaiting ? 'while it waits' : 'after the wait', 'wait'); inp('Trips counted', plan.wholeTripsPerDay ? 'whole trips each day' : 'runs day and night', 'mode');
    if (ok(money.ratePerTrip)) inp('Rate for one trip', rs(money.ratePerTrip), 'rate'); if (money.rateElectric != null) inp('Electric rate for one trip', rs(money.rateElectric), 'rateE'); if (money.paidShare != null) inp('Share of trips paid', fmt(money.paidShare * 100, 1) + '%', 'paid');
    inp('Vehicles', fmt(plan.trucks), 'trucks'); if (ok(money.kmPerLitre)) L.push(`- Diesel: ${fmt(money.kmPerLitre, 2)} km for each litre (${yours('kmpl') ? 'Yours' : x.basis.energy}), ₹${fmt(money.dieselPrice, 2)} a litre`); if (ok(money.gridKWhPerKm)) L.push(`- Electric: ${fmt(money.gridKWhPerKm, 2)} kWh for each km (${yours('kwh') ? 'Yours' : x.basis.energy}), ₹${fmt(money.tariff, 2)} a kWh`);
    if (c.power) L.push(`- Battery ${fmt(c.power.batteryKWh)} kWh, charger ${fmt(c.power.chargerKW)} kW${s.trial ? ' (tried on this page)' : ''}`);
    L.push('', 'Results, diesel / electric');
    cards(c).forEach((k, i) => L.push(`${i + 1}. ${k.word}, ${k.name}: ` + (k.d && k.e ? [`${k.d[0]}${k.d[2] ? ` (${k.d[2]})` : ''} / ${k.e[0]}${k.e[2] ? ` (${k.e[2]})` : ''}`, k.diff, k.id === 'charge' ? '' : k.range, strip(k.tags)].filter(Boolean).join('. ') : 'not entered')));
    if (r.range) L.push('The range uses the typical forecast error. It is not a guaranteed limit.');
    if (r.fleet.trucks > 1 && r.UE != null) { const w = sameWork(r); L.push('', `Fleet: ${fmt(w.n)} electric vehicles do the work of ${fmt(w.w)} diesel vehicles.`); }
    L.push('', 'Notes', ...NOTES.map((n) => '- ' + n), 'Data version: ' + version()); return L.join('\n');
  }
  async function copy() {
    const text = summary(last); let done = false;
    try { await navigator.clipboard.writeText(text); done = true; } catch (_) { const t = document.createElement('textarea'); t.value = text; t.style.cssText = 'position:fixed;opacity:0'; document.body.append(t); t.select(); try { done = document.execCommand('copy'); } catch (__) { /* not allowed */ } t.remove(); $('copy').focus(); }
    $('copied').textContent = done ? 'Copied.' : 'Copying is blocked in this browser.';
  }

  // ---------------------------------------------------------------- events
  function choose(src) { s.src = src; s.trial = null; fillFields(); update(); }
  function put(k, v) { if (v === '' && !field(k).need) delete group()[k]; else group()[k] = v; }
  function init() {
    buildFields(); readTrips(); s.cor = corridors()[0] || null; s.src = saved ? 'trip' : 'example'; fillFields(); update();
    document.addEventListener('input', (e) => { const k = e.target.dataset && e.target.dataset.k; if (k) { put(k, e.target.value); update(); } });
    document.addEventListener('change', (e) => { const t = e.target; if (t.name === 'source') choose(t.value); else if (t.id === 'mo-which') { if (s.src === 'trip') s.trip = t.value; else s.cor = t.value; s.trial = null; update(); } });
    document.addEventListener('click', (e) => {
      const b = e.target.closest('button'); if (!b) return; const set = b.dataset;
      if (set.src) { choose(set.src); document.querySelector('[name=source]:checked').focus(); }
      else if (set.focus) { input(set.focus).scrollIntoView({ block: 'center' }); input(set.focus).focus({ preventScroll: true }); }
      else if (set.gap || set.kw || 'wait' in set || b.id === 'mo-undo') { if (set.gap) put('gap', set.gap); else if (set.kw) s.trial = Number(set.kw); else if (b.id === 'mo-undo') s.trial = null; else put('wait', 'yes'); focusTo = set.kw ? '#mo-undo' : '#mo-help-h'; fillFields(); update(); }
      else if (b.id === 'mo-reset') { s.typed = { mine: {}, example: {} }; s.trial = null; fillFields(); update(); try { localStorage.removeItem(KEY); } catch (_) { /* storage blocked */ } }
      else if (b.id === 'mo-copy') copy();
    });
    window.addEventListener('tat-scenario-change', () => { s.trial = null; update(); });
    window.addEventListener('pageshow', (e) => { if (e.persisted) { readTrips(); update(); } });
    let w = 0; if (window.ResizeObserver) new ResizeObserver(() => { const now = $('day').clientWidth; if (last && now && now !== w) { w = now; drawDay(last); } }).observe($('day'));
  }
  if (document.readyState === 'complete') init(); else document.addEventListener('DOMContentLoaded', init); // after scenario.js has restored the saved assumptions
})();
