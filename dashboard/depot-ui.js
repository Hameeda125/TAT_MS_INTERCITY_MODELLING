/* Depot section: KPIs, replay clock, 3D canvas, live TAT breakdown, object details, and the pop-ups for phases and charging what-if.
 * Recorded trips (energy.html) shows recorded averages. Trip dashboard (estimator.html) shows one uploaded trip:
 * its page sends a 'tat-estimate' event with the finished estimates, and the section starts on the first one.
 * Numbers come from depot-data.js; the scene is loaded on demand from depot-scene.js. */
(function () {
  'use strict';
  if (!window.DepotData) return;
  const here = document.getElementById('depot');
  if (here && here.dataset.source !== 'estimate') return start(here, null);
  window.addEventListener('tat-estimate', function first(e) { if (!e.detail.items.length) return; window.removeEventListener('tat-estimate', first); start(e.detail.host, e.detail); });

function start(host, estimate) {
  const D = window.DepotData, PH = D.PHASES, $ = (s) => host.querySelector(s), $$ = (s) => [...host.querySelectorAll(s)];
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, P = window.TATPop;
  const KIND = { rec: 'Recorded', pred: 'Predicted', est: 'Estimated', asm: 'Assumed', no: '' };
  // Replay layout in seconds at 1×. Only `trip` has recorded minutes behind it; the rest is untimed animation.
  const T = { board: 1.8, trip: 11, alight: 1.8, back: 6 }, TOTAL = T.board + T.trip + T.alight + T.back;
  const s = { trips: window.TAT_TRIPS || [], strict: false, cor: null, mode: 'both', sel: null, clock: 0, playing: !calm, speed: 1, specs: null, est: estimate };
  const chosen = () => s.est && s.est.items.find((x) => x.id === s.est.sel); // the uploaded trip on screen
  let v, all = [], tl, objs, scene = null, span = 1, lastPhase = '';

  host.innerHTML = `
  <div class="dp-top">
    <div><h1><span id="dp-verdict"></span> <button class="info" data-pop="tat" aria-label="What TAT means">i</button></h1><p id="dp-why" class="dp-sub"></p><p id="dp-warn" class="dp-warn" role="status" hidden></p></div>
    <div class="dp-seg" role="group" aria-label="Show"><button data-mode="ev"><i class="dot ev"></i>EV</button><button data-mode="ice"><i class="dot ice"></i>ICE</button><button data-mode="both">Compare</button></div>
  </div>
  <div class="dp-cors" role="group" aria-label="${estimate ? 'Uploaded trip' : 'Corridor'}"></div>
  <div class="dp-kpis"></div>
  <div class="dp-stage">
    <div class="dp-canvas">
      <canvas aria-label="3D depot model. Its objects are labelled with buttons." role="img"></canvas>
      <svg class="dp-lines" aria-hidden="true"><path data-l="ev"/><path data-l="ice"/><path data-l="sel"/></svg>
      <div class="dp-tags" role="group" aria-label="Objects in the depot"></div>
      <div class="dp-card bus ev" data-c="ev"></div><div class="dp-card bus ice" data-c="ice"></div>
      <div class="dp-card sel" hidden></div><div class="dp-tip" hidden></div>
      <span class="dp-sim">${estimate ? 'Simulated replay of this trip. The order of phases is schematic. Trucks are drawn for illustration: the forecast comes from bus data.' : 'Simulated replay of average recorded times. Not a live feed. Trucks are drawn for illustration: the times were recorded on buses.'}</span>
      <div class="dp-view"><button data-z="1.25" aria-label="Zoom in">+</button><button data-z="0.8" aria-label="Zoom out">−</button><button data-reset>Reset view</button></div>
      <p class="dp-fail" hidden>This browser could not start 3D graphics. The breakdown and the list beside it show the same numbers.</p>
    </div>
    <aside class="dp-panel" id="dp-breakdown" aria-label="TAT breakdown and object details"></aside>
  </div>
  <div class="dp-play">
    <button class="dp-pp"></button>
    <div class="dp-seg" role="group" aria-label="Speed">${[0.5, 1, 2, 4].map((x) => `<button data-speed="${x}">${x}×</button>`).join('')}</div>
    <div class="dp-scrub"><div class="dp-track ev"></div><div class="dp-track ice"></div><input type="range" min="0" max="1000" value="0" aria-label="Turnaround timeline"></div>
    <output class="dp-clock"></output>
  </div>`;

  const canvas = $('canvas'), wrapEl = $('.dp-canvas'), panel = $('.dp-panel'), selCard = $('.dp-card.sel'), tip = $('.dp-tip'), range = $('.dp-scrub input');
  const rule = () => window.TAT.chargingFor;
  const baseSpecs = () => (s.est ? { ...chosen().r.specs } : { ...window.TAT.MODEL_INFO.defaultSpecs, ...((window.TATScenario && TATScenario.options().specs) || {}) });
  const ctx = () => ({ specs: baseSpecs(), soc: rule()(1, baseSpecs()).soc, energy: s.est ? chosen().r.energyParameters : window.TATScenario ? TATScenario.options().energy : window.TAT.ENERGY_DEFAULTS });

  // ---------------------------------------------------------------- data
  function recompute() {
    const trips = window.TATScenario ? TATScenario.trips(s.trips) : s.trips, cors = D.corridors(trips);
    const views = cors.map((c) => D.view(trips, c, s.strict)).filter((x) => x.ok);
    if (s.est) return recomputeTrip(views);
    host.hidden = !views.length; if (!views.length) return;
    if (!views.some((x) => x.cor === s.cor)) { // start on the busiest corridor that includes charging
      s.cor = [...views].sort((a, b) => (b.charging.stops > 0) - (a.charging.stops > 0) || b.rows.length - a.rows.length)[0].cor;
    }
    all = views; v = views.find((x) => x.cor === s.cor); tl = { ev: D.timeline(v.ev), ice: D.timeline(v.ice) }; span = Math.max(tl.ev.total, tl.ice.total);
    objs = D.objects(v, ctx());
    drawAll(views);
  }
  function recomputeTrip(views) {
    const it = chosen(), next = it && D.tripView(it.r);
    host.hidden = !(next && next.ok); if (host.hidden) return;
    all = views; v = next; tl = { ev: D.timeline(v.ev), ice: D.timeline(v.ice) }; span = Math.max(tl.ev.total, tl.ice.total);
    const c = D.corridors(s.trips).map((x) => D.view(s.trips, x, false)).find((x) => x.cor === v.corridor);
    objs = D.tripObjects(v, { ...ctx(), recorded: c && c.directions.find((d) => d.dir === v.cor) });
    drawAll(views);
  }
  function drawAll(views) {
    drawHead(views); drawKpis(); drawTracks(); drawPanel(); drawBusCards(); lastPhase = ''; tick();
  }
  const gapText = (x) => (!x.winner ? 'Same TAT' : `${x.winner} ${Math.abs(Math.round(x.gap))} min faster`);

  function drawTripHead() {
    const g = Math.abs(Math.round(v.gap)), head = $('#dp-verdict'), was = head.textContent, c = v.charging, on = v.from ? ` from ${esc(v.from)} to ${esc(v.to)}` : ' on this trip';
    head.innerHTML = v.winner ? `Electric would be <b class="${v.winner.toLowerCase()}">${g} min ${v.winner === 'EV' ? 'faster' : 'slower'}</b>${on}` : `Electric would take the same time${on}`;
    $('#dp-why').textContent = `The diesel time is measured from ${v.file}. The electric time is predicted${v.warning || v.medAE == null ? '' : `, with a typical error of about ${Math.round(v.medAE)} min`}. ${c.stops ? `It includes ${D.f0(c.minutes)} min of charging.` : 'No charging stop is needed.'}`;
    $('#dp-warn').hidden = !v.warning; $('#dp-warn').textContent = v.warning;
    const many = s.est.items.length > 1; $('.dp-cors').hidden = !many;
    $('.dp-cors').innerHTML = many ? s.est.items.map((x) => { const d = Math.round(x.r.ev.tat - x.r.ice.tat); return `<button data-trip="${x.id}" aria-pressed="${x.id === s.est.sel}"><span>${esc(x.name)}</span><b class="${d < 0 ? 'ev' : d > 0 ? 'ice' : ''}">${d ? `EV ${Math.abs(d)} min ${d < 0 ? 'faster' : 'slower'}` : 'Same TAT'}</b></button>`; }).join('') : '';
    if (was && was !== head.textContent) { P.enter(head.parentNode, 8, 420); P.enter($('#dp-why'), 8, 420); }
  }
  function drawHead(views) {
    if (v.trip) return drawTripHead();
    const g = Math.abs(Math.round(v.gap)), c = v.ev.t[0], rest = v.gap - c;
    const head = $('#dp-verdict'), was = head.textContent;
    head.innerHTML = v.winner ? `The <b class="${v.winner.toLowerCase()}">${v.winner}</b> is ${g} min faster on ${esc(v.cor)}` : `EV and ICE take the same time on ${esc(v.cor)}`;
    $('#dp-why').textContent = c > 0
      ? `EV TAT includes ${D.f0(c)} min of charging on average. Leaving charging out, the EV would be ${Math.abs(Math.round(rest))} min ${rest > 0 ? 'slower' : 'faster'}.`
      : 'No EV trip here needed a charging stop. TAT is the full trip time, from departure to arrival.';
    $('.dp-cors').innerHTML = views.map((x) => `<button data-cor="${esc(x.cor)}" aria-pressed="${x.cor === s.cor}"><span>${esc(x.cor)}</span><b class="${(x.winner || '').toLowerCase()}">${gapText(x)}</b></button>`).join('');
    if (was && was !== head.textContent) { P.enter(head.parentNode, 8, 420); P.enter($('#dp-why'), 8, 420); }
  }
  const shown = {};
  function count(el, key, to, fmt) {
    const from = shown[key] ?? 0; shown[key] = to; if (calm || from === to) { el.textContent = fmt(to); return; }
    const t0 = performance.now(); (function step(n) { if (shown[key] !== to || !el.isConnected) return; const p = Math.min(1, Math.max(0, (n - t0) / 900)), k = 1 - (1 - p) ** 3; el.textContent = fmt(from + (to - from) * k); if (p < 1) requestAnimationFrame(step); })(t0);
  }
  function drawKpis() {
    const win = v.winner;
    $('.dp-kpis').innerHTML = `
      <button data-pop="kpi" data-id="ev" class="dp-kpi ev ${win === 'EV' ? 'win' : ''}"><span>EV TAT${win === 'EV' ? '<em>Faster</em>' : ''}</span><strong><b data-k="ev"></b> min</strong><small>${D.hm(v.ev.tat)}${v.trip ? ', predicted' : ''}</small></button>
      <button data-pop="kpi" data-id="ice" class="dp-kpi ice ${win === 'ICE' ? 'win' : ''}"><span>ICE TAT${win === 'ICE' ? '<em>Faster</em>' : ''}</span><strong><b data-k="ice"></b> min</strong><small>${D.hm(v.ice.tat)}${v.trip ? ', measured' : ''}</small></button>
      <button data-pop="kpi" data-id="gap" class="dp-kpi"><span>EV against ICE</span><strong><b data-k="gap"></b> min</strong><small>${v.gap > 0 ? '+' : v.gap < 0 ? '−' : ''}${Math.abs(v.pct).toFixed(1)}% of ICE TAT</small></button>
      ${v.trip ? `<button data-pop="kpi" data-id="charge" class="dp-kpi"><span>Charging needed</span><strong><b data-k="chg"></b> min</strong><small>${v.charging.stops ? `${v.charging.stops} stop${v.charging.stops > 1 ? 's' : ''} at ${D.f0(baseSpecs().chargerKW)} kW` : 'No stop needed'}</small></button>` : `<button data-pop="kpi" data-id="trips" class="dp-kpi"><span>Trips recorded</span><strong class="two"><i class="dot ev"></i><b data-k="nev"></b><i class="dot ice"></i><b data-k="nice"></b></strong><small>${v.ev.days} EV days, ${v.ice.days} ICE days</small></button>`}`;
    const k = (n) => $(`[data-k=${n}]`);
    count(k('ev'), 'ev', v.ev.tat, D.f0); count(k('ice'), 'ice', v.ice.tat, D.f0); count(k('gap'), 'gap', v.gap, D.signed); if (v.trip) return count(k('chg'), 'chg', v.charging.minutes, D.f0);
    count(k('nev'), 'nev', v.ev.n, D.f0); count(k('nice'), 'nice', v.ice.n, D.f0);
  }

  // ---------------------------------------------------------------- breakdown: two live columns beside the scene, every phase in a pop-up
  const pct = (x) => (x * 100).toFixed(3) + '%';
  const GROUPS = [['Charging', 'Refuelling', [0]], ['Standing', 'Standing', [1, 2]], ['Driving', 'Driving', [3, 4, 5, 6]]]; // bottom to top
  const groupMin = (t, g) => GROUPS[g][2].reduce((a, i) => a + t[i], 0);
  function liveHtml() {
    const max = Math.max(v.ev.tat, v.ice.tat);
    const col = (id, name) => { const x = v[id], seg = (g, live) => { const m = groupMin(x.t, g); return m > 0 ? `<i class="g${g}" ${live ? `data-g="${id}${g}"` : ''} style="height:${live ? 0 : pct(m / max)}">${live ? '<u></u>' : ''}</i>` : ''; };
      return `<span class="dp-col ${id}"><b>${name}</b><strong data-lm="${id}"></strong><small>of ${D.f0(x.tat)} min</small><span class="dp-tube"><span class="all">${GROUPS.map((_, g) => seg(g)).join('')}</span><span class="now">${GROUPS.map((_, g) => seg(g, true)).join('')}</span></span></span>`; };
    return `<div class="dp-ph"><h2 tabindex="-1">TAT breakdown</h2></div><button class="dp-live" data-pop="phases" aria-haspopup="dialog" aria-label="TAT breakdown. EV ${D.f0(v.ev.tat)} minutes, ICE ${D.f0(v.ice.tat)} minutes. Show all seven phases."><span class="dp-cols">${col('ev', 'EV')}${col('ice', 'ICE')}</span><span class="dp-more">See all 7 phases</span></button>`;
  }
  function live(id, el) { // el = minutes of each phase so far
    const n = panel.querySelector(`[data-lm=${id}]`); if (!n) return; const max = Math.max(v.ev.tat, v.ice.tat), high = panel.querySelector('.dp-tube').clientHeight;
    n.textContent = D.f0(el.reduce((a, b) => a + b, 0)) + ' min';
    GROUPS.forEach((G, g) => { const s = panel.querySelector(`[data-g=${id}${g}]`); if (!s) return; const m = groupMin(el, g); s.style.height = pct(m / max); s.firstChild.textContent = m / max * high > 21 ? `${G[id === 'ev' ? 0 : 1]} ${D.f0(m)}` : ''; });
  }
  function barRow(id, label, t, total, max) {
    return `<div class="dp-bar ${id}"><span class="dp-bl">${label}<b>${D.f0(total)} min</b></span><div class="dp-bt">${PH.map((p, i) => (t[i] > 0 ? `<i class="ph${i}" data-pop="phase" data-b="${id}" data-p="${i}" style="width:${pct(t[i] / max)}" title="${p.label}: ${D.f0(t[i])} min"><s></s><u>${t[i] / max > (innerWidth < 641 ? 0.21 : 0.155) ? p.short + ' ' + D.f0(t[i]) : ''}</u></i>` : '')).join('')}</div></div>`;
  }
  function phasesPop() {
    const max = Math.max(v.ev.tat, v.ice.tat); lastPhase = ''; requestAnimationFrame(() => v && tick());
    return { title: 'TAT breakdown', sub: basis(), body: `<p>${v.trip ? 'Minutes in each phase of this trip. ICE is measured, EV is predicted.' : `Average minutes per trip: ${v.ev.n} EV and ${v.ice.n} ICE trips.`} The outlined phase follows the trucks. Click a phase to see what it means.</p>
      <div class="dp-bars">${barRow('ev', 'EV', v.ev.t, v.ev.tat, max)}${barRow('ice', 'ICE', v.ice.t, v.ice.tat, max)}</div>
      <table class="dp-table"><thead><tr><th>Phase</th><th>EV min</th><th>ICE min</th><th>Difference</th></tr></thead><tbody>${PH.map((p, i) => `<tr data-r="${i}"><th scope="row"><span class="ev"><i class="sw ph${i}"></i></span><span class="ice"><i class="sw ph${i}"></i></span><button data-pop="phase" data-p="${i}">${p.label}</button></th><td data-t="ev">${D.f0(v.ev.t[i])}</td><td data-t="ice">${D.f0(v.ice.t[i])}</td><td>${D.signed(v.ev.t[i] - v.ice.t[i])}</td></tr>`).join('')}
      <tr class="tot"><th scope="row">Total TAT</th><td>${D.f0(v.ev.tat)}</td><td>${D.f0(v.ice.tat)}</td><td>${D.signed(v.gap)}</td></tr></tbody></table>` };
  }
  P.define('phases', phasesPop);

  // ---------------------------------------------------------------- pop-ups: the same figures as above, one level deeper
  const pair = (name, note, a, b, max) => `<div class="pop-row"><b>${esc(name)}</b><span>${note}</span>${[['EV', '', a], ['ICE', ' i', b]].map(([l, c, m]) => (m == null ? '' : `<div class="bar${c}"><span>${l}</span><s style="width:${pct(m / (max || 1))}"></s><u>${D.f0(m)} min</u></div>`)).join('')}</div>`;
  const two = (a, sa, b, sb) => `<div class="pop-two"><div class="e"><span>EV</span><b>${a}</b><small>${sa}</small></div><div class="i"><span>ICE</span><b>${b}</b><small>${sb}</small></div></div>`;
  const basis = () => (v.trip ? v.file + (v.from ? ' · ' + v.cor : '') : v.cor + (v.strict ? ' · same-day pairs only' : ''));
  const fact = (l, x) => `<div class="pop-row"><b>${l}</b><span>${x}</span></div>`;
  /* Recorded averages beside one uploaded trip, so a visitor can judge whether the estimate is plausible. */
  function besideRecorded(id) {
    const x = v[id], name = id === 'ev' ? 'EV' : 'ICE', max = Math.max(x.tat, ...all.map((k) => k[id].tat)), row = (n, m, note) => `<div class="pop-row"><b>${esc(n)}</b><span>${note}</span><div class="bar${id === 'ev' ? '' : ' i'}"><span>${name}</span><s style="width:${pct(m / max)}"></s><u>${D.f0(m)} min</u></div></div>`;
    return all.length ? `<h3>Beside recorded averages</h3>${row('This trip', x.tat, D.f0(x.km) + ' km')}${all.map((k) => row(k.cor, k[id].tat, D.f0(k[id].km) + ' km')).join('')}` : '';
  }
  function tripPop(id) {
    const c = v.charging, sp = baseSpecs(), warn = v.warning ? `<p class="rule">${esc(v.warning)}</p>` : '';
    if (id === 'charge') return { title: c.stops ? `Charging: ${D.f0(c.minutes)} min` : 'No charging stop needed', sub: basis(),
      body: `<p>The project’s charging rule compares the energy this trip needs with the battery. The bus leaves at ${Math.round(v.soc.start * 100)}% and never goes below ${Math.round(ctx().soc.min * 100)}%.</p>${fact('Energy needed', D.f0(c.tripEnergyKWh) + ' kWh')}${fact('Range at departure', D.f0(c.rangeKm) + ' km')}${fact('Distance of this trip', D.f0(v.chargeKm) + ' km')}${fact('Charging stops', c.stops)}${fact('Battery on arrival', Math.round(v.soc.end * 100) + '%')}${fact('Bus and charger', `${D.f0(sp.batteryKWh)} kWh, ${D.f0(sp.chargerKW)} kW`)}<p class="note" style="margin-top:14px">Change these under Operating assumptions at the bottom of the page, or try other values in the charging what-if.</p>` };
    if (id === 'ev') return { title: `EV TAT: ${D.hm(v.ev.tat)}`, sub: basis(), body: `${warn}<p>This is a prediction. The model estimates the electric bus’s time in each driving phase from your diesel trip, then adds ${D.f0(c.minutes)} min of charging.</p>${v.medAE == null ? '' : `<p>In tests, half of its predictions were within ${Math.round(v.medAE)} min of the recorded time. That is not a guarantee for one trip.</p>`}${besideRecorded('ev')}` };
    return { title: `ICE TAT: ${D.hm(v.ice.tat)}`, sub: basis(), body: `<p>Measured from ${D.f0(v.points)} GPS points in your file, from the first to the last one used.</p>${besideRecorded('ice')}` };
  }
  P.define('kpi', (el) => {
    const id = el.dataset.id;
    if (v.trip && id !== 'gap') return tripPop(id);
    if (id === 'gap') {
      const g = PH.map((p, i) => [p.label, v.ev.t[i] - v.ice.t[i]]), lo = Math.min(0, ...g.map((x) => x[1])), hi = Math.max(0, ...g.map((x) => x[1])), w = hi - lo || 1, z = -lo / w, top = [...g].sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 2).map((x) => `${x[0].toLowerCase()} (${D.signed(x[1])} min)`).join(' and ');
      return { title: v.winner ? `Why the ${v.winner} is ${Math.abs(Math.round(v.gap))} min faster` : 'EV and ICE take the same time', sub: basis(),
        body: `<p>EV minutes minus ICE minutes in each phase. <b class="ice-t">Right of the line</b>, the EV takes longer. <b class="ev-t">Left</b>, it saves time. The two largest differences are ${top}.</p>`
          + g.map(([l, m]) => `<div class="pop-gap" style="--z:${pct(z)}"><span>${l}</span><div><s class="${m < 0 ? 'm' : ''}" style="left:${pct((Math.min(0, m) - lo) / w)};width:${pct(Math.abs(m) / w)}"></s></div><b>${D.signed(m)} min</b></div>`).join('')
          + `<div class="pop-gap sum"><span>Total</span><span></span><b>${D.signed(v.gap)} min</b></div>` };
    }
    if (id === 'trips') return { title: 'Trips behind these averages', sub: basis(), body: two(v.ev.n, `on ${v.ev.days} days`, v.ice.n, `on ${v.ice.days} days`)
      + v.directions.map((d) => `<div class="pop-row"><b>${esc(d.dir)}</b><span>${d.ev.n} EV · ${d.ice.n} ICE</span></div>`).join('') + `<div class="pop-row"><b>First to last recording</b><span>${v.dates.map((d) => d.split('-').reverse().join('/')).join(' to ')}</span></div><p class="note" style="margin-top:14px">This is a small sample, so one unusual trip can move an average. Trips per day is not in the data.</p>` };
    const x = v[id], ms = x.rows.map((r) => r.tripH * 60), name = id === 'ev' ? 'EV' : 'ICE', max = Math.max(...all.map((c) => c[id].tat)), c = id === 'ev' ? '' : ' i';
    const row = (n, m, note, mx) => `<div class="pop-row"><b>${esc(n)}</b><span>${note}</span><div class="bar${c}"><span>${name}</span><s style="width:${pct(m / mx)}"></s><u>${D.f0(m)} min</u></div></div>`, dirs = v.directions.filter((d) => d[id].n), dm = Math.max(...dirs.map((d) => d[id].tat));
    return { title: `${name} TAT: ${D.hm(x.tat)}`, sub: basis(), body: `<p>Average of ${x.n} recorded ${name} trip${x.n === 1 ? '' : 's'}. The shortest took ${D.hm(Math.min(...ms))}, the longest ${D.hm(Math.max(...ms))}.</p><h3>By direction</h3>${dirs.map((d) => row(d.dir, d[id].tat, d[id].n + (d[id].n === 1 ? ' trip' : ' trips'), dm)).join('')}<h3>Other corridors</h3>${all.filter((k) => k !== v).map((k) => row(k.cor, k[id].tat, D.f0(k[id].km) + ' km', max)).join('')}` };
  });
  function phasePop(i) {
    const p = PH[i], max = Math.max(...all.flatMap((c) => [c.ev.t[i], c.ice.t[i]])), kmh = (x) => (x.t[i] > 0.5 && x.d[i] > 0 ? Math.round(x.d[i] / x.t[i] * 60) + ' km/h' : '–'), share = (x) => Math.round(x.t[i] / x.tat * 100) + '% of its TAT', step = (j) => PH[j] && { label: PH[j].label, open: () => phasePop(j) };
    return { title: p.label, sub: basis(), prev: step(i - 1), next: step(i + 1), body: `<p>${p.what}</p><p class="rule">${p.rule}</p>${two(D.f0(v.ev.t[i]) + ' min', share(v.ev), D.f0(v.ice.t[i]) + ' min', share(v.ice))}${v.trip ? fact('Distance, EV / ICE', `${D.f0(v.ev.d[i])} / ${D.f0(v.ice.d[i])} km`) + (i > 2 ? fact('Average speed, EV / ICE', `${kmh(v.ev)} / ${kmh(v.ice)}`) : '') : ''}${all.length ? `<h3>${v.trip ? 'Recorded averages' : 'On every corridor'}</h3>` : ''}${all.map((c) => pair(c.cor, D.signed(c.ev.t[i] - c.ice.t[i]) + ' min', c.ev.t[i], c.ice.t[i], max)).join('')}<p style="margin-top:16px"><button data-pop="phases">All 7 phases</button></p>` };
  }
  P.define('phase', (el) => phasePop(+el.dataset.p));

  // ---------------------------------------------------------------- charging what-if
  const SL = [['chargerKW', 'Charger power', 'kW', 60, 360, 10], ['batteryKWh', 'Battery capacity', 'kWh', 250, 600, 1], ['kWhPerKm', 'Energy use', 'kWh/km', 0.8, 1.8, 0.05]];
  const specText = (k, u) => (+s.specs[k]).toLocaleString('en-IN', { maximumFractionDigits: 2 }) + ' ' + u;
  function whatIfPop() { // opened from the card at the end of the page (#whatif)
    const b = baseSpecs(); if (!s.specs) s.specs = { ...b };
    return { title: 'Charging what-if', sub: basis(), body: `<p>${v.trip ? 'Predicted' : 'Recorded'} driving, stop and idle time, plus charging time from the project’s own rule. The dashboard itself does not change.</p>
      <div class="dp-wo" aria-live="polite">${whatIfHtml()}</div>
      <div class="dp-sliders">${SL.map(([k, l, u, lo, hi, st]) => `<label><span>${l}<output data-o="${k}">${specText(k, u)}</output></span><input type="range" data-s="${k}" min="${Math.min(lo, b[k])}" max="${Math.max(hi, b[k])}" step="${st}" value="${s.specs[k]}"></label>`).join('')}<button data-wr>Use project values</button></div>` };
  }
  P.define('whatif', () => (v && !host.hidden ? whatIfPop() : null));
  function whatIf(reset) {
    const pop = document.querySelector('.pop[open]'); if (!pop || !pop.querySelector('.dp-wo')) return;
    SL.forEach(([k, , u]) => { pop.querySelector(`[data-o=${k}]`).textContent = specText(k, u); if (reset) pop.querySelector(`[data-s=${k}]`).value = s.specs[k]; });
    pop.querySelector('.dp-wo').innerHTML = whatIfHtml();
  }
  function whatIfHtml() {
    const w = D.whatIf(v, s.specs, rule()), soc = ctx().soc, n = Math.round(w.gap);
    const max = Math.max(w.tat, v.ev.tat, v.ice.tat), bar = (c, l, a, z) => `<div class="dp-bar ${c}"><span class="dp-bl">${l}<b>${D.f0(a + z)} min</b></span><div class="dp-bt">${z > 0 ? `<i class="ph0" style="width:${pct(z / max)}" title="Charging: ${D.f0(z)} min"><u>${z / max > 0.13 ? 'Charging ' + D.f0(z) : z / max > 0.04 ? D.f0(z) : ''}</u></i>` : ''}<i class="ph6" style="width:${pct(a / max)}" title="All other phases: ${D.f0(a)} min"><u>All other phases ${D.f0(a)}</u></i></div></div>`;
    return bar('ev', 'EV what-if', w.rest, w.charging) + bar('ev faded', v.trip ? 'EV predicted' : 'EV recorded', w.rest, v.ev.t[0]) + bar('ice', v.trip ? 'ICE measured' : 'ICE recorded', v.ice.tat - v.ice.t[0], v.ice.t[0])
      + `<p><b>${n === 0 ? 'EV and ICE would match.' : `The EV would be ${Math.abs(n)} min ${n > 0 ? 'slower' : 'faster'} than the ICE.`}</b> ${w.stops ? `The rule needs ${w.stops} charging stop${w.stops > 1 ? 's' : ''}, ${D.f0(w.charging)} min.` : 'The rule needs no charging stop.'}</p><p class="dp-note">SoC limits stay at the project’s fixed values: depart at ${Math.round(soc.start * 100)}%, never below ${Math.round(soc.min * 100)}%, charge to ${Math.round(soc.target * 100)}%.</p>`;
  }

  // ---------------------------------------------------------------- panel and cards
  const badge = (k) => (KIND[k] ? `<em class="${k}">${KIND[k]}</em>` : '');
  function drawPanel() {
    const o = objs.find((x) => x.id === s.sel);
    panel.classList.toggle('open', !!o);
    panel.innerHTML = o ? `<div class="dp-ph ${o.tone}"><button data-back aria-label="Close and go back to the TAT breakdown">Back to TAT</button><h2 tabindex="-1">${o.name}</h2><p><b>${esc(o.head[0])}</b> ${esc(o.head[1])}</p></div>
      <dl>${o.rows.map((r) => `<div class="${r.kind}"><dt>${esc(r.label)}${badge(r.kind)}</dt><dd>${esc(r.value)}</dd></div>`).join('')}</dl>${o.note ? `<p class="dp-note">${esc(o.note)}</p>` : ''}`
      : liveHtml() + (!host.classList.contains('no3d') ? '' : `<ul>${objs.map((x) => `<li><button data-obj="${x.id}"><i class="dot ${x.tone}"></i><span>${x.name}</span><small>${esc(x.head[0])}</small></button></li>`).join('')}</ul>`);
    selCard.hidden = !o || o.id === 'ev' || o.id === 'ice' || !scene;
    if (o) selCard.innerHTML = `<span>${o.name}</span><strong>${esc(o.head[0])}</strong><small>${esc(o.head[1])}</small>`;
    $$('.dp-card.bus').forEach((c) => c.classList.toggle('on', c.dataset.c === s.sel));
    $('.dp-tags').innerHTML = objs.filter((x) => x.id !== 'ev' && x.id !== 'ice').map((x) => `<button data-obj="${x.id}" class="${x.id === s.sel ? 'on' : ''}">${x.name}</button>`).join('');
  }
  function select(id, focusPanel) {
    if (id === s.sel) return; const prev = s.sel; s.sel = id; drawPanel(); P.enter(panel.firstElementChild.nextElementSibling, 8, 320); if (!id) tick(); if (id) { P.enter(panel.firstElementChild, 8, 320); P.animate(selCard, [{ opacity: 0, scale: 0.9 }, { opacity: 1, scale: 1 }], 260); } if (scene) scene.select(id);
    if (focusPanel) { const f = id ? panel.querySelector('h2') : host.querySelector(`[data-obj="${prev}"]`); if (f) f.focus({ preventScroll: true }); }
    wake();
  }
  function drawBusCards() {
    $$('.dp-card.bus').forEach((c) => { const e = c.dataset.c === 'ev';
      c.innerHTML = `<span><button data-obj="${c.dataset.c}">${e ? 'Electric' : 'Diesel'} truck</button><em></em></span><strong></strong><small></small>${e ? `<div class="dp-batt" title="${v.trip ? 'Battery level follows the charging rule. It is not a measurement.' : 'Battery level is schematic. SoC was not measured.'}"><i></i></div>` : ''}`; });
  }

  // ---------------------------------------------------------------- replay
  function drawTracks() {
    const L = (m) => (T.board + m / span * T.trip) / TOTAL;
    for (const id of ['ev', 'ice']) $(`.dp-track.${id}`).innerHTML = `<i class="un" style="left:0;width:${pct(T.board / TOTAL)}" title="Loading: not timed"></i>`
      + tl[id].segs.map((g) => `<i class="ph${g.phase}" style="left:${pct(L(g.t0))};width:${pct(L(g.t1) - L(g.t0))}" title="${PH[g.phase].label}"></i>`).join('')
      + `<i class="un" style="left:${pct((T.board + T.trip) / TOTAL)};width:${pct((T.alight + T.back) / TOTAL)}" title="Unloading, return and refuelling: not timed"></i>`;
  }
  const ease = (x) => x * x * (3 - 2 * x);
  function frame() { // clock -> what each truck is doing
    let c = s.clock, stage = 'board', board = null, alight = null; const out = {}, min = Math.max(0, Math.min(span, (c - T.board) / T.trip * span));
    if (c < T.board) board = c / T.board; else if (c < T.board + T.trip) stage = 'trip'; else if (c < T.board + T.trip + T.alight) { stage = 'alight'; alight = (c - T.board - T.trip) / T.alight; } else stage = 'back';
    const back = stage === 'back' ? (c - T.board - T.trip - T.alight) / T.back : 0;
    for (const id of ['ev', 'ice']) {
      const a = D.at(tl[id], min), o = { ...a, u: a.s / 2, min: Math.min(min, tl[id].total), charges: v[id].t[0] > 0 && stage !== 'back', charging: false, fuelling: false };
      o.moving = stage === 'trip' && !a.done && a.place == null; o.running = o.moving || (stage === 'trip' && a.phase === 2); o.charging = id === 'ev' && stage === 'trip' && a.phase === 0;
      if (stage === 'board') o.text = 'Loading (not timed)'; else if (stage === 'alight') o.text = 'Unloading (not timed)';
      else if (stage === 'trip') o.text = a.done ? 'Arrived' : PH[a.phase].label.replace('Charging / refuelling', id === 'ev' ? 'Charging' : 'Refuelling');
      else { const F = scene ? scene.FUEL_U : 0.8; o.moving = true; o.running = true; o.text = 'Returning (not timed)';
        if (id === 'ev') o.u = 0.5 + 0.5 * ease(Math.min(1, back / 0.62)); else if (back < 0.42) o.u = 0.5 + (F - 0.5) * ease(back / 0.42); else if (back < 0.68) { o.u = F; o.fuelling = true; o.moving = o.running = false; o.text = 'Refuelling (illustrative)'; } else o.u = F + (1 - F) * ease((back - 0.68) / 0.32);
        if (o.u >= 0.9999) { o.u = 1; o.moving = o.running = false; o.text = 'At the depot'; } }
      out[id] = o;
    }
    return { ...out, stage, board, alight, min };
  }
  function battery(o) { // schematic: 90 → 20 → 80 % from the charging rule's fixed SoC limits
    if (v.trip) return Math.max(0, D.socAt(v, o.s, o.charging ? o.p : null));
    const soc = rule()(1, baseSpecs()).soc, hub = D.HUB_AT; if (!v.ev.t[0]) return soc.start - (soc.start - soc.min) * 0.6 * o.s;
    if (o.charging) return soc.min + (soc.target - soc.min) * o.p; return o.s < hub ? soc.start - (soc.start - soc.min) * o.s / hub : soc.target - (soc.target - soc.min) * 0.8 * (o.s - hub) / (1 - hub);
  }
  let cur = null;
  function tick() {
    if (!v) return; const f = cur = frame();
    if (scene) scene.setState(f);
    if (document.activeElement !== range || s.playing) range.value = Math.round(s.clock / TOTAL * 1000);
    range.setAttribute('aria-valuetext', `EV ${f.ev.text}, ICE ${f.ice.text}`);
    $('.dp-clock').innerHTML = f.stage === 'trip' ? `<b>${D.hm(f.min)}</b> since departure` : `<b>${f.stage === 'board' ? 'Loading' : f.stage === 'alight' ? 'Unloading' : 'Return to depot'}</b> TAT clock stopped`;
    for (const id of ['ev', 'ice']) {
      const o = f[id], c = $(`.dp-card.bus.${id}`), q = (x) => c.querySelector(x);
      q('strong').textContent = D.hm(f.stage === 'board' ? 0 : o.min); q('small').textContent = o.text;
      const first = v.winner && v.winner.toLowerCase() === id && f.stage !== 'board' && o.done; q('em').textContent = first ? 'First' : ''; q('em').hidden = !first;
      if (id === 'ev') { q('.dp-batt i').style.width = pct(battery(o)); q('.dp-batt').classList.toggle('chg', o.charging); }
      const el = D.elapsed(tl[id], f.stage === 'board' ? 0 : o.min);
      live(id, el);
      document.querySelectorAll(`.pop[open] i[data-b=${id}]`).forEach((b) => { const p = +b.dataset.p; b.firstChild.style.width = pct(v[id].t[p] ? Math.min(1, el[p] / v[id].t[p]) : 0); });
    }
    const act = (id) => (f.stage === 'trip' ? f[id].phase : -1), key = act('ev') + '/' + act('ice');
    if (key !== lastPhase) { lastPhase = key;
      document.querySelectorAll('.pop[open] i[data-b]').forEach((b) => b.classList.toggle('on', +b.dataset.p === act(b.dataset.b)));
      document.querySelectorAll('.pop[open] .dp-table td[data-t]').forEach((d) => d.classList.toggle('on', +d.parentNode.dataset.r === act(d.dataset.t))); }
  }
  // The pill behind the chosen option slides to it.
  function thumbs() { $$('.dp-seg').forEach((g) => { const b = g.querySelector('[aria-pressed=true]'); if (b) { g.style.setProperty('--x', b.offsetLeft + 'px'); g.style.setProperty('--w', b.offsetWidth + 'px'); } }); }
  function drawPlay() { const b = $('.dp-pp'); b.textContent = s.playing ? 'Pause' : 'Play'; b.setAttribute('aria-pressed', s.playing); $$('[data-speed]').forEach((x) => x.setAttribute('aria-pressed', +x.dataset.speed === s.speed)); thumbs(); }
  function setMode(m) { s.mode = m; host.dataset.mode = m; $$('[data-mode]').forEach((b) => b.setAttribute('aria-pressed', b.dataset.mode === m)); thumbs(); if (scene) scene.setMode(m); wake(); }

  // ---------------------------------------------------------------- overlay: tags, cards, dotted connectors
  let tipAt = null;
  function overlay() {
    const W = wrapEl.clientWidth, H = wrapEl.clientHeight, box = (el) => [el.offsetLeft, el.offsetTop, el.offsetWidth, el.offsetHeight];
    $$('.dp-tags button').forEach((b) => { const a = scene.anchor(b.dataset.obj), on = a.x > 0 && a.x < W && a.y > 24 && a.y < H; b.style.transform = `translate(${a.x.toFixed(1)}px,${a.y.toFixed(1)}px) translate(-50%,-115%)`; b.style.visibility = on && b.dataset.obj !== s.sel ? '' : 'hidden'; });
    const link = (n, el, a) => { const p = $(`[data-l=${n}]`); if (!el || el.hidden || !el.offsetWidth || a.x < 0 || a.x > W || a.y < 0 || a.y > H) return p.setAttribute('d', 'M0 0'); const [x, y, w, h] = box(el), sx = Math.max(x + 16, Math.min(x + w - 16, a.x)), below = a.y > y + h; p.setAttribute('d', below ? `M${sx} ${y + h} L${sx} ${(y + h + a.y) / 2} L${a.x} ${a.y}` : `M${a.x < x ? x : x + w} ${y + h / 2} L${a.x} ${a.y}`); };
    for (const id of ['ev', 'ice']) link(id, $(`.dp-card.bus.${id}`), scene.anchor(id));
    if (!selCard.hidden) { const a = scene.anchor(s.sel), w = selCard.offsetWidth, h = selCard.offsetHeight, x = Math.max(12, Math.min(W - w - 12, a.x + 34)), y = Math.max(12, Math.min(H - h - 52, a.y - h - 54)); selCard.style.left = x + 'px'; selCard.style.top = y + 'px'; link('sel', selCard, a); } else $('[data-l=sel]').setAttribute('d', 'M0 0');
    if (tipAt) { tip.style.left = Math.min(W - tip.offsetWidth - 8, tipAt.x + 14) + 'px'; tip.style.top = Math.max(8, tipAt.y - 46) + 'px'; }
  }

  // ---------------------------------------------------------------- loop: only runs while on screen, only draws when something moves
  let raf = 0, last = 0, visible = true, awake = 0;
  const wake = () => { awake = performance.now() + 1600; if (!raf && visible) { last = performance.now(); raf = requestAnimationFrame(loopFn); } };
  function loopFn(now) {
    raf = 0; if (!visible || document.hidden) return; const dt = Math.min(0.05, (now - last) / 1000); last = now;
    if (s.playing) { s.clock = (s.clock + dt * s.speed) % TOTAL; tick(); }
    if (scene && (scene.render(dt, now / 1000) || s.playing || now < awake)) { awake = Math.max(awake, now + 300); overlay(); }
    if (s.playing || now < awake || (scene && s.sel)) raf = requestAnimationFrame(loopFn);
  }
  const io = new IntersectionObserver((e) => { visible = e[0].isIntersecting; wake(); }); io.observe($('.dp-stage'));

  // ---------------------------------------------------------------- events
  host.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return; const d = b.dataset;
    if (d.mode) setMode(d.mode);
    else if (d.cor) { s.cor = d.cor; recompute(); wake(); window.dispatchEvent(new CustomEvent('tat-corridor', { detail: d.cor })); }
    else if (d.trip) s.est.pick(+d.trip);
    else if (d.obj) select(d.obj, true);
    else if ('back' in d) select(null, true);
    else if (d.speed) { s.speed = +d.speed; drawPlay(); }
    else if (d.z && scene) { scene.zoom(+d.z); wake(); }
    else if ('reset' in d) { select(null); if (scene) scene.reset(); wake(); }
    else if (b.classList.contains('dp-pp')) { s.playing = !s.playing; drawPlay(); wake(); }
  });
  host.addEventListener('input', (e) => {
    if (e.target === range) { s.playing = false; s.clock = Math.min(TOTAL - 1e-3, range.value / 1000 * TOTAL); drawPlay(); tick(); wake(); }
  });
  // The what-if sliders live in the shared pop-up, outside this section.
  const onSlide = (e) => { const k = e.target.dataset && e.target.dataset.s; if (k && s.specs && e.target.closest('.pop')) { s.specs[k] = +e.target.value; whatIf(); } };
  const onReset = (e) => { if (e.target.closest('.pop [data-wr]')) { s.specs = { ...baseSpecs() }; whatIf(true); } };
  document.addEventListener('input', onSlide); document.addEventListener('click', onReset);
  for (const [n, on] of [['focusin', 1], ['focusout', 0], ['pointerover', 1], ['pointerout', 0]]) host.addEventListener(n, (e) => { const b = e.target.closest('[data-obj]'); if (b && scene) { scene.hover(on ? b.dataset.obj : null); wake(); } });
  const onKey = (e) => { if (e.key === 'Escape' && s.sel && !P.isOpen) select(null, panel.contains(document.activeElement)); };
  const onView = (e) => { const d = e.detail, same = d.trips === s.trips && d.strict === s.strict && (d.cor === 'All' || d.cor === s.cor); if (same) return; s.trips = d.trips; s.strict = d.strict; if (d.cor !== 'All') s.cor = d.cor; recompute(); wake(); };
  const onScenario = () => { s.specs = null; if (!s.est) recompute(); }; // uploaded trips are estimated again and arrive as a new event
  const onEstimate = (e) => {
    const old = s.est, was = chosen(); s.est = e.detail; const now = chosen(); s.trips = window.TAT_TRIPS || s.trips;
    if (!now) { s.sel = null; if (scene) scene.select(null); host.hidden = true; return; }
    if (!was || was.r !== now.r) s.specs = null;
    if (!was || was.id !== now.id) { s.clock = 0; s.playing = !calm; }
    recompute(); drawPlay(); wake(); if (s.est.items.length > old.items.length) reveal();
  };
  function reveal() { if (!host.hidden) requestAnimationFrame(() => host.scrollIntoView({ block: 'start', behavior: calm ? 'auto' : 'smooth' })); }
  if (s.est) window.addEventListener('tat-estimate', onEstimate);
  window.addEventListener('keydown', onKey); window.addEventListener('tat-view', onView); window.addEventListener('tat-scenario-change', onScenario); document.addEventListener('visibilitychange', wake);
  canvas.addEventListener('pointermove', wake); canvas.addEventListener('pointerdown', wake); const ro = new ResizeObserver(() => { thumbs(); wake(); }); ro.observe(wrapEl);

  drawPlay(); recompute(); setMode('both'); wake(); if (s.est) reveal();
  let gone = false;
  import(new URL(host.dataset.scene, document.baseURI)).then((m) => {
    if (gone) return;
    scene = m.createDepot(canvas, { hubAt: D.HUB_AT, restAt: D.REST_AT, reducedMotion: calm, onSelect: (id) => select(id),
      onHover: (id, x, y) => { tipAt = id ? { x, y } : null; tip.hidden = !id; if (id) { const o = objs.find((q) => q.id === id); tip.innerHTML = `<b>${o.name}</b> ${esc(o.head[0])}`; } wake(); } });
    host.classList.add('ready'); scene.setMode(s.mode); if (s.sel) scene.select(s.sel); drawPanel(); tick(); wake();
  }).catch((e) => { $('.dp-fail').hidden = false; host.classList.add('no3d'); drawPanel(); tick(); console.warn('3D view unavailable:', e.message); });

  function destroy() {
    gone = true; cancelAnimationFrame(raf); visible = false; io.disconnect(); ro.disconnect(); if (scene) scene.dispose(); scene = null;
    document.removeEventListener('input', onSlide); document.removeEventListener('click', onReset); window.removeEventListener('keydown', onKey); window.removeEventListener('tat-view', onView); window.removeEventListener('tat-scenario-change', onScenario); window.removeEventListener('tat-estimate', onEstimate); document.removeEventListener('visibilitychange', wake); host.replaceChildren();
  }
  window.addEventListener('pagehide', (e) => { if (!e.persisted) destroy(); });
  window.TATDepot = { destroy, seek(sec) { s.playing = false; s.clock = sec; drawPlay(); tick(); wake(); }, get scene() { return scene; }, get frame() { return cur; }, state: s };
}
})();
