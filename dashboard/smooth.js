/* Shared by every page: theme on first paint, page menu guide, pop-ups and gentle motion.
 * TATPop.define(id, fn) registers a pop-up; any element with data-pop="id" opens it.
 * fn(element) returns { title, sub, body, prev, next }. Text built from data must go through TATPop.esc. */
(function () {
  'use strict';
  try { const t = localStorage.getItem('tatDash.theme.v2') || 'light'; if (t === 'auto') document.documentElement.removeAttribute('data-theme'); else document.documentElement.dataset.theme = t; } catch (_) { /* storage blocked: keep the page default */ }
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches, EASE = 'cubic-bezier(.22,.8,.24,1)';
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const animate = (el, frames, ms) => (calm || !el || !el.animate ? null : el.animate(frames, { duration: ms || 450, easing: EASE }));
  const enter = (el, y = 14, ms) => animate(el, [{ opacity: 0, translate: `0 ${y}px` }, { opacity: 1, translate: '0 0' }], ms);

  // ---------------------------------------------------------------- pop-ups
  const defs = {}; let dlg = null, spec = null;
  const hold = (e) => { const b = e.target.closest && e.target.closest('.pop-b'); if (!b || b.scrollHeight <= b.clientHeight) e.preventDefault(); };
  function build() {
    dlg = document.createElement('dialog'); dlg.className = 'pop'; dlg.setAttribute('aria-labelledby', 'pop-title');
    dlg.innerHTML = '<div class="pop-h"><div><h2 id="pop-title" tabindex="-1"></h2><p></p></div><button class="pop-x" data-pop-close aria-label="Close">×</button></div><div class="pop-b"></div><div class="pop-f"></div>';
    document.body.append(dlg);
    let downOutside = false; // a drag that starts inside and ends outside must not close it
    dlg.addEventListener('pointerdown', (e) => { downOutside = e.target === dlg; });
    dlg.addEventListener('click', (e) => {
      if ((e.target === dlg && downOutside) || e.target.closest('[data-pop-close]')) return dlg.close();
      const step = e.target.closest('[data-step]'); if (step) show(spec[step.dataset.step].open, step.dataset.step);
      const go = e.target.closest('[data-go]'); if (go) { dlg.close(); reveal(go.dataset.go); }
    });
    // The page behind stays put without hiding its scrollbar, which would shift the layout.
    dlg.addEventListener('close', () => ['wheel', 'touchmove'].forEach((n) => window.removeEventListener(n, hold)));
    dlg.addEventListener('keydown', (e) => { const k = { ArrowLeft: 'prev', ArrowRight: 'next' }[e.key]; if (k && spec[k]) { e.preventDefault(); show(spec[k].open, k); } });
  }
  function show(make, step) {
    const next = typeof make === 'function' ? make() : make; if (!next) return;
    if (!dlg) build(); spec = next;
    dlg.querySelector('h2').textContent = spec.title;
    const sub = dlg.querySelector('.pop-h p'); sub.textContent = spec.sub || ''; sub.hidden = !spec.sub;
    const body = dlg.querySelector('.pop-b'), foot = dlg.querySelector('.pop-f'); body.innerHTML = spec.body; body.scrollTop = 0;
    foot.hidden = !(spec.prev || spec.next); foot.style.display = foot.hidden ? 'none' : '';
    foot.innerHTML = ['prev', 'next'].map((k) => (spec[k] ? `<button data-step="${k}">${k === 'prev' ? '← ' : ''}${esc(spec[k].label)}${k === 'next' ? ' →' : ''}</button>` : '<span></span>')).join('');
    if (!dlg.open) { ['wheel', 'touchmove'].forEach((n) => window.addEventListener(n, hold, { passive: false })); dlg.showModal(); dlg.querySelector('h2').focus({ preventScroll: true }); }
    else { animate(body, [{ opacity: 0, translate: (step === 'prev' ? -16 : 16) + 'px 0' }, { opacity: 1, translate: '0 0' }], 280); (foot.querySelector(`[data-step=${step}]`) || dlg.querySelector('h2')).focus({ preventScroll: true }); }
    body.querySelectorAll('.bar s').forEach((s) => animate(s, [{ transform: 'scaleX(0)' }, { transform: 'none' }], 600));
  }
  function reveal(selector) {
    const el = selector.split('|').map((x) => document.querySelector(x)).find((x) => x && x.offsetParent); if (!el) return; // first one on screen
    const box = el.closest('details'); if (box) box.open = true;
    el.scrollIntoView({ block: 'start', behavior: calm ? 'auto' : 'smooth' });
    animate(el, [{ outline: '3px solid #ff7a1a', outlineOffset: '4px' }, { outline: '3px solid #ff7a1a00', outlineOffset: '10px' }], 1800);
  }
  document.addEventListener('click', (e) => { const b = e.target.closest('[data-pop]'); if (b && defs[b.dataset.pop]) { e.preventDefault(); show(() => defs[b.dataset.pop](b)); } });

  // ---------------------------------------------------------------- shared explanations
  const TAT = '<p>In this project, turnaround time (TAT) is the <b>whole one-way trip</b>, from departure to arrival. It is not the time a vehicle waits at the depot.</p><p class="rule">TAT = charging or refuelling + stop + idle + inching + acceleration + deceleration + cruise</p><p>Loading, boarding, unloading and the return trip are not part of it.</p>';
  defs.tat = () => ({ title: 'What TAT means here', body: TAT });
  defs.model = () => ({ title: 'The model behind the estimate', sub: window.TAT ? window.TAT.MODEL_INFO.model : '', body: '<p>The model learns from recorded pairs: one electric trip matched with one diesel trip on the same route. From your diesel trip it predicts how long an electric bus would take.</p><p>The <b>median absolute error</b> is the middle miss: half of the test predictions were closer than this, half were further away. It is not a guarantee for one trip.</p><p><b>Retraining needed</b> means the training data has changed since the model was trained.</p><p><a href="checks.html">See the full accuracy checks</a></p>' });

  // Guide: what each page can do. The button is added to the page menu.
  const GUIDES = {
    energy: ['Recorded trips', [['Pick a corridor', 'Compare electric and diesel on one route.', '.dp-cors'], ['Explore the 3D depot', 'Click a truck, the charging station or any building.', '.dp-stage'], ['Follow the TAT breakdown', 'The columns fill as the trucks move. Click them for all 7 phases.', '#dp-breakdown'], ['Compare every direction', 'Average times and energy for each corridor.', '#recorded'], ['See energy and cost', 'Energy per km, cost and every recorded trip.', '#dc-root main'], ['Try another charger', 'A small what-if at the end of the page.', '#whatif']]],
    estimator: ['Trip dashboard', [['Estimate a trip', 'Upload a diesel GPS file, or try the sample trip.', '#estimate'], ['Watch the two trucks', 'After an estimate, replay your trip in the 3D depot.', '#depot|#estimate'], ['Follow the TAT breakdown', 'The columns fill as the trucks move. Click them for all 7 phases.', '#dp-breakdown|#estimate'], ['Try another charger', 'A small what-if at the end of the page, after an estimate.', '#whatif|#estimate'], ['Set your assumptions', 'Passenger load, battery, charger power and prices, at the bottom of the page.', '#scenario-panel summary']]],
    month: ['Trips to Rupees', [['Choose a trip', 'Your own trip, a recorded route or the example truck.', '#mo-source'], ['Describe your month', 'Working hours, time between trips and your rate.', '#mo-inputs'], ['Follow the five numbers', 'Clock, Count, Compare, Cash and Charge.', '#mo-chain'], ['See one working day', 'Trips and waits, drawn to scale.', '#mo-day'], ['Find what helps', 'Try a longer wait or a stronger charger.', '#mo-help|#mo-inputs']]],
    checks: ['Model health', [['How accurate is it?', 'Error of each estimating method.', '#benchChart'], ['Where does the gap come from?', 'Charging, dwell or driving, by route.', '#gap'], ['What needs attention?', 'Data and method checks, most serious first.', '#qc'], ['Open a trip pair', 'Click a row to compare its two buses.', '#pairs']]],
  };
  const page = (location.pathname.split('/').pop() || '').replace('.html', '');
  defs.guide = () => { const [name, list] = GUIDES[page]; return { title: 'What you can do here', sub: name, body: `<ul class="pop-list">${list.map(([t, d, sel]) => `<li><button data-go="${esc(sel)}">${t}<small>${d}</small></button></li>`).join('')}</ul>` }; };

  // ---------------------------------------------------------------- motion
  const seen = new WeakSet(), CARDS = '.dp-kpi,.dp-stage,.dp-play,.scenario-panel,main section,main>div:not(#depot),.viz-root .card,a.card';
  const io = 'IntersectionObserver' in window && !calm ? new IntersectionObserver((list) => {
    let n = 0; list.forEach((x) => { if (!x.isIntersecting) return; io.unobserve(x.target); const a = animate(x.target, [{ opacity: 0, translate: '0 34px', scale: 0.985 }, { opacity: 1, translate: '0 0', scale: 1 }], 750); grow(x.target); if (a) { a.effect.updateTiming({ delay: Math.min(n++, 5) * 45, fill: 'backwards' }); } });
  }) : null;
  /* Bars grow from the left the first time their card is reached. */
  const grow = (card) => card.querySelectorAll('.route-bar i,.duration-track i,.mo-v i').forEach((b, i) => { const a = animate(b, [{ transform: 'scaleX(0)' }, { transform: 'none' }], 900); if (a) { b.style.transformOrigin = 'left'; a.effect.updateTiming({ delay: 150 + Math.min(i, 14) * 45, fill: 'backwards' }); } });
  const scan = (root) => { if (io) root.querySelectorAll(CARDS).forEach((el) => { if (!seen.has(el) && !(el.parentElement && el.parentElement.closest('main section'))) { seen.add(el); io.observe(el); } }); };
  /* Run a redraw as a cross-fade where the browser can. */
  const swap = (fn) => { if (calm || !document.startViewTransition) fn(); else document.startViewTransition(fn); };

  /* Scroll graphics: a small electric truck drives along the menu line, and a ring around "back to top" fills up.
   * They only follow the scroll position; the browser's own scrolling is left alone. */
  function scrollGraphics(nav) {
    const road = document.createElement('span'); road.className = 'road'; road.setAttribute('aria-hidden', 'true');
    road.innerHTML = '<i></i><svg viewBox="0 0 34 16" width="34" height="16"><rect x="1" y="1" width="20" height="11" rx="2"/><path d="M22 4h6l4 4v4H22z"/><path class="w" d="M12.5 2.5 8 7.2h2.8L9.6 10.8 14 6h-2.8z"/><circle cx="7" cy="13" r="2.6"/><circle cx="27" cy="13" r="2.6"/></svg>';
    if (nav) nav.append(road);
    const top = document.createElement('button'); top.className = 'to-top'; top.setAttribute('aria-label', 'Back to top'); top.tabIndex = -1;
    top.innerHTML = '<svg viewBox="0 0 44 44" aria-hidden="true"><circle cx="22" cy="22" r="20"/><circle class="p" cx="22" cy="22" r="20" pathLength="1"/><path d="M22 30V15m-6 6 6-6 6 6"/></svg>';
    top.addEventListener('click', () => window.scrollTo({ top: 0, behavior: calm ? 'auto' : 'smooth' })); document.body.append(top);
    let at = 0, raf = 0;
    const goal = () => { const max = document.documentElement.scrollHeight - innerHeight; return max > 40 ? Math.min(1, Math.max(0, scrollY / max)) : 0; };
    const draw = () => {
      raf = 0; const to = goal(), on = scrollY > innerHeight * 1.2; at = calm || Math.abs(to - at) < 0.0008 ? to : at + (to - at) * 0.18;
      [road, top].forEach((el) => el.style.setProperty('--p', at.toFixed(4))); if (top.classList.toggle('on', on)) top.removeAttribute('tabindex'); else top.tabIndex = -1;
      if (at !== to) raf = requestAnimationFrame(draw);
    };
    const wake = () => { if (!raf) raf = requestAnimationFrame(draw); };
    addEventListener('scroll', wake, { passive: true }); addEventListener('resize', wake); if ('ResizeObserver' in window) new ResizeObserver(wake).observe(document.body); wake();
  }

  document.addEventListener('DOMContentLoaded', () => {
    const nav = document.querySelector('nav[aria-label="Dashboard pages"]');
    if (nav && GUIDES[page]) { const b = document.createElement('button'); b.className = 'guide-btn'; b.dataset.pop = 'guide'; b.textContent = 'Guide'; nav.append(b); }
    scrollGraphics(nav);
    scan(document);
    let due = false; // cards that mount later, e.g. when a tab opens
    const watch = () => { const root = document.getElementById('dc-root'); if (!root) return false; scan(root); new MutationObserver(() => { if (!due) { due = true; requestAnimationFrame(() => { due = false; scan(root); }); } }).observe(root, { childList: true, subtree: true }); return true; };
    if (io && !watch()) { const wait = new MutationObserver(() => { if (watch()) wait.disconnect(); }); wait.observe(document.body, { childList: true }); } // support.js adds #dc-root a moment later
  });
  window.TATPop = { define: (id, fn) => { defs[id] = fn; }, open: show, get isOpen() { return !!(dlg && dlg.open); }, esc, enter, animate, swap };
})();
