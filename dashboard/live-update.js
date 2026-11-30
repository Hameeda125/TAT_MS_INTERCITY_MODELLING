/* Detect completed deployments, including model-only retraining updates. */
(() => {
  let version = null;
  let busy = false;
  let uploaded = false;
  document.addEventListener('change', e => { if (e.target.type === 'file') uploaded = true; }, true);
  document.addEventListener('drop', e => { if (e.dataTransfer?.files.length) uploaded = true; }, true);
  async function check() {
    if (busy || document.hidden) return;
    busy = true;
    try {
      const response = await fetch('version.json?t=' + Date.now(), {cache: 'no-store'});
      if (!response.ok) return;
      const next = (await response.json()).version;
      if (!version) { version = next; return; }
      if (!next || next === version) return;
      if (!uploaded && !location.pathname.endsWith('estimator.html')) {
        const url = new URL(location.href);
        url.searchParams.set('v', next.slice(0, 12));
        location.replace(url);
      } else if (!document.getElementById('tat-update')) {
        const bar = document.createElement('div');
        bar.id = 'tat-update'; bar.setAttribute('role', 'status');
        bar.style.cssText = 'position:fixed;bottom:16px;left:16px;right:16px;z-index:99999;padding:16px;background:#173d2c;color:white;border-radius:12px;font:16px system-ui;box-shadow:0 4px 24px #0004';
        bar.append('A new model or dataset is ready. Reload to use it (uploaded trips will need to be selected again). ');
        const button = document.createElement('button'); button.textContent = 'Load latest version';
        button.style.cssText = 'padding:8px 12px;margin-left:12px;cursor:pointer';
        button.onclick = () => { const url = new URL(location.href); url.searchParams.set('v', next.slice(0, 12)); location.replace(url); };
        bar.append(button); document.body.append(bar);
      }
    } catch (_) { /* Keep the last usable snapshot when offline. */ }
    finally { busy = false; }
  }
  check(); setInterval(check, 60000);
  document.addEventListener('visibilitychange', check);
})();
