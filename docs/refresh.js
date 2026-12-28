/* Replace only a changed dashboard, never a draft or an active demonstration. */
(() => {
  if (!document.querySelector('.sheet .state')) return;
  let pending = false;
  async function check() {
    if (pending || document.hidden || !/^https?:$/.test(location.protocol)) return;
    pending = true;
    try {
      const r = await fetch(location.pathname, {cache: 'no-store'});
      if (!r.ok) return;
      const doc = new DOMParser().parseFromString(await r.text(), 'text/html');
      const next = doc.querySelector('.sheet'), now = document.querySelector('.sheet');
      if (next && now && next.innerHTML !== now.innerHTML) {
        const open = Array.from(now.querySelectorAll('details[open] summary'), s => s.textContent);
        next.querySelectorAll('details').forEach(d => {
          if (open.includes(d.querySelector('summary')?.textContent)) d.open = true;
        });
        now.replaceWith(next);
      }
    } catch { /* The last good snapshot remains readable offline. */ }
    finally { pending = false; }
  }
  setInterval(check, 45000);
  document.addEventListener('visibilitychange', check);
})();
