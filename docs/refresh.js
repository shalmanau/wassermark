// Display published measurements when they change. Leave the demo state alone.
(() => {
  let pending = false;
  async function check() {
    if (pending || document.hidden || !/^https?:$/.test(location.protocol)) return;
    pending = true;
    try {
      const r = await fetch("./index.html", {cache: "no-store"});
      if (!r.ok) return;
      const doc = new DOMParser().parseFromString(await r.text(), "text/html");
      const next = doc.querySelector("main");
      const now = document.querySelector("main");
      if (next && next.querySelector("h1")?.textContent === "Wassermark"
          && now.querySelector("small")?.textContent !== next.querySelector("small")?.textContent) {
        const open = Array.from(now.querySelectorAll("details[open] summary"), s => s.textContent);
        next.querySelectorAll("details").forEach(d => {
          if (open.includes(d.querySelector("summary")?.textContent)) d.open = true;
        });
        now.replaceWith(next);
        document.dispatchEvent(new Event("journal-updated"));
      }
    } catch { /* The last good snapshot remains readable offline. */ }
    finally { pending = false; }
  }
  setInterval(check, 45000);
  document.addEventListener("visibilitychange", check);
})();
