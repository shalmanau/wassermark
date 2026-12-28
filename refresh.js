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
          && now.innerHTML !== next.innerHTML) now.replaceWith(next);
    } catch { /* The last good snapshot remains readable offline. */ }
    finally { pending = false; }
  }
  setInterval(check, 45000);
  document.addEventListener("visibilitychange", check);
})();
