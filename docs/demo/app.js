(() => {
  "use strict";
  const get = id => document.getElementById(id);
  const markButtons = document.querySelectorAll("[data-mark]");
  const variantButtons = document.querySelectorAll("[data-variant]");
  const labels = ["EN", "RU", "BE", "EN ≈"];
  const descriptions = ["Английский", "Русский", "Белорусский", "Английский пересказ"];
  const history = [];
  let data, orders, state, dragged = null;

  function error(message) {
    get("error").textContent = message;
    get("error").hidden = false;
  }

  function initial() {
    return {
      items: [...orders.h8], variants: data.cards.map(() => 0), random: data.seed
    };
  }

  function random() {
    // Reproducible shuffle sequence. Undo and reset restore the RNG state.
    state.random = (Math.imul(state.random, 1664525) + 1013904223) >>> 0;
    return state.random / 4294967296;
  }

  function change(action, focus) {
    history.push({...state, items: [...state.items], variants: [...state.variants]});
    if (history.length > 100) history.shift();
    action();
    render(focus);
  }

  function move(from, to, focus) {
    if (from === to || to < 0 || to >= state.items.length) return;
    change(() => state.items.splice(to, 0, ...state.items.splice(from, 1)), focus);
  }

  function buttons() {
    for (const button of markButtons) {
      button.onclick = () => change(() => {state.items = [...orders[button.dataset.mark]];});
    }
    for (const button of variantButtons) {
      button.onclick = () => change(() => state.variants.fill(data.variants.indexOf(button.dataset.variant)));
    }
    get("drop").onclick = () => change(() => {
      const n = state.items.length;
      const remove = [1, 3, 5].map(x => Math.floor(x * n / 6));
      state.items = state.items.filter((_, i) => !remove.includes(i));
    });
    get("swap").onclick = () => change(() => {
      const a = state.items;
      for (let k = 0; k < 3; k++) {
        const i = Math.floor(k * a.length / 3);
        [a[i], a[i + 1]] = [a[i + 1], a[i]];
      }
    });
    get("mix").onclick = () => change(() => {
      const a = state.items;
      for (let i = a.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        [a[i], a[j]] = [a[j], a[i]];
      }
    });
    get("undo").onclick = () => {
      if (!history.length) return;
      state = history.pop();
      render();
    };
    get("reset").onclick = () => {
      history.length = 0;
      state = initial();
      get("alpha").value = "0.01";
      render();
    };
    get("alpha").onchange = evaluate;
  }

  function element(tag, text, label) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    if (label) {
      node.setAttribute("aria-label", label);
      node.title = label;
    }
    return node;
  }

  function item(id, pos) {
    const li = element("li");
    const variant = state.variants[id];
    const question = element("span", data.cards[id][variant]);
    question.lang = variant === 3 ? "en" : data.variants[variant];
    const tools = element("div");
    tools.className = "tools";
    const suffix = " · вопрос " + (pos + 1);
    const select = element("select", null, "Формулировка" + suffix);
    select.id = "variant-" + id;
    labels.forEach((text, i) => {
      const opt = element("option", text);
      opt.value = i;
      opt.title = descriptions[i];
      select.append(opt);
    });
    select.value = variant;
    select.onchange = () => change(() => {state.variants[id] = +select.value;}, select.id);
    tools.append(select);
    for (const [command, label, title, direction] of [
      ["up", "↑", "Переместить выше", -1], ["down", "↓", "Переместить ниже", 1],
      ["remove", "×", "Удалить", 0]
    ]) {
      const button = element("button", label, title + suffix);
      button.id = command + "-" + id;
      const to = pos + direction;
      button.disabled = direction ? (to < 0 || to >= state.items.length) : state.items.length <= 2;
      if (direction) {
        const fallback = (direction > 0 ? "up-" : "down-") + id;
        const focus = (to === 0 || to === state.items.length - 1) ? fallback : button.id;
        button.onclick = () => move(pos, to, focus);
      } else {
        const next = state.items[pos + 1] ?? state.items[pos - 1];
        button.onclick = () => change(() => state.items.splice(pos, 1), "variant-" + next);
      }
      tools.append(button);
    }
    li.append(question, tools);
    li.draggable = true;
    li.ondragstart = event => {
      dragged = pos;
      event.dataTransfer.effectAllowed = "move";
      event.dataTransfer.setData("text/plain", String(id));
      li.classList.add("dragging");
    };
    li.ondragover = event => {
      if (dragged === null) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = "move";
      li.classList.add("target");
    };
    li.ondragleave = () => li.classList.remove("target");
    li.ondrop = event => {
      if (dragged === null) return;
      event.preventDefault();
      li.classList.remove("target");
      move(dragged, pos);
      dragged = null;
    };
    li.ondragend = () => {
      dragged = null;
      li.classList.remove("dragging");
      for (const row of document.querySelectorAll("li.target")) row.classList.remove("target");
    };
    return li;
  }

  function value(p) {
    return p.toLocaleString("ru-RU", {maximumFractionDigits: 5});
  }

  function setScore(name, lo, hi) {
    const panel = get(name);
    const hit = hi <= Number(get("alpha").value);
    panel.classList.toggle("hit", hit);
    panel.querySelector(".status").textContent = hit ? "Есть сигнал" : "Нет сигнала";
    const p = panel.querySelector(".p");
    if (lo === hi && hi < 1e-4 && hi > 0 && name !== "h5") {
      const [fraction, power] = hi.toExponential(2).split("e");
      p.replaceChildren("p ≈ " + fraction.replace(".", ",") + " × 10", element("sup", power));
    } else {
      p.textContent = lo !== hi ? "p от " + value(lo) + " до " + value(hi)
        : ((name !== "h5" && Math.round(hi * 1e5) / 1e5 !== hi) ? "p ≈ " : "p = ") + value(hi);
    }
  }

  function updateHeatmap(votes, z) {
    const n = votes.length, heat = get("heat");
    heat.style.setProperty("--n", n);
    get("z8").textContent = "z = " + z.toFixed(3).replace(".", ",");
    const cells = [];
    function focus(row, col, jump = false) {
      const current = cells[row*n + col];
      const id = state.items[row];
      const text = data.cards[id][state.variants[id]];
      const value = votes[row][col];
      const sign = value > 0 ? "+" : "";
      get("contribution").textContent = "Вопрос " + (row+1) + " · место " + (col+1) +
        " · " + sign + value.toFixed(3).replace(".", ",");
      get("snippet").textContent = text;
      for (const cell of cells) {
        cell.tabIndex = cell === current ? 0 : -1;
        cell.classList.toggle("picked", cell === current);
      }
      if (jump) current.focus();
    }
    const group = document.createDocumentFragment();
    group.append(element("span", ""));
    for (let j=0; j<n; j++) group.append(element("span", String(j+1)));
    for (let i=0; i<n; i++) {
      group.append(element("span", String(i+1)));
      for (let j=0; j<n; j++) {
        const val = votes[i][j];
        const description = "Вопрос " + (i+1) + ", место " + (j+1) +
          ", вклад " + val.toFixed(3).replace(".", ",") + (i===j ? ", учитывается" : "");
        const cell = element("button", null, description);
        cell.style.backgroundColor = "rgba(" + (val>=0 ? "16,98,174," : "205,93,20,") +
          Math.min(.95,.05+1.25*Math.abs(val)) + ")";
        cell.classList.toggle("diag", i === j);
        cell.onfocus = cell.onclick = () => focus(i,j);
        cell.onkeydown = e => {
          const moves = {ArrowLeft:[0,-1],ArrowRight:[0,1],ArrowUp:[-1,0],ArrowDown:[1,0]};
          const shift = moves[e.key];
          if (!shift) return;
          e.preventDefault();
          const clip = x => Math.max(0, Math.min(n-1,x));
          focus(clip(i+shift[0]),clip(j+shift[1]),true);
        };
        cells.push(cell);
        group.append(cell);
      }
    }
    heat.replaceChildren(group);
    focus(0,0);
  }

  function evaluate() {
    get("error").hidden = true;
    const m = state.items.length;
    get("count").textContent = "Вопросов " + m + " из " + data.cards.length;
    const ids = state.items.map(i => data.variants.length * i + state.variants[i]);
    try {
      const result = WM.detect(data, ids);
      setScore("h8", result.p8, result.p8);
      updateHeatmap(result.votes, result.z8);
      setScore("h5", ...result.p5);
      setScore("h1", result.p1, result.p1);
      const nPairs = m * (m - 1) / 2;
      get("pairs").textContent = result.inversions + " из " + nPairs;
      get("evidence").textContent = "log E = " + result.logE.toFixed(3).replace(".", ",");
    } catch (e) {
      for (const name of ["h1", "h5", "h8"]) {
        get(name).classList.remove("hit");
        get(name).querySelector(".status").textContent = "Ошибка расчёта";
        get(name).querySelector(".p").textContent = "";
      }
      get("heat").replaceChildren();
      for (const id of ["contribution","snippet","z8","pairs","evidence"]) get(id).textContent = "";
      error(e.message);
    }
  }

  function render(focus) {
    const ordered = state.items.join(",");
    for (const button of markButtons) {
      const active = ordered === orders[button.dataset.mark].join(",");
      button.setAttribute("aria-pressed", String(active));
    }
    for (const button of variantButtons) {
      const i = data.variants.indexOf(button.dataset.variant);
      button.setAttribute("aria-pressed", String(state.items.every(id => state.variants[id] === i)));
    }
    get("drop").disabled = state.items.length < 5;
    get("swap").disabled = state.items.length < 6;
    get("undo").disabled = !history.length;
    get("items").replaceChildren(...state.items.map(item));
    evaluate();
    if (focus) get(focus)?.focus();
  }

  try {
    data = globalThis.DEMO;
    orders = WM.orders(data);
    state = initial();
    buttons();
    get("demo").hidden = false;
    render();
  } catch (e) {
    error("Не удалось запустить демонстрацию. Проверьте загрузку файлов из папки demo. " + e.message);
  }
})();
