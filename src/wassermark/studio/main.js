'use strict';
const byId = id => document.getElementById(id);
const text = byId('text'), message = byId('message'), statusLine = byId('status');
const write = byId('write'), read = byId('read'), copy = byId('copy'), undo = byId('undo');
const sizeLimit = byId('limit'), bits = byId('bits');
const byteCount = s => new TextEncoder().encode(s).length;
let busy = false, original = null;

function note(line = '', kind = '') {
  statusLine.textContent = line;
  statusLine.dataset.kind = kind;
}
function wordCount(n) {
  const x = n % 10, y = n % 100;
  const unit = y >= 11 && y <= 14 ? 'слов' : x === 1 ? 'слово' : x >= 2 && x <= 4 ? 'слова' : 'слов';
  return String(n) + ' ' + unit;
}
function fit() {
  message.style.height = 'auto';
  message.style.height = Math.min(150, message.scrollHeight + 2) + 'px';
}
function controls() {
  const n = (text.value.match(/[\p{L}\p{N}]+/gu) || []).length;
  byId('words').textContent = n ? wordCount(n) : '';
  const tooBig = Array.from(text.value).length > 30000;
  const data = message.value;
  const single = sizeLimit.value === 'letter';
  const badSingle = single && data !== '' && !/^[a-zA-Zа-яА-ЯёЁ0-9]$/u.test(data);
  const used = byteCount(data) * 8, max = Number(sizeLimit.value) || 768;
  bits.textContent = used || sizeLimit.value !== '0' ? used + ' бит' : '';
  bits.title = 'Размер сообщения в UTF-8';
  bits.dataset.over = String(used > max || badSingle);
  sizeLimit.disabled = busy;
  const invalid = /[\p{C}\p{Z}]/u.test(data.replace(/[ \n]/g, ''));
  const ready = !!data.trim() && used <= max && !invalid && !badSingle;
  text.readOnly = message.readOnly = busy;
  const size = single ? 14 : Math.max(16, 11 + Array.from(data).length * 6);
  const tooShort = n < Math.max(8, Math.floor(size / 2));
  write.disabled = busy || !ready || tooShort || tooBig;
  read.disabled = busy || !n || tooBig;
  copy.hidden = !n;
  copy.disabled = undo.disabled = busy;
  undo.hidden = original === null;
  text.setAttribute('aria-invalid', String(tooBig));
  message.setAttribute('aria-invalid', String(used > max || invalid || badSingle));
  fit();
  if (tooBig) return 'Текст слишком длинный. Оставьте до 30 000 знаков.';
  if (badSingle) return 'Введите одну русскую или латинскую букву либо цифру. Чтобы записать больше, выберите другой размер.';
  if (used > 768) return 'Сообщение слишком длинное. Максимум 768 бит (96 байт) в UTF-8.';
  if (used > max) return 'В сообщении ' + used + ' бит, лимит — ' + max + '. Сократите сообщение или увеличьте лимит.';
  if (invalid) return 'Уберите управляющие символы или нестандартные пробелы из сообщения.';
  if (text.value.trim() && !n) return 'Вставьте текст со словами.';
  if (n && tooShort) return 'Для записи слишком мало слов. Добавьте связный текст.';
  if (!n && data.trim()) return 'Сначала вставьте текст, в котором нужно спрятать сообщение.';
  return '';
}
async function request(path, data, signal) {
  const reply = await fetch('/api/' + path, {
    method: 'POST', headers: {'Content-Type': 'application/json', 'X-Wassermark': '1'},
    body: JSON.stringify(data), cache: 'no-store', signal
  });
  const result = await reply.json();
  if (!reply.ok) throw new Error(result.detail || 'Запрос не выполнен.');
  return result;
}
function changed(event) {
  if (event?.target === text) {
    original = null;
    undo.dataset.back = 'false';
    undo.title = 'Вернуть исходный текст';
    undo.setAttribute('aria-label',undo.title);
  }
  const reason = controls();
  note(reason, reason ? 'bad' : '');
  if (!reason && sizeLimit.value === 'letter') {
    note('Если места мало, для одного знака допустима менее строгая проверка. Возможно случайное совпадение.', 'caution');
    return;
  }
  if (!reason && text.value.trim() && message.value.trim()) {
    const n = (text.value.match(/[\p{L}\p{N}]+/gu) || []).length;
    if (n < 4 * (11 + Array.from(message.value).length * 6)) {
      note('Текст короткий. Для сообщения может не хватить места.');
    }
  }
}
async function act(writing) {
  if (busy || (writing ? write.disabled : read.disabled)) return;
  busy = true;
  controls();
  note(writing ? 'Подбираю формулировки и проверяю чтение…' : 'Ищу сообщение…', 'busy');
  const controller = new AbortController();
  const limit = setTimeout(() => controller.abort(), writing ? 165000 : 15000);
  try {
    const data = {text: text.value};
    if (writing) {
      data.message = message.value;
      if (sizeLimit.value === 'letter') data.short = true;
      else if (Number(sizeLimit.value)) data.max_bits = Number(sizeLimit.value);
    }
    const result = await request(writing ? 'hide' : 'reveal', data, controller.signal);
    if (writing && result.ok) {
      original = text.value;
      text.value = result.text;
      text.scrollTop = 0;
      message.value = '';
      undo.dataset.back = 'false';
      undo.title = 'Вернуть исходный текст';
      undo.setAttribute('aria-label',undo.title);
    }
    if (!writing && result.ok) {
      message.value = result.message;
      if (sizeLimit.value === 'letter') {
        if (!/^[a-zA-Zа-яА-ЯёЁ0-9]$/u.test(result.message)) sizeLimit.value = '0';
      } else if (byteCount(message.value) * 8 > Number(sizeLimit.value)) sizeLimit.value = '0';
    }
    if (!writing && result.possible) {
      // A weak match never overwrites a draft or counts as a verified read.
      if (!message.value) {
        sizeLimit.value = 'letter';
        message.value = result.possible;
      }
      note('Возможно, «' + result.possible + '». Короткая проверка даёт случайное совпадение примерно в 1 тексте из 130.', 'caution');
      return;
    }
    const kept = !writing && !result.ok && message.value ? ' В поле осталось введённое вами сообщение.' : '';
    note(result.detail + kept, result.short ? 'caution' : result.ok ? 'ok' : 'bad');
  } catch (e) {
    note(e.name === 'AbortError' ? 'Проверка заняла слишком долго. Текст сохранён без изменений.' :
      e instanceof TypeError || e instanceof SyntaxError ? 'Нет связи с сервисом. Текст остался в этом окне.' : e.message, 'bad');
  } finally {
    clearTimeout(limit);
    busy = false;
    controls();
  }
}
write.addEventListener('click', () => act(true));
read.addEventListener('click', () => act(false));
copy.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(text.value);
    note('Текст скопирован.', 'ok');
  } catch {
    text.focus();
    text.select();
    note('Текст выделен. Скопируйте его с клавиатуры.');
  }
});
undo.addEventListener('click', () => {
  if (original === null) return;
  const prev = text.value;
  text.value = original;
  original = prev;
  const restore = undo.dataset.back !== 'true';
  undo.dataset.back = String(restore);
  undo.title = restore ? 'Вернуть текст с сообщением' : 'Вернуть исходный текст';
  undo.setAttribute('aria-label',undo.title);
  changed();
});
text.addEventListener('input', changed);
message.addEventListener('input', changed);
sizeLimit.addEventListener('change', changed);
window.addEventListener('resize', fit);
controls();

// Keep an unfinished draft only in the current document while reading /about.
const home = document.querySelector('main'), homeTitle = document.title;
let about = null, aboutTitle = '', beforeAbout = 0;
function showView() {
  if (!about) return;
  const reading = location.pathname === '/about';
  home.hidden = reading;
  about.hidden = !reading;
  document.title = reading ? aboutTitle : homeTitle;
  if (reading) {
    window.scrollTo(0, 0);
    about.querySelector('h1').focus({preventScroll: true});
  } else {
    fit();
    window.scrollTo(0, beforeAbout);
    byId('about').focus({preventScroll: true});
  }
}
function normalClick(e) {
  return e.button === 0 && !e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey;
}
byId('about').addEventListener('click', async event => {
  if (!normalClick(event)) return;
  event.preventDefault();
  if (!about) {
    try {
      const result = await fetch('/about');
      const page = new DOMParser().parseFromString(await result.text(), 'text/html');
      const article = page.querySelector('main.about');
      if (!result.ok || !article) throw new Error();
      if (about) return;
      about = article;
      aboutTitle = page.title;
      article.hidden = true;
      document.body.append(article);
      for (const a of article.querySelectorAll('a[href="/"]')) {
        a.addEventListener('click', e => {
          if (!normalClick(e)) return;
          e.preventDefault();
          history.back();
        });
      }
    } catch {
      note('Не удалось загрузить описание. Проверьте соединение и попробуйте ещё раз.', 'bad');
      return;
    }
  }
  beforeAbout = window.scrollY;
  history.pushState(null, '', '/about');
  showView();
});
window.addEventListener('popstate', showView);
