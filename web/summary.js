'use strict';

const article = `Как деревья хранят память о климате? Под корой дерева каждый год образуется новый слой древесины. В умеренных широтах весной ствол растёт особенно быстро. Весенняя древесина состоит из крупных клеток с тонкими стенками. Ближе к осени клетки становятся мельче, а их стенки толще. На поперечном срезе границу между сезонами можно увидеть даже без микроскопа.

По ширине годичных колец учёные судят об условиях роста дерева. Во время засухи сосны на сухом склоне часто образуют узкие кольца. Высоко в горах рост деревьев может ограничивать летняя температура. Повреждение корней тоже способно замедлить рост отдельного дерева. Чтобы отделить местные события от общего сигнала, исследователи сравнивают десятки стволов.

Для отбора образцов лесоводы пользуются полым буром. Из ствола извлекают тонкий цилиндр древесины. В лаборатории поверхность образца шлифуют и измеряют ширину каждого кольца. Ряды широких и узких колец у соседних деревьев часто совпадают. По характерным совпадениям удаётся определить календарный год образования каждого слоя.

Узоры на старых деревянных балках можно сопоставить с кольцами живых деревьев. Образцы разного возраста помогают продлить историю наблюдений на несколько столетий. Для проверки климатической реконструкции учёные используют архивы метеостанций. Так обычный лес позволяет узнать о засухах, случившихся задолго до появления первых дождемеров.`;

const $ = id => document.getElementById(id);
const source = $('source'), digest = $('digest'), bits = $('bits'), value = $('value');
let pristine = '', expected = null, busy = false;

function payload() {
  const v = value.value.trim();
  if (/^[0-9]+$/.test(v)) return BigInt(v);
  if (/^\p{L}$/u.test(v)) {
    let n = 0n;
    for (const byte of new TextEncoder().encode(v)) n = n * 256n + BigInt(byte);
    return n;
  }
  return null;
}

function letter(n, width) {
  if (width < 8) return '';
  const bytes = new Uint8Array(width / 8);
  for (let i = bytes.length - 1; i >= 0; i--) {
    bytes[i] = Number(n & 255n);
    n >>= 8n;
  }
  const ch = new TextDecoder().decode(bytes);
  return /^\p{L}$/u.test(ch) ? ' · «' + ch + '»' : '';
}

function update() {
  const blind = $('blind').checked;
  const canKeep = (blind && bits.value === '4') || (!blind && bits.value === '8');
  if (!canKeep) $('dense').checked = false;
  const dense = $('dense').checked;
  $('method').textContent = blind && dense
    ? 'Эксперимент. Убираем до трёх предложений. Для чтения нужны только конспект и 4 бита. Перевод часто меняет число.'
    : blind
    ? 'Эксперимент. Для чтения достаточно конспекта и размера сообщения. Программа выдаёт число даже для случайного текста. После правок оно может измениться.'
    : dense ? 'Сохраняются все предложения, кроме 1–4. Нужны та же статья и тот же режим при чтении. Потеря фразы может изменить число.'
    : 'Для чтения нужны исходная статья и размер сообщения. Программа ищет в статье фразы с близким смыслом и может восстановить один пропуск.';
  const n = payload(), width = Number(bits.value), limit = 1n << BigInt(width);
  const ch = n === null || n >= limit ? '' : letter(n, width);
  const label = ch ? ' · UTF-8 ' + n + ch : '';
  // First lengths with enough subsets in the constant-weight code (abstract_code.Book).
  const minimum = {4:11,8:16,16:25,32:42,64:75}[width];
  const range = 'От 0 до ' + (limit - 1n);
  const length = dense ? (blind ? ' Нужно 5–40 предложений. Возможны отказы.' : ' Нужно от 11 до 32 предложений.') : blind ? '' : ' Минимум ' + minimum + (minimum === 42 ? ' предложения.' : ' предложений.');
  $('hint').textContent = n !== null && n >= limit
    ? (blind && n > 255n ? 'Для передачи более 8 бит выберите режим с исходником.' : range + '. Увеличьте размер или уменьшите число.')
    : range + label + '.' + length;
  const empty = !digest.value.trim();
  $('translate').textContent = empty ? 'Перевести' : /[а-яё]/i.test(digest.value) ? 'На английский' : 'На русский';
  $('undo').hidden = !pristine || pristine === digest.value;
  for (const el of document.querySelectorAll('button,textarea,select,input')) el.disabled = busy;
  for (const o of bits.options) o.disabled = blind && Number(o.value) > 8;
  $('dense-label').hidden = !canKeep;
  $('search').hidden = blind || dense || width !== 8;
  $('search').disabled = busy || empty || !source.value.trim();
  $('read').disabled = busy || empty || (!blind && !source.value.trim());
  for (const id of ['copy', 'remove', 'translate']) $(id).disabled = busy || empty;
}

function reset() {
  $('failure').textContent = $('progress').textContent = '';
  $('decoded').hidden = true;
  update();
}

async function request(path, body) {
  const r = await fetch('/api/' + path, {method: 'POST', headers: {'Content-Type':'application/json','X-Wassermark':'1'},
    body: JSON.stringify(body)});
  const data = await r.json();
  if (!r.ok || data.error) {
    const message = data.detail || data.error;
    throw new Error(typeof message === 'string' ? message : 'Не удалось обработать запрос. Проверьте размер текста.');
  }
  return data;
}

async function run(status, fn) {
  if (busy) return;
  busy = true;
  reset();
  $('progress').textContent = status;
  try {
    await fn();
  } catch (e) {
    const failed = $('blind').checked && $('dense').checked && e.message.startsWith('Проверка записи');
    $('failure').textContent = failed
      ? 'Не удалось передать это число, убрав до трёх предложений. Снимите «Сохранить больше текста», чтобы разрешить более короткий конспект.'
      : e instanceof TypeError ? 'Нет связи с сервером.' : e.message;
    if (window.innerWidth <= 790) $('failure').scrollIntoView({block:'nearest'});
  } finally {
    busy = false;
    $('progress').textContent = '';
    update();
  }
}

async function read(retelling=false) {
  const blind = $('blind').checked;
  const out = await request('summary', {blind, dense:$('dense').checked, retelling, source:blind ? '' : source.value, text:digest.value, bits:Number(bits.value), value:''});
  const match = expected === null ? '' : String(out.value) === expected ? 'yes' : 'no';
  $('decoded').dataset.match = match;
  $('answer').textContent = (retelling ? 'Лучшая догадка — ' : 'Прочитано ') + out.value + letter(BigInt(out.value), out.bits);
  $('details').textContent = [
    match === 'yes' ? 'Совпало с отправленным числом.' : match === 'no' ? 'Ожидалось ' + expected + '.' : '',
    retelling ? 'Выбран ближайший из 256 конспектов. Ответ будет даже при чужом пересказе.' : '',
    out.corrected ? 'Применена коррекция.' : '',
    'Размер сообщения ' + out.bits + ([4,32].includes(out.bits) ? ' бита.' : ' бит.')
  ].filter(Boolean).join(' ');
  $('decoded').hidden = false;
}

$('sample').onclick = () => {
  source.value = article;
  digest.value = pristine = '';
  expected = null;
  $('reference').checked = true;
  $('dense').checked = false;
  bits.value = '8';
  value.value = '104';
  reset();
};
$('write').onclick = () => run('Выбираем предложения…', async () => {
  const n = payload();
  if (!source.value.trim()) throw new Error('Вставьте полную статью.');
  if (n === null) throw new Error('Введите целое неотрицательное число или одну букву.');
  if (n >= 1n << BigInt(bits.value)) throw new Error($('hint').textContent);
  const out = await request('summary', {blind:$('blind').checked, dense:$('dense').checked, source:source.value, text:'', bits:Number(bits.value), value:String(n)});
  digest.value = pristine = out.text;
  expected = String(n);
  await read();
  if (window.innerWidth <= 790) digest.scrollIntoView({block:'center'});
});
$('search').onclick = () => run('Сравниваем с 256 конспектами исходной статьи…', () => read(true));
$('read').onclick = () => run('Сопоставляем фразы…', read);
$('translate').onclick = () => run('Переводим конспект. При первой загрузке модели это может занять несколько минут.', async () => {
  const target = /[а-яё]/i.test(digest.value) ? 'en' : 'ru';
  const out = await request('translate', {text:digest.value, target});
  if (!pristine) pristine = digest.value;
  digest.value = out.text;
  await read();
});
$('remove').onclick = () => run('Проверяем пропуск…', async () => {
  const pieces = [...new Intl.Segmenter('ru', {granularity:'sentence'}).segment(digest.value)];
  if (pieces.length < 2) throw new Error('Осталось одно предложение.');
  if (!pristine) pristine = digest.value;
  pieces.splice(Math.floor(pieces.length/2), 1);
  digest.value = pieces.map(p => p.segment).join('').trim();
  await read();
});
$('undo').onclick = () => run('Восстанавливаем конспект…', async () => {
  digest.value = pristine;
  await read();
});
$('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(digest.value);
    $('copy').textContent = 'Скопировано';
    setTimeout(() => { $('copy').textContent = 'Скопировать'; }, 1800);
  } catch {
    digest.focus();
    digest.select();
    $('failure').textContent = 'Текст выделен. Скопируйте его вручную.';
  }
};
digest.oninput = reset;
source.oninput = () => {
  if (!$('blind').checked) { expected = null; pristine = ''; }
  reset();
};
$('blind').onchange = $('reference').onchange = () => {
  expected = null;
  $('dense').checked = false;
  if ($('blind').checked && Number(bits.value) > 8) bits.value = '8';
  reset();
};
$('dense').onchange = () => { expected = null; reset(); };
bits.onchange = () => { if (bits.value !== '8') $('dense').checked = false; expected = null; reset(); };
value.oninput = () => {
  const v = value.value.trim();
  if (/^\p{L}$/u.test(v)) {
    const count = new TextEncoder().encode(v).length;
    bits.value = $('blind').checked ? '8' : String(count > 2 ? 32 : count * 8);
    if (bits.value !== '8') $('dense').checked = false;
    expected = null;
  }
  reset();
};
$('sample').click();
