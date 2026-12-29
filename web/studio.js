'use strict';
// A 64-bit integer is always a string on the wire, including in detector output.
const definitions={
  geography:'Задание о том, как написать адрес на открытке. Сообщение определяет, какие страны и столицы встретятся в примерах. Порядок названий не важен.',
  chemistry:'Объяснение на примерах, почему числа электронов недостаточно для определения элемента. Сообщение задаёт набор элементов. Порядок названий не важен.',
  index:'Оставим абзац без изменений и добавим видимую строку «Слова из текста». Данные будут только в ней. До двух байтов, двух строчных русских или трёх строчных латинских букв.',
  prose:'Словарный прототип. Меняет только знакомые обороты из готового набора. Пример подобран специально. Проверьте смысл правок.',
  panel:'В задании о панно сообщение задаёт число, цвет и форму фигур на 16 плитках. Можно заменить одно слово или удалить два.',
  trail:'Задание о маршруте по клеткам. Данные записаны в длине, цвете и направлении 16 отрезков. Порядок шагов важен.',
  events:'Восемь вымышленных заказов для 64 бит. Важны связи между человеком, городом и покупкой. Сами заказы можно переставлять.',
  edit:'По предложению в строке. Задайте равнозначные варианты в скобках, например [ребята|дети]. Каждая пара даёт один выбор. Нужен запас вариантов для проверки.',
  picnic:'Сопоставьте животных и детали сцены на пикнике. Данные записаны в связях между ними. Задание на английском.',
  concert:'Игра о животных в оркестре. Значение определяет, кому достаются предметы. Задание на английском.',
  order:'Вставьте 10–24 независимые строки без нумерации. Для 16 бит нужно от 13 строк. Слова сохраняются, меняется только порядок.',
  story:'Учебный пример сортировки таблицы. Метку несут вымышленные сведения о получателях и покупках.',
  daylight:'Набор городов для сравнения продолжительности дня. Выбор названий передаёт сообщение. Доступен и немецкий.',
  grammar:'Данные определяют выбор слов в одном предложении для разбора. Сюжет может быть необычным.',
  train:'Условный пример расчёта пути. Передаём данные через согласованные значения скорости, времени и расстояния.',
  pump:'Условный пример расхода воды. Время и расход определяют объём, числа зависят от сообщения.',
  heater:'Условный пример расхода электроэнергии. Подбираем согласованные числа для мощности, времени и энергии.'
};
const wideProfiles=['index','prose','events','panel','trail','edit','picnic','concert'];
const capacity=()=>wideProfiles.includes($('profile').value)?64:16;
const byteWidth=(format,value,max)=>{
  if(format==='only')return 0;
  if(format==='decimal')return value?max:0;
  if(format==='utf8')return new TextEncoder().encode(value).length*8;
  return value.length*(format==='hex'?4:1);
};
function exampleValue(format,max){
  return {utf8:max===64?'парк':'Я',decimal:max===64?'18446744073709551615':'2026',
    hex:max===64?'0001020304050607':'07EA',binary:max===64?'10110010'.repeat(8):'0000011111101010',only:''}[format];
}
function meter(prefix,max,format){
  const field=$(prefix+'-value'),v=field.value,target=$(prefix+'-meter');
  field.placeholder=exampleValue(format,max);field.inputMode=['binary','decimal'].includes(format)?'numeric':'text';
  const bits=byteWidth(format,v,max);
  const extra={utf8:'UTF-8 · '+bits/8+' из '+max/8+' байт',decimal:'0–'+(max===64?'18446744073709551615':'65535'),
    hex:'Пары символов 0–9, A–F',binary:'Группы по 8 цифр без пробелов',only:''}[format];
  target.classList.toggle('over',bits>max);
  target.textContent=format==='only'?'Без сообщения':bits+' / '+max+' бит · '+extra;
}
function changeFormat(prefix,max){
  const input=$(prefix+'-value'),format=$(prefix+'-format').value;
  if(format!=='only'){
    const isExample=['utf8','decimal','binary','hex'].some(f=>[16,64].some(n=>input.value===exampleValue(f,n)));
    if(isExample||!input.value)input.value=exampleValue(format,max);
    else if(input.dataset.format&&input.dataset.format!==format)input.value='';
    input.dataset.format=format;
  }
  meter(prefix,max,format);
}
const eventCapacity=()=>wideProfiles.includes($('event-profile').value)?64:16;
function refreshEvent(){meter('event',eventCapacity(),hasData()?$('event-format').value:'only');}
$('event-profile').onchange=()=>{
  const story=$('event-profile');
  $('event-help').textContent=definitions[story.value];
  $('current-mode').textContent=story.selectedOptions[0].textContent;
  changeFormat('event',eventCapacity());
  update();
};
$('event-format').onchange=()=>changeFormat('event',eventCapacity());
$('event-value').oninput=refreshEvent;
$('event-form').onsubmit=async e=>{
  e.preventDefault();message('chat-alert');
  const btn=$('event-submit');
  if(btn.disabled||running)return;
  btn.disabled=true;
  const format=hasData()?$('event-format').value:'only';
  try{
    const profile=$('event-profile').value;
    const out=await request('encode',{profile,lang:$('event-lang').value,
      format,value:format==='only'?'':$('event-value').value});
    finishRow(addRow('assistant',ruleNames[profile]),out);
    scrollFeed();
  }catch(err){message('chat-alert',human(err));}
  finally{btn.disabled=false;}
};

let examples,writing=0,spaceRun=0,spaceTimer,spaceController;
const drafts={}, messageDrafts={};
const proseMode=()=>['prose','index'].includes($('profile').value);
function agreedLabel(kind){
  const n=kind.slice(-1),code=kind.slice(0,-1);
  return {latin:'Буквы a–z',russian:'Буквы а–я, включая ё',bytes:'Байты'}[code]+' · '+n;
}
for(const label of ['latin','russian','bytes']){
  for(let n=1;n<=(label==='russian'?4:8);n++){
    const kind=label+n;
    $('agreed-alphabet').add(new Option(agreedLabel(kind),kind));
  }
}
$('agreed-alphabet').onchange=()=>{if($('inspect').value.trim())verify(false);};
function buildLabel(){
  if($('profile').value==='index')return 'Добавить указатель с меткой';
  return !proseMode()?'Создать текст':$('data-format').value==='only'?'Поставить метку':'Скрыть в тексте';
}
function noOutput(){
  $('studio-ms').textContent='';
  const blank=el('div','empty');
  blank.append(icon('scan',36),el('strong','','Здесь появится текст'),
    el('p','',proseMode()?'Вы сможете сравнить правки и проверить сообщение по готовому тексту.':'После записи детектор прочтёт текст заново и сверит все биты.'));
  $('output').replaceChildren(blank);
}
function specForStudio(){
  const profile=$('profile').value,format=$('data-format').value;
  return {profile,format,lang:proseMode()?'ru':$('language').value,demo:!proseMode()&&$('demo-key').checked,
    value:format==='only'?'':$('data-value').value,source:$('input-source').hidden?'':$('studio-source').value};
}
function refreshStudio(){
  const max=capacity(),format=$('data-format').value;
  $('value-row').hidden=format==='only';
  meter('data',max,format);
  if(!$('build').disabled)$('build').textContent=buildLabel();
  if(proseMode()&&format!=='only'){
    const field=$('data-value'),v=field.value;
    field.placeholder={utf8:'Короткое сообщение',decimal:'Например, 42',hex:'Например, 2A',binary:'Например, 00101010'}[format];
    let bits=byteWidth(format,v,max);
    if(format==='decimal'&&/^[0-9]+$/.test(v))bits=8*Math.max(1,Math.ceil(BigInt(v).toString(2).length/8));
    $('data-meter').textContent=v?bits+' бит'+(format==='utf8'?' · UTF-8':'')+(bits>64?' · максимум 64 бита':''):'';
    $('data-meter').classList.toggle('over',bits>64);
  }
  message('studio-alert');
  const id=++spaceRun,info=$('space-note'),actions=$('space-actions');
  clearTimeout(spaceTimer);spaceController?.abort();
  actions.hidden=info.hidden=true;actions.replaceChildren();
  $('build').hidden=false;
  if($('profile').value!=='prose'||!$('studio-source').value.trim())return;
  spaceTimer=setTimeout(async()=>{
    const spec=specForStudio();
    spaceController=new AbortController();
    try{
      const data=await request('capacity',spec,spaceController.signal);
      if(id!==spaceRun)return;
      const sizes=[];
      if(spec.format==='utf8'){
        if(data.latin)sizes.push('до '+data.latin+' букв a–z');
        if(data.russian)sizes.push('до '+data.russian+' букв а–я, включая ё');
      }
      if(!sizes.length&&data.max_bytes&&spec.format!=='only')sizes.push('до '+data.max_bytes*8+' бит');
      const note=data.fits?'Сообщение помещается.':data.fits===false?
        (data.slots?'Доступных мест для замены по словарю — '+data.slots+'. Этого мало для '+(spec.format==='only'?'метки.':'сообщения с проверкой метки.'):'Словарь не нашёл ни одной подходящей замены. В этом режиме записать данные не получится.'):data.note;
      $('build').hidden=data.fits===false;
      const text=spec.format==='only'&&data.marker?'Можно поставить метку.':note;
      info.textContent=[text,sizes.length?'Можно передать '+sizes.join(' или ')+'.':''].filter(Boolean).join(' ');
      info.hidden=!info.textContent;
      info.classList.toggle('fits',!!data.fits);
      if(data.index_words){
        const index=el('div','alternative');
        index.append(el('p','small','Другой способ добавляет строку «Слова из текста». Данные будут только в ней.'),
          button('Добавить строку и записать',null,'primary',()=>buildStudio('index')));
        actions.append(index);
      }
      if(data.known){
        const agreed=el('details','alternative');
        agreed.append(el('summary','','Передать без водяного знака'),
          el('p','small','Получатель должен заранее знать формат «'+agreedLabel(data.known)+'». При чтении случайного текста тоже может получиться значение.'),
          button('Записать без проверки метки',null,'link',()=>buildStudio('prose_known')));
        actions.append(agreed);
      }
      if(data.fits===false&&data.marker&&spec.format!=='only'){
        actions.append(button('Поставить только метку',null,'link',()=>setStudioMessage('only','')));
      }
      if(data.fits===false){
        actions.append(button('Указать свои варианты фраз',null,'link',()=>{
          drafts.edit=spec.source;
          selectProfile('edit');
          $('studio-source').focus();
        }));
      }
      actions.hidden=!actions.childNodes.length;
    }catch(err){
      if(err.name==='AbortError'||id!==spaceRun)return;
      info.textContent=human(err);info.classList.remove('fits');info.hidden=false;
    }
  },300);
}
function setStudioMessage(format,value){
  const field=$('data-value'),prev=field.dataset.format;
  if(prev&&prev!=='only')messageDrafts[prev]=field.value;
  $('data-format').value=format;
  field.dataset.format=format;field.value=value;
  refreshStudio();
}
async function fillSource(profile,force=false){
  if(profile==='index')profile='prose';
  if(!['order','edit','prose'].includes(profile))return;
  if(!force){
    $('studio-source').value=drafts[profile]??'';
    if(profile==='prose'||Object.hasOwn(drafts,profile))return;
  }
  const old=$('studio-source').value;
  try{
    examples??=await request('studio-examples');
    if(($('profile').value!==profile&&!(profile==='prose'&&proseMode()))||$('studio-source').value!==old)return;
    $('studio-source').value=drafts[profile]=examples[profile];
    if(profile==='prose'&&$('data-format').value==='utf8'&&!$('data-value').value)
      setStudioMessage('utf8','ok');
    else refreshStudio();
  }catch(e){message('studio-alert',human(e));}
}
function selectProfile(profile){
  if(!Object.hasOwn(definitions,profile))profile='prose';
  const prev=$('profile').dataset.selected;
  if(prev&&prev!==profile&&!$('input-source').hidden)drafts[prev==='index'?'prose':prev]=$('studio-source').value;
  $('profile').value=profile;$('profile').dataset.selected=profile;
  const lang=$('language'),game=['picnic','concert'].includes(profile);
  $('profile-note').textContent=definitions[profile];
  if(game)lang.value='en';
  else if(lang.disabled||(lang.value==='de'&&profile!=='daylight'))lang.value='ru';
  lang.disabled=game;
  lang.querySelector('[value=de]').disabled=profile!=='daylight';
  lang.querySelector('[value=de]').hidden=profile!=='daylight';
  $('input-source').hidden=!['order','edit','prose','index'].includes(profile);
  $('build-intro').textContent=$('input-source').hidden?
    'Укажите сообщение или выберите «Только метка». Мы составим учебное задание.':
    'Вставьте текст и укажите сообщение или выберите «Только метка».';
  $('language-row').hidden=$('demo-row').hidden=proseMode();
  $('language-row').parentElement.classList.toggle('one',proseMode());
  $('studio-source').placeholder=proseMode()?'Вставьте абзац или несколько абзацев на русском…':
    profile==='order'?'По одному независимому пункту в строке':'Например, [город|посёлок]';
  if(!proseMode()&&$('data-format').value!=='only'&&
    (!$('data-value').value||$('data-value').dataset.sample===$('data-value').value)){
    const demo=exampleValue($('data-format').value,capacity());
    $('data-value').value=$('data-value').dataset.sample=demo;
  }else if(proseMode()&&$('data-value').dataset.sample===$('data-value').value)$('data-value').value='';
  if(!prev||prev!==profile){writing++;noOutput();}
  fillSource(profile);
  refreshStudio();
}
$('profile').onchange=()=>selectProfile($('profile').value);
$('data-format').onchange=()=>{
  const format=$('data-format').value;
  setStudioMessage(format,messageDrafts[format]??(proseMode()?'':exampleValue(format,capacity())));
};
$('data-value').oninput=()=>{delete $('data-value').dataset.sample;refreshStudio();};
function isParagraph(){
  const s=$('studio-source').value.trim();
  const lines=s.split(/\n+/).filter(line=>line.trim());
  return $('profile').value==='order'&&hasCyrillic(s)&&lines.length<5&&
    !/^\s*(?:[-*•]|\d+[.)])\s+/m.test(s)&&(lines.length===1?s.split(/\s+/).length>=8:
      lines.some(line=>line.trim().split(/\s+/).length>=14));
}
function useParagraph(){
  drafts.prose=$('studio-source').value;
  delete $('data-value').dataset.sample;
  selectProfile('prose');
  notice('Распознан абзац. Сохраним порядок предложений.');
}
$('studio-source').oninput=e=>{
  drafts[proseMode()?'prose':$('profile').value]=$('studio-source').value;
  if(isParagraph()&&(e.inputType!=='insertText'||(e.data?.length??0)>1))useParagraph();else refreshStudio();
};
$('fill-source').onclick=()=>fillSource($('profile').value,true);
function addChanges(out){
  $('output').append(el('p','small',out.protected?
    'Можно заменить одну из найденных фраз её допустимым вариантом, если остальные позиции сохранятся.':
    'Повторный ввод тех же слов подходит. Изменение формулировок может стереть сообщение.'));
  if(!out.changes?.length)return;
  const detail=el('details','rewrite-list');
  detail.append(el('summary','','Посмотреть правки · '+out.changes.length));
  for(const item of out.changes){
    const row=el('div');
    row.append(el('del','',item.from),' → ',el('ins','',item.to));
    detail.append(row);
  }
  $('output').append(detail);
}
$('builder').onsubmit=e=>{e.preventDefault();buildStudio();};
async function buildStudio(override){
  if($('build').disabled||($('build').hidden&&!override))return;
  message('studio-alert');
  if(isParagraph()){useParagraph();return;}
  const run=++writing,spec=specForStudio();
  if(override)spec.profile=override;
  const label=spec.profile==='index'?'Указатель слов':spec.profile==='prose_known'?'По договорённости':$('profile').selectedOptions[0].textContent;
  $('build').disabled=true;$('build').textContent='Создаём и проверяем…';
  for(const node of all('#space-actions button'))node.disabled=true;
  noOutput();
  try{
    const out=await request('encode',spec);
    if(run!==writing)return;
    $('studio-ms').textContent=ms(out.ms);
    const ok=el('div','status-line good');
    ok.append(icon('check',16),out.bits?'Восстановлено '+out.bits+' из '+out.bits+' бит':'Подтверждена метка без данных');
    const actions=el('div','msg-actions');
    actions.append(button(out.known?'Извлечь':'Проверить','scan','chip',()=>{
        if(out.known)$('agreed-alphabet').value=out.kind;
        inspect(out.text,out.reader);
      }),
      button('Копировать','copy','copy',()=>copyText(out.text)));
    if(out.channel==='tiles')actions.append(tryDrawingEdit(out));
    if(out.channel==='lesson'&&out.change)actions.append(tryOmission(out));
    $('output').replaceChildren(el('div','small',label+' · '+(spec.demo?'ключ 2039':'локальный ключ')),ok,actions,
      el('div','output-text',out.text));
    if(out.channel==='tiles'){
      const diagram=el('details','show-board');
      diagram.append(el('summary','',out.profile==='trail'?'Показать маршрут':'Показать панно'));
      showDrawing(out,diagram);
      $('output').insertBefore(diagram,$('output').querySelector('.output-text'));
    }
    if(out.channel==='lesson'){
      const hint=el('p','small','Детектор узнаёт названия. Можно потерять одно из них и всё ещё прочитать сообщение. ');
      const link=el('a','link','Как это работает');link.href='/how.html#lesson';
      hint.append(link);$('output').append(hint);
    }
    if(out.channel==='index')$('output').append(el('p','small','Метка относится к добавленной строке. Если её удалить или заменить одно из выбранных слов, данные могут потеряться.'));
    if(out.known)$('output').append(el('p','small','Без проверки наличия метки. Для чтения укажите «'+agreedLabel(out.kind)+'».'));
    if(out.channel==='prose'||out.known)addChanges(out);
    if(matchMedia('(max-width:850px)').matches)$('generated').scrollIntoView({block:'start',behavior:'smooth'});
  }catch(err){if(run===writing)message('studio-alert',human(err));}
  finally{
    $('build').disabled=false;$('build').textContent=buildLabel();
    for(const node of all('#space-actions button'))node.disabled=false;
  }
};


function tryOmission(out){
  return button('Проверить без «'+out.change.before+'»',null,'chip drawing-edit',
    ()=>inspect(out.change.text,out.reader));
}
async function loadLesson(profile){
  try{
    const out=await request('encode',{profile,lang:'ru',format:'utf8',value:'hu'});
    inspect(out.change?.text||out.text,'auto');
  }catch(err){message('det-alert',human(err));}
}

const ruleNames={geography:'Города и страны',chemistry:'Атомы и ионы',lesson:'География и химия',panel:'Панно из фигур',trail:'Маршрут по клеткам',tiles:'Панно и маршрут',index:'Слова из текста',examples:'Расчётная задача',entities:'Таблица заказов',grammar:'Грамматика',
  game:'Игра с животными',daylight:'Световой день',events:'Вымышленные заказы',order:'Порядок строк',
  editorial:'Выбор фраз',prose:'Свой текст',rim:'Границы слов · S36',s32:'Присутствие · S32',heads:'Начала слов · S38',local:'Фрагменты · P8d'};
function extendedResult(out,body,payload,metric,explain){
  if(out.detected){
    if(out.profile==='s32')explain('Подтверждено присутствие метки. Данные в этом режиме не проверяются.');
    else if(out.bits){
      const value=out.utf8??out.decimal??out.number;
      payload('Прочитано · '+out.bits+' бит',String(value));
      if(out.hex){
        if(out.utf8!==null)metric('Число',out.decimal);
        metric('HEX',out.hex.toUpperCase());
        const binaryText=[...out.hex].map(v=>parseInt(v,16).toString(2).padStart(4,'0')).join('').match(/.{8}/g).join(' ');
        const detail=el('details','bit-view');detail.append(el('summary','','Двоичная запись'),el('code','',binaryText));body.append(detail);
      }else if(out.number!=null)metric('Биты',out.number.toString(2).padStart(out.bits,'0'));
    }else explain('Метка без дополнительного сообщения.');
  }else if(out.reason==='conflict')explain('Проверки дали разные значения. Чтение отменено.');
  else explain('Данных для уверенного чтения не хватило. Проверьте режим и ключ. Правки могут ослабить сигнал.');
  if(out.channel==='index'&&out.detected)explain('Прочитана только строка «Слова из текста». Это ничего не доказывает об авторстве основного абзаца.');
  if(out.channel==='prose'&&out.detected){
    explain(out.corrected?'Код исправил одну замену среди распознанных вариантов.':
      out.protected?'Предусмотрено исправление одного выбора при сохранении набора формулировок.':'Изменения фраз могут стереть данные.');
  }
  if(out.channel==='tiles'&&out.detected){
    showDrawing(out,body);
    explain('Исправляется одна ошибка в каждой из трёх последовательностей. Перевод может изменить сразу несколько значений.');
    if(out.demo)explain('Здесь выбран публичный ключ 2039. Он нужен для демонстрации.');
  }
  if(out.channel==='lesson'&&out.detected){
    if(out.missing)metric('Не хватало названия',out.missing.ru+' · '+out.missing.en);
    if(out.extra)metric('Лишнее название',out.extra.ru+' · '+out.extra.en);
    explain(out.missing||out.extra?'Сообщение восстановлено по остальным названиям. Детектор не знает, в каком месте изменился текст.':
      'Сообщение записано в наборе названий. Их порядок и оформление не влияют на чтение.');
    explain('Метка не подтверждает правильность ответа.');
    if(out.demo)explain('Использован публичный ключ 2039 для примера.');
  }
  if(out.channel==='events')metric('Записей',out.count);
  if(out.channel==='experiment')metric('Слов',out.count);
  const rules=out.rules?.map(k=>ruleNames[k]||k).join(', ');
  metric('Способ',rules||ruleNames[out.profile||out.channel]||'Учебные задания');
  if(['lesson','tiles'].includes(out.channel)&&out.detected){
    if(!out.demo)metric('Оценка при случайном ключе',num(Math.ceil(out.p*1e7)/1e7,7));
  }else if(out.p!=null)metric('p-оценка',displayNumber(out.p));
  if(out.nominal)metric('Порог',displayNumber(out.nominal));
  if(out.fragment)explain('Извлечённый фрагмент — '+out.fragment);
  if(out.certificate){
    const c=out.certificate;
    const block=el('div','certificate');
    const fixed=out.certificate_profile==='S32'?'S32':'S36';
    block.append(el('strong','',c.certified?'Метка выдержит одну правку в тесте '+fixed:'Устойчивость к одной правке не доказана'));
    if($('check-kind').value==='auto')block.append(el('p','small','Оценка относится к тесту '+fixed+' при указанном пороге. После правки автоматический выбор метода может измениться.'));
    block.append(el('p','small',out.certificate_profile==='S32'?
      'Отдельная проверка S32 относится только к присутствию метки. Данные она не проверяет.':
      'Проверяем одну замену, вставку или удаление слова. Для каждого случая показана верхняя граница p. Если граница выше порога, отдельная правка всё ещё может пройти.'));
    body.append(block);
    for(const [field,title] of [['substitution','Замена'],['insertion','Вставка'],['deletion','Удаление']])
      metric(title,displayNumber(c[field]));
  }
  if(out.positions)positionView(out.positions,body);
}
function positionView(pos,body){
  const details=el('details','position-view');details.open=true;
  const modePick=el('select');modePick.setAttribute('aria-label','Вид правки');
  for(const [v,t] of [['substitution','Замена'],['deletion','Удаление'],['insertion','Вставка']])modePick.add(new Option(t,v));
  const map=el('div','word-map'),readout=el('div','small');
  const redraw=()=>{
    map.replaceChildren();
    const key=modePick.value;
    const caption={protected:'защищено',failure:'есть разрушающая правка',unknown:'нет гарантии'};
    const count=pos[key].filter(s=>s.state==='protected').length;
    readout.textContent='Защищено позиций — '+count+' из '+pos[key].length+'. Нажмите на слово для подробностей.';
    for(const site of pos[key]){
      const token=pos.words[site.index]||'конец';
      const b=el('button',site.state,(key==='insertion'?'+ ':'')+token);
      b.title=caption[site.state];b.onclick=()=>{
        readout.textContent=(key==='insertion'?'Перед «':'«')+token+'» · '+caption[site.state]+' · p ≤ '+displayNumber(site.upper);
      };
      map.append(b);
    }
  };
  modePick.onchange=redraw;redraw();
  details.append(el('summary','','Уточнённая проверка по позициям'),modePick,readout,map);body.append(details);
}


let archiveRow=null,archiveLoad=0;
function readerSettings(kind){
  archiveLoad++;
  const notes={
    auto:'Авто делит общий порог 1% между проверками. Если знаете способ записи, выберите его заранее.',
    lesson:'Распознаём страны и столицы или химические элементы. Исправляется потеря одного названия. Порог 0,1%.',
    tiles:'Проверяем 16 наборов признаков. Важен порядок, язык и оформление могут меняться. Порог 0,1%.',
    events:'Заказы и связи между ними. Фиксированный порог 0,1%.',
    index:'Данные несёт отдельная строка «Слова из текста» в конце абзаца.',
    prose_known:'Только если вы заранее знаете формат. Любой подходящий текст может дать сообщение.',
    prose:'Проверяем сочетание замен по словарю. Порог 0,1%.',
    demo:'Публичный ключ 2039 для повторения опыта из отчёта.',
    studio:'Проверяем задания на локальном ключе, включая свои варианты фраз и порядок строк.',
    payloads:'Qwen3 4B · 12 вопросов, 4 режима. Детектор получает текст и открытый ключ опыта. В ответах возможны фактические ошибки.',
    archive:'Архив определяет публичный ключ опыта. Можно заменить текст и перепроверить его с тем же ключом.',
    paper:'Вставьте полную страницу, выберите пример или загрузите фото учебного листа. Публичный ключ 2039.'
  };
  $('read-note').textContent=notes[kind]||'';$('read-note').hidden=!notes[kind];
  $('archive-options').hidden=!['archive','payloads'].includes(kind);$('paper-options').hidden=kind!=='paper';
  $('agreed').hidden=kind!=='prose_known';
  $('threshold').hidden=kind==='prose_known';
  $('threshold').value=['paper','studio','events','tiles','lesson','demo','prose','index'].includes(kind)?'0.001':'0.01';
  $('threshold').disabled=['auto','events','tiles','lesson','prose','index','prose_known'].includes(kind);
}
function inspectionRequest(text){
  const kind=$('check-kind').value, q={text,kind};
  if(!$('threshold').disabled)q.alpha=Number($('threshold').value);
  if(kind==='prose_known')q.example=$('agreed-alphabet').value;
  if(['archive','payloads'].includes(kind)){
    q.example=$('archive-choice').value;q.detailed=kind==='archive'&&$('position-map').checked;
  }
  return q;
}
async function load64(){
  try{
    const out=await request('encode',{profile:'events',format:'utf8',value:'парк'});
    inspect(out.text,'events');
  }catch(err){message('det-alert',human(err));}
}
$('example-64').onclick=load64;
$('threshold').onchange=$('position-map').onchange=()=>{if($('inspect').value.trim())verify(false);};
const orderPattern=/\p{L}+(?: (?:из|from) )[^.!?\n]+[.!?]/giu;
function orderSentences(text){
  if(!/(?:заказ|order|покупок|parcels)/iu.test(text))return [];
  const parts=text.match(orderPattern);
  return parts?.length>=2?parts:[];
}
async function translateText(v,buttonNode){
  const id=++verifyRun;
  clearTimeout(autoTimer);message('det-alert');
  buttonNode.disabled=true;buttonNode.textContent='Переводим…';
  try{
    const out=await request('translate',{text:v,target:hasCyrillic(v)?'en':'ru'});
    if(id===verifyRun&&v===$('inspect').value){setInspection(out.text);verify(false);}
  }catch(e){if(id===verifyRun)message('det-alert',human(e));}
  finally{updateInspector();}
}

async function openArchive(kind='archive'){
  checkKind(kind);
  const id=archiveLoad,picker=$('archive-choice'),numbers=kind==='payloads';
  $('position-map').parentElement.hidden=numbers;
  $('expected-box').hidden=true;$('cuts').hidden=true;$('isolated-change').hidden=true;
  setInspection('',true);
  try{
    if(picker.dataset.group!==kind){
      const examples=await request(kind);
      if(id!==archiveLoad)return;
      picker.replaceChildren();picker.dataset.group=kind;
      const names={ar7:'Qwen2.5 7B',fast7:'Fast-dLLM v2 7B',ar4:'Qwen3 4B'};
      for(const row of examples){
        const index=row.id.split('-')[numbers?1:2];
        const action=row.arm==='plain'?'контроль':row.bits?row.bits+' бит':'только метка';
        picker.add(new Option(names[row.model]+' · '+row.lang.toUpperCase()+' '+index+' · '+action,row.id));
      }
      picker.value=numbers?'s38-08-local16':'en-fast7-11-tracks';
    }
    await chooseArchive();
  }catch(err){if(id===archiveLoad)message('det-alert',human(err));}
}
async function chooseArchive(){
  const id=++archiveLoad,kind=$('check-kind').value;
  setInspection('',true);archiveRow=null;
  $('archive-question').textContent='Загружаем ответ…';
  $('expected-box').hidden=$('cuts').hidden=$('isolated-change').hidden=true;
  try{
    const row=await request(kind+'/'+encodeURIComponent($('archive-choice').value));
    if(id!==archiveLoad)return;
    archiveRow=row;
    $('archive-question').textContent=row.question+(row.stop45?' В срезе S45 на '+row.saved_tokens+' токенов меньше, чем в S43.':'');
    $('expected-box').hidden=kind!=='payloads';$('expected-box').open=false;
    $('expected').textContent=row.arm==='plain'?'Ответ без метки.':row.bits?
      'В исходном опыте передавалось число '+row.expected+' · '+row.bits+' бит.':'Только метка без данных.';
    $('cuts').hidden=!(row.stop45||row.edited);
    for(const node of all('[data-cut]')){
      node.hidden=!row[node.dataset.cut];
      if(node.dataset.cut==='edited')node.textContent=kind==='payloads'?'Замена слова и нормализация':'После редактуры';
    }
    const edits=$('isolated-change');
    edits.replaceChildren(new Option('Одна замена из редактуры…',''));
    for(const [index,entry] of (row.changes||[]).entries())edits.add(new Option(entry.old+' → '+entry.new,index));
    edits.hidden=!row.changes?.length;
    chooseCut('text');
  }catch(err){if(id===archiveLoad)message('det-alert',human(err));}
}
function chooseCut(cut){
  if(!archiveRow)return;
  const text=cut==='single'?archiveRow.changes[$('isolated-change').value]?.text:archiveRow[cut];
  if(!text)return;
  if(cut!=='single')$('isolated-change').value='';
  for(const node of all('[data-cut]'))node.setAttribute('aria-pressed',String(node.dataset.cut===cut));
  originals=archiveRow.text;
  setInspection(text);verify(false);
}
$('isolated-change').onchange=()=>chooseCut($('isolated-change').value===''?'text':'single');
all('[data-cut]').forEach(node=>node.onclick=()=>chooseCut(node.dataset.cut));
$('archive-choice').onchange=chooseArchive;
$('archive-open').onclick=()=>{openArchive();$('check-kind').scrollIntoView({block:'center'});};
$('numbers-open').onclick=()=>{openArchive('payloads');$('check-kind').scrollIntoView({block:'center'});};
async function openPaper(i=1){
  checkKind('paper');const id=archiveLoad;
  try{
    const data=await request('paper/'+i);
    if(id!==archiveLoad)return;
    setInspection(data.text,true);verify(false);
  }catch(e){message('det-alert',human(e));}
}
all('[data-paper]').forEach(node=>node.onclick=()=>openPaper(Number(node.dataset.paper)));
$('paper-open').onclick=()=>{openPaper();$('check-kind').scrollIntoView({block:'center'});};
$('scan-file').onclick=()=>$('photo').click();
$('photo').onchange=async()=>{
  const photo=$('photo').files[0];if(!photo)return;
  $('photo').value='';message('det-alert');
  if(!['image/jpeg','image/png'].includes(photo.type)||photo.size>8388608){
    message('det-alert','Выберите PNG или JPEG размером до 8 МиБ и до 12 мегапикселей.');return;
  }
  const id=++verifyRun;clearTimeout(autoTimer);$('scan-file').disabled=true;
  $('photo-note').textContent='Распознаём на сервере приложения…';
  try{
    const r=await fetch('/api/ocr',{method:'POST',headers:{'X-Wassermark':'1','Content-Type':photo.type},body:photo});
    const body=await r.json();if(id!==verifyRun)return;
    if(!r.ok)throw new Error(body.detail||'Не удалось распознать изображение.');
    if($('check-kind').value==='auto'&&/WASSERMARK|Grammar 01|Checking orders 02|What does each adjective describe|Who should receive each parcel/iu.test(body.text))checkKind('paper');
    setInspection(body.text,true);verify(true);
  }catch(err){if(id===verifyRun)message('det-alert',human(err));}
  finally{$('scan-file').disabled=false;$('photo-note').textContent='';}
};

noOutput();checkKind('auto');empty();updateInspector();
const params=new URLSearchParams(location.search);
$('data-value').dataset.format='utf8';
selectProfile(params.get('profile')||'prose');changeFormat('event',64);
if(location.pathname==='/chat'&&params.get('study')==='events')setMode('events');
if(location.pathname==='/detector'){
  const load={list:()=>loadExample(true),64:load64,geography:()=>loadLesson('geography'),chemistry:()=>loadLesson('chemistry'),panel:loadTileExample,archive:openArchive,paper:openPaper,numbers:()=>openArchive("payloads")};
  if(Object.hasOwn(load,params.get('example')))load[params.get('example')]();
}


function showOriginal(text){
  $('original-view').hidden=!originals||text===originals;
  $('original-text').textContent=originals;
}
