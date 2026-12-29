'use strict';
const study = new URLSearchParams(location.search).get('study')==='order';
const $ = id => document.getElementById(id);
const all = sel => [...document.querySelectorAll(sel)];
const icons = {
  scan:'M4 9V5a1 1 0 0 1 1-1h4m6 0h4a1 1 0 0 1 1 1v4M4 15v4a1 1 0 0 0 1 1h4m6 0h4a1 1 0 0 0 1-1v-4M2 12h20',
  plus:'M12 5v14M5 12h14', x:'M5 5l14 14M19 5 5 19',
  arrow:'M5 19 18 6M6 6h12v12', send:'M12 20V4m-7 7 7-7 7 7',
  stop:'M6 6h12v12H6z', chat:'M20 6v10H9l-5 4V4h16v2M8 9h8M8 12h4',
  clipboard:'M8 5H5v16h14V5h-3M8 3h8v4H8zM9 12h6m-6 4h4',
  copy:'M9 9h11v12H9zM5 15H3V3h11v2',message:'M4 4h16v13H9l-5 4V4M8 9h8m-8 4h5',
  list:'M9 6h12M9 12h12M9 18h12M3 6h1m-1 6h1m-1 6h1',
  key:'M13 11a5 5 0 1 0-1-4l-9 9v5h5v-3h3v-3h3zM16 7h.1',
  sliders:'M3 7h5m5 0h8M3 17h8m5 0h5M8 5h5v4H8zM11 15h5v4h-5z',
  check:'M5 12l5 5L20 6',checked:'M21 12a9 9 0 1 1-9-9 9 9 0 0 1 9 9ZM8 12l3 3 5-6',
  warn:'M12 3 2 20h20L12 3M12 9v4m0 3v.2',
  pen:'M4 20l5-1L21 7l-4-4L5 15zM14 6l4 4M4 20h16',
  spark:'m11 3 2.4 6.6L20 12l-6.6 2.4L11 21l-2.4-6.6L2 12l6.6-2.4zM19 2v5m-2.5-2.5h5',
  ar:'M4 6h8m-8 6h12M4 18h16M16 4l3 2-3 2',
  fast:'M4 7 12 3l8 4-8 4zm0 5 8 4 8-4M4 17l8 4 8-4',
  negative:'M21 12a9 9 0 1 1-9-9 9 9 0 0 1 9 9ZM8 12h8',
  refresh:'M4 11a8 8 0 1 1 2 7M4 5v6h6'
};
const svgNS='http://www.w3.org/2000/svg';
function svg(tag,attrs) {
  const item=document.createElementNS(svgNS,tag);
  Object.entries(attrs).forEach(([key,value])=>item.setAttribute(key,value));
  return item;
}
function icon(name,size=17){
  const node=svg('svg',{viewBox:'0 0 24 24',width:size,height:size,stroke:'currentColor',
    fill:name==='stop'?'currentColor':'none','stroke-width':1.8,'stroke-linecap':'round','stroke-linejoin':'round','aria-hidden':'true'});
  node.append(svg('path',{d:icons[name]}));
  return node;
}
all('[data-icon]').forEach(n=>n.append(icon(n.dataset.icon)));
for(let row=0;row<20;row++){
  const t=row/19, p=[];
  for(let i=0;i<115;i++){
    const u=i/114, envelope=Math.sin(Math.PI*u);
    const x=6+142*u;
    const y=46 + envelope*((t-.5)*53+21*Math.sin((u*2.35+t*.55)*Math.PI-1.6)) + (t-.5)*8;
    p.push((i?'L':'M')+x.toFixed(2)+' '+y.toFixed(2));
  }
  $('print').append(svg('path',{d:p.join(' '),stroke:row<10?'#08776b':'#319c8d','stroke-linecap':'round','stroke-width':1.4,opacity:.72+.25*Math.sin(t*Math.PI)}));
}
function el(tag,cls='',text){
  const node=document.createElement(tag); if(cls)node.className=cls;
  if(text!==undefined)node.textContent=text; return node;
}
function button(text,symbol,cls,action){
  const b=el('button',cls); b.type='button';
  if(symbol)b.append(icon(symbol)); b.append(text);b.addEventListener('click',action);return b;
}
function message(area,text=''){ $(area).hidden=!text;$(area).textContent=text; }
let toast;
function notice(text){message('notice',text);clearTimeout(toast);toast=setTimeout(()=>message('notice'),2500);}
const num=(n,dec=1)=>Number(n).toLocaleString('ru-RU',{maximumFractionDigits:dec});
const ms=n=> (n<.1?'< 0,1':num(n))+' мс';
const binary=n=>Number(n).toString(2).padStart(4,'0');
const elapsed=s=>num(s)+' с';
const initialModels={ar:'Qwen3 0.6B',ar4:'Qwen3 4B Instruct',fast:'Fast-dLLM v2 1.5B',manual:'Свой текст'};
const sample=['Почему днём небо кажется голубым?','Как измерить расстояние до звёзд?','Откуда берутся лунные кратеры?','Из чего состоят кольца Сатурна?','Почему планеты движутся по орбитам?','Чем метеор отличается от метеорита?','Как образуются чёрные дыры?','Почему Марс красный?','Что зажигает новую звезду?','Как нашли первые экзопланеты?','Откуда на Земле появилась вода?','Что вызывает полярное сияние?'].join('\n');
let models=[], running=null, historyRows=[], selected='', originals='', verifyRun=0,checkedText='',autoTimer;
const mode=()=>document.querySelector('input[name=channel]:checked').value;
const hasCyrillic=text=>/[а-яё]/i.test(text);
async function request(path,data,signal){
  const opts=data?{method:'POST',headers:{'Content-Type':'application/json','X-Wassermark':'1'},body:JSON.stringify(data),signal}:{cache:'no-store'};
  const r=await fetch('/api/'+path,opts);
  if(!r.ok){
    let error='Сервер недоступен. Повторите попытку.';
    try{error=(await r.json()).detail||error;}catch{}
    throw new Error(error);
  }
  return path==='chat'?r:r.json();
}
function human(err){return err instanceof TypeError?'Нет связи с сервером. Проверьте подключение и повторите запрос.':err.message;}
const pages={chat:'Чат',encode:'Скрыть данные',detector:'Детектор',how:'Как это работает',results:'Результаты'};
let viewSequence=0;
function readPage(){
  const name=location.pathname.split('/').pop().split('.')[0];
  switchView(Object.hasOwn(pages,name)?name:'chat',false);
}
async function statusPage(page,seq){
  try{
    const response=await fetch('/lab/'+page+'.html',{cache:'no-store'});
    if(!response.ok)throw new Error('unavailable');
    const doc=new DOMParser().parseFromString(await response.text(),'text/html');
    if(page==='results'){
      const alert=doc.querySelector('.sheet .alert');
      message('service-alert',alert&&document.documentElement.dataset.view!=='results'?alert.textContent:'');
    }
    if(viewSequence!==seq||page!==document.documentElement.dataset.view)return;
    const sheet=doc.querySelector('.sheet');if(!sheet)throw new Error('no article');
    const current=$('info').querySelector('.sheet');
    if(current){
      const expanded=[...current.querySelectorAll('details[open] summary')].map(e=>e.textContent);
      for(const d of sheet.querySelectorAll('details'))d.open=expanded.includes(d.querySelector('summary')?.textContent);
    }
    $('info').replaceChildren(sheet);
    if(page==='how'&&location.hash)$(location.hash.slice(1))?.scrollIntoView();
  }catch{
    if(viewSequence===seq&&page===document.documentElement.dataset.view)$('info').replaceChildren(el('p','sheet','Не удалось загрузить страницу. Повторите попытку.'));
  }
}
function switchView(page,push=true,hash=''){
  const seq=++viewSequence;
  const path='/'+page+(['how','results'].includes(page)?'.html':'');
  if(push&&(location.pathname!==path||location.hash!==hash))history.pushState(null,'',path+hash);
  $('chat').hidden=page!=='chat';$('detector').hidden=page!=='detector';
  $('encode').hidden=page!=='encode';
  $('info').hidden=!['how','results'].includes(page);
  document.documentElement.dataset.view=page;
  document.title=pages[page]+' · Wassermark';
  for(const a of all('nav a[data-page]')){
    a.classList.toggle('active',a.dataset.page===page);
    if(a.dataset.page===page)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
  }
  drawer(false); window.scrollTo(0,0);
  if(!$('info').hidden){
    $('info').replaceChildren(el('p','sheet','Загружаем…'));statusPage(page,seq);
  }
  if(page!=='results')statusPage('results',-1);
}
document.addEventListener('click',e=>{
  const link=e.target.closest('a');
  if(!link||e.ctrlKey||e.shiftKey||e.metaKey||e.button||link.target||link.origin!==location.origin)return;
  const page=link.dataset.page||({'/chat':'chat','/encode':'encode','/detector':'detector','/how.html':'how','/results.html':'results'})[link.pathname];
  if(!page)return;
  e.preventDefault();
  if(page==='chat'&&link.search==='?study=order'&&!running){setMode('semantic');setPayload('data');}
  if(page==='chat'&&link.search==='?study=events'&&!running)setMode('events');
  if(page==='encode'&&new URL(link.href).searchParams.has('profile'))selectProfile(new URL(link.href).searchParams.get('profile'));
  switchView(page,true,link.hash);
  if(page==='detector'&&link.search==='?example=64')load64();
  if(page==='detector'&&link.search==='?example=panel')loadTileExample();
  if(page==='detector'&&link.search==='?example=archive')openArchive();
  if(page==='detector'&&link.search==='?example=paper')openPaper();
  if(page==='detector'&&link.search==='?example=numbers')openArchive('payloads');
  if(page==='detector'&&link.search==='?example=list')loadExample(true);
});
setInterval(()=>{if(!document.hidden)statusPage('results',viewSequence);},45000);
function drawer(show){$('controls').classList.toggle('open',show);$('shade').hidden=!show;
  $('open-settings').setAttribute('aria-expanded',String(show));}
$('open-settings').onclick=()=>drawer(true);
$('close-settings').onclick=$('shade').onclick=()=>{drawer(false);$('open-settings').focus();};
window.addEventListener('keydown',e=>{if(e.key==='Escape')drawer(false);});
window.addEventListener('popstate',readPage);
readPage();
for(let i=0;i<=15;i++)$('code').add(new Option(String(i),String(i)));
$('code').value='10';
const hasData=()=>document.querySelector('input[name=payload]:checked').value==='data';
function setPayload(value){
  document.querySelector('input[name=payload][value="'+value+'"]').checked=true;
  update();
}
function settings(){
  const channel=mode();
  if(channel==='plain')return {channel};
  if(channel==='words'){
    if(!hasData()&&$('presence-method').value!=='words')
      return {channel:$('presence-method').value,number:null,bits:0};
    if(hasData()&&$('width').value!=='1'){
      const bits=Number($('width').value),v=$('word-number').value;
      if(!/^[0-9]+$/.test(v)||Number(v)>=2**bits)throw new Error('Введите целое число от 0 до '+(2**bits-1)+'.');
      return {channel:$('reader').value,number:Number(v),bits};
    }
  }
  const number=hasData()?Number($(channel==='words'?'bit':'code').value):null;
  return {channel,number};
}
function update(){
  const type=mode();
  for(const node of all('input[name=channel], [data-mode]'))node.disabled=!!running;
  for(const node of all('[data-mode]'))node.setAttribute('aria-pressed',String(node.dataset.mode===type));
  const data=hasData();
  $('payload-fields').hidden=type==='plain';
  document.querySelector('.mobile-payload').hidden=type==='plain';
  for(const node of all('[data-payload]'))node.setAttribute('aria-pressed',String((node.dataset.payload==='data')===data));
  $('only-tip').hidden=data;
  $('word-fields').hidden=type!=='words'||!data;
  $('code-fields').hidden=type!=='semantic'||!data;
  const lesson=['geography','chemistry'].includes($('event-profile').value);
  const events=type==='events',width=$('width').value, many=width!=='1';
  $('model-group').hidden=events;
  $('presence-fields').hidden=type!=='words'||data;
  $('single-bit').hidden=many;$('many-bits').hidden=!many;
  $('number-label').textContent='Число от 0 до '+(width==='8'?255:65535);
  $('wide-order').hidden=type!=='semantic';
  $('send-form').hidden=events;$('event-form').hidden=!events;
  $('start-chat').hidden=events;$('start-events').hidden=!events;
  $('event-value').hidden=$('event-format').hidden=!data;
  $('event-submit').textContent=data?'Скрыть данные':'Поставить метку';
  if(events&&typeof refreshEvent==='function')refreshEvent();
  $('welcome-title').textContent=events?(data?(lesson?'Скрыть до 16 бит':'Скрыть до 64 бит'):'Только метка'):'Спросите у модели';
  $('welcome-tip').textContent=events?(data?(lesson?'Введите две латинские буквы, одну русскую или число до 65 535.':'Введите до четырёх русских или восьми латинских букв.'):'Составим учебное задание без скрытого сообщения.'):
    type==='plain'?'Обычный ответ без водяного знака.':
    data?(type==='words'?(many?'Пробуем передать '+width+' бит в связном ответе.':'Передайте один бит через выбор слов.'):'Передайте число от 0 до 15 в порядке идей.'):
      (type==='words'?'Метка в обычном ответе без скрытого сообщения.':'Метка в порядке независимых идей без скрытого сообщения.');
  $('manual').hidden=events;
  $('manual').disabled=type==='plain'||!!running;
  $('manual').textContent='Пометить свой текст';
  if(!running)$('chat-tip').textContent=events?'Задание составляет алгоритм по шаблону. Сообщение доступно каждому с этим детектором.':'Модели могут ошибаться. Не вводите личные данные.';
  $('bits').textContent=$('code').value===''?'····':binary($('code').value);
  $('mode-note').textContent={
    events:lesson?'До 16 бит в выборе учебных примеров.':'До 64 бит в заказах, панно или маршруте. В химии и географии до 16 бит.',
    words:'Модель пишет связный ответ. Короткого текста может не хватить для обнаружения метки.',
    semantic:'Модель предложит независимые идеи. Метку несёт их порядок.',
    plain:'Ответ модели без изменений. Используйте его как контроль.'
  }[type];
  $('current-mode').textContent={events:$('event-profile').selectedOptions[0].textContent,words:'Текст',semantic:'Список',plain:'Без метки'}[type];
  $('current-model').textContent=events?'Учебный сюжет':initialModels[selected]||'Модель';
  $('model-note').textContent=selected==='fast'?'Для русского запроса используем перевод на английский и обратно. Черновик виден в процессе.':
    selected==='ar'?'Быстрая малая модель. Может ошибаться в фактах и русском языке.':'Локальная генерация. Первый ответ может занять больше времени.';
  const label=type==='plain'?'Без метки':!data?'Только метка · '+(type==='words'?'текст':'список'):
    type==='words'?(many?width+' бит · '+$('word-number').value:'Бит '+$('bit').value+' в выборе слов'):'Код '+$('code').value+' в порядке списка';
  $('summary').replaceChildren(icon(type==='semantic'?'list':type==='plain'?'message':'scan',16),label);
  $('question').placeholder=type==='semantic'?'Задайте тему для 12 независимых пунктов…':'Напишите сообщение…';
  $('send').disabled=!running&&!selected;
}
$('payload-mode').onchange=$('code').onchange=$('bit').onchange=$('reader').onchange=$('presence-method').onchange=update;
$('word-number').oninput=update;
$('width').onchange=()=>{
  if($('width').value==='64'){$('width').value='1';$('event-profile').value='events';$('event-profile').onchange();setMode('events');drawer(false);$('event-value').focus();return;}
  update();
};
$('modes').onchange=()=>{if(mode()==='events')setPayload('data');else update();};
function setMode(m){
  document.querySelector('input[name=channel][value="'+m+'"]').checked=true;
  if(m==='events')setPayload('data');else update();
}
all('[data-mode]').forEach(node=>node.onclick=()=>setMode(node.dataset.mode));
all('[data-payload]').forEach(node=>node.onclick=()=>setPayload(node.dataset.payload));
$('summary').onclick=()=>{
  if(matchMedia('(max-width:850px)').matches)drawer(true);
  if(mode()==='plain')document.querySelector('input[name=channel]:checked').focus();
  else if(!hasData())document.querySelector('input[name=payload]:checked').focus();
  else $(mode()==='words'?($('width').value==='1'?'width':'word-number'):'code').focus();
};
function renderModels(){
  const root=$('models'); root.replaceChildren();
  if(!selected||!models.some(m=>m.id===selected))selected=models.find(m=>!m.failed)?.id||'';
  for(const m of models){
    const row=el('label','model'), info=el('div'), ctl=el('input');ctl.type='radio';ctl.name='model';ctl.value=m.id;
    ctl.checked=selected===m.id;
    ctl.onchange=()=>{selected=m.id;update();};
    const kind=m.id==='fast'?'Диффузионная':'Авторегрессионная';
    info.append(el('span','name',m.name),el('small','',m.failed?'Ошибка загрузки':kind+(m.loading?' · запуск':'')));
    row.append(icon(m.id==='fast'?'fast':'ar',21),info,ctl);
    root.append(row);
  }
  update();
}
async function status(){
  try{
    const live=await request('live');
    if(JSON.stringify(live.models)!==JSON.stringify(models)){models=live.models;renderModels();}
    $('connection').textContent='Локально';$('connection').parentElement.classList.remove('off');
  }catch{
    $('connection').textContent='Нет связи';$('connection').parentElement.classList.add('off');
  }
}
if(study){setMode('semantic');setPayload('data');}
update();status();setInterval(()=>{if(!document.hidden)status();},11000);
function grow(){
  const q=$('question');q.style.height='auto';q.style.height=Math.min(160,q.scrollHeight)+'px';
}
$('question').oninput=grow;
all('.starters button').forEach(b=>b.onclick=()=>{
  if(b.dataset.kind==='events'){
    $('event-profile').value='events';$('event-profile').onchange();setMode('events');$('event-format').value='utf8';$('event-value').value='парк';refreshEvent();$('event-value').select();return;
  }
  if(b.dataset.kind==='semantic'){setMode('semantic');setPayload('data');}else if(mode()==='semantic')setMode('words');$('question').value=b.dataset.start;grow();$('question').focus();
});
function scrollFeed(){$('feed').scrollTop=$('feed').scrollHeight;}
function toBottomIfNear(){
  const n=$('feed'); if(n.scrollHeight-n.clientHeight-n.scrollTop<170)scrollFeed();
}
async function copyText(text){
  try{await navigator.clipboard.writeText(text);notice('Текст скопирован');return;}
  catch{
    const box=el('textarea');box.value=text;box.style.position='fixed';box.style.opacity='0';document.body.append(box);box.select();
    const copied=document.execCommand('copy');box.remove();notice(copied?'Текст скопирован':'Выделите ответ и скопируйте вручную');
  }
}
function addRow(kind,name,text=''){
  $('welcome').hidden=true;
  const row=el('article','msg '+kind);
  if(kind==='assistant'){
    const head=el('div','msg-head'),image=el('img');image.src='/lab/mark.svg';image.alt='';
    head.append(image,name);row.append(head);
  }
  const body=el('div','text',text);row.append(body);$('messages').append(row);scrollFeed();
  return {row,body};
}
function finishRow(msg,out){
  msg.body.textContent=out.text;
  let label='Без метки';
  if(['words','tokens'].includes(out.channel))label=out.number===null?'Метка обнаружена · без данных':'Детектор прочитал '+out.number+' по выбору слов';
  if(out.channel==='semantic')label='Порядок '+out.count+' пунктов'+(out.number===null?' · только метка':' · код '+out.number);
  if(['events','experiment','studio','tiles','lesson'].includes(out.channel))
    label=out.bits?'Детектор прочитал '+out.bits+' бит · '+(out.utf8??out.decimal??out.number):'Метка обнаружена · без данных';
  const a=el('div','status-line '+(out.warning?'warn':out.channel==='plain'?'':'good'));
  a.append(icon(out.warning?'warn':out.channel==='plain'?'message':'check',16),out.warning?out.warning:label);
  msg.row.append(a);
  const metrics=[];
  if(out.seconds)metrics.push('Генерация '+elapsed(out.seconds));
  if(out.ms!==undefined&&out.channel!=='plain')metrics.push('метка '+ms(out.ms));
  if(metrics.length)msg.row.append(el('p','stats',metrics.join(' · ')));
  const acts=el('div','msg-actions');
  acts.append(button('Проверить','scan','chip',()=>inspect(out.text,out.reader||'auto')),button('Копировать','copy','copy',()=>copyText(out.text)));
  if(out.channel==='semantic'){
    acts.append(button('Сменить число','refresh','copy',()=>changeCode(out)));
    const link=el('a','copy','Как это работает');link.href='/how.html#order';
    acts.append(link);
  }
  if(out.channel==='tiles')acts.append(tryDrawingEdit(out));
  if(out.channel==='lesson'&&out.change)acts.append(tryOmission(out));
  msg.row.append(acts);scrollFeed();
}
let recodeSource='';
function changeCode(out){
  const number=$('recode-number');
  recodeSource=out.text;
  number.replaceChildren();
  for(let n=0;n<16;n++)if(out.number!==n)number.add(new Option(n+' · '+binary(n), String(n)));
  if(out.number!==null)number.add(new Option('Только метка',''));
  number.value=String(out.number===null?10:(out.number+1)%16);
  message('recode-error');
  $('recode').showModal();
}
$('quit-recode').onclick=()=>$('recode').close();
$('recode').onclose=()=>{recodeSource='';};
$('recode-form').onsubmit=async e=>{
  e.preventDefault();
  const btn=e.submitter,src=recodeSource,value=$('recode-number').value;
  if(btn)btn.disabled=true;
  try{
    const out=await request('mark',{text:src,channel:'semantic',number:value===''?null:Number(value)});
    if(!$('recode').open||src!==recodeSource)return;
    $('recode').close();
    finishRow(addRow('assistant','Те же пункты в новом порядке'),out);
  }catch(err){message('recode-error',human(err));}
  finally{if(btn)btn.disabled=false;}
};
function busy(value){
  for(const node of all('input[name=channel], [data-mode]'))node.disabled=value;
  $('send').replaceChildren(icon(value?'stop':'send',20));
  $('send').title=value?'Остановить':'Отправить';
  $('send').setAttribute('aria-label',$('send').title);
  $('send').classList.toggle('stop',value);$('reset').disabled=value;
  $('question').readOnly=value;$('manual').disabled=value||mode()==='plain';
  $('chat-tip').textContent=value?'Вы можете остановить генерацию. Настройки применятся к следующему запросу.':'Модели могут ошибаться. Не вводите личные данные.';
}
$('reset').onclick=()=>{
  if(running)return;
  historyRows=[];$('messages').replaceChildren();$('welcome').hidden=false;
  $('question').value='';$('event-value').value='';
  message('chat-alert');grow();update();$(mode()==='events'?'event-value':'question').focus();
};
$('question').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!running)$('send-form').requestSubmit();}};
$('send-form').onsubmit=async e=>{
  e.preventDefault();
  if(running){running.abort();return;}
  const q=$('question').value.trim(), id=selected, title=initialModels[id];
  message('chat-alert');
  if(!q){$('question').focus();return;}
  let conf;
  try{conf=settings();}catch(err){message('chat-alert',human(err));if(matchMedia('(max-width:850px)').matches)drawer(true);return;}
  const messages=historyRows.slice(-4).concat({role:'user',content:q});
  const data={...conf,model:id,messages,as_list:conf.channel==='semantic'};
  const isTranslation=id==='fast'&&hasCyrillic(q);
  const control=new AbortController();running=control;busy(true);
  $('question').value='';grow();
  addRow('user','',q);
  const msg=addRow('assistant',title), working=el('div','loading','Запуск модели…');
  msg.row.append(working);scrollFeed();
  let phase='Подготовка',result,frac=0;const start=performance.now();
  function report(){working.textContent=phase+' · '+Math.round((performance.now()-start)/1000)+' с';}
  const tick=setInterval(report,500);
  function event(item){
    if(item.type==='error')throw new Error(item.detail);
    if(item.type==='phase')phase=({load:'Загружаем модель',generate:'Модель готовит ответ',start:'Запуск модели',finish:'Завершаем',mark:'Ставим метку'})[item.phase];
    if(item.type==='partial'){
      frac=item.fraction;
      phase=isTranslation?(frac<.08?'Переводим вопрос':frac<.89?'Английский черновик':'Переводим ответ'):id==='fast'?'Заполняем пропуски':'Пишем ответ';
      if(item.text)msg.body.textContent=item.text;
      toBottomIfNear();
    }
    if(item.type==='answer')result=item;
    report();
  }
  try{
    const r=await request('chat',data,control.signal),reader=r.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer='';
    for(;;){
      const block=await reader.read();if(block.done)break;
      buffer+=block.value;const lines=buffer.split('\n');buffer=lines.pop();
      for(const line of lines)if(line.trim())event(JSON.parse(line));
    }
    if(buffer.trim())event(JSON.parse(buffer));
    if(!result)throw new Error('Поток остановился до окончания ответа.');
    working.remove();finishRow(msg,result);
    if(isTranslation)msg.row.append(el('p','stats','Кириллица · OPUS-MT → Fast-dLLM → OPUS-MT'));
    historyRows=messages.concat({role:'assistant',content:result.text.slice(0,2450)});
    scrollFeed();
  }catch(err){
    working.remove();
    const stopped=err.name==='AbortError'||control.signal.aborted;
    msg.row.append(el('p','status-line warn',stopped?'Остановлено. Черновик без метки.':human(err)));
    msg.row.append(button('Вернуть запрос','refresh','copy',()=>{$('question').value=q;grow();$('question').focus();}));scrollFeed();
  }finally{clearInterval(tick);running=null;busy(false);update();}
};
$('manual').onclick=()=>{
  if(running)return;
  drawer(false);
  if(mode()==='words'&&(!hasData()||$('width').value!=='1')){
    selectProfile('prose');
    setStudioMessage(hasData()?'decimal':'only',hasData()?$('word-number').value:'');
    switchView('encode');return;
  }
  $('manual-note').textContent=mode()==='semantic'?'Вставьте от 8 до 24 пунктов, по одному в каждой строке. '+$('summary').textContent+'.':
                        (hasData()?'Попробуем передать бит через выбор слов. ':'Поставим метку без дополнительного числа. ')+'Для примера подготовлены редакторские варианты. Для произвольного текста замен может не хватить.';
  message('manual-alert');$('manual-modal').showModal();
};
$('quit-manual').onclick=()=>$('manual-modal').close();
$('fill-example').onclick=async()=>{
  try{$('source').value=mode()==='semantic'?sample:(await request('example')).text;}
  catch(err){message('manual-alert',human(err));}
};
$('manual-form').onsubmit=async e=>{
  e.preventDefault();message('manual-alert');const btn=e.submitter;
  if(btn)btn.disabled=true;
  try{
    if(!$('source').value.trim())throw new Error('Вставьте текст или загрузите пример.');
    const answer=await request('mark',{...settings(),text:$('source').value});
    $('manual-modal').close();
    finishRow(addRow('assistant','Свой текст'),answer);
  }catch(err){message('manual-alert',human(err));}
  finally{if(btn)btn.disabled=false;}
};
function inspect(text,kind='auto'){
  switchView('detector');checkKind(kind);setInspection(text,true);verify(true);
}
function displayNumber(value){
  if(value<1e-5)return value.toExponential(2).replace('.',',').replace('e-',' × 10⁻').replace(/(?<=⁻)\d+$/,s=>[...s].map(d=>'⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)]).join(''));
  return num(value,6);
}
function empty(text='Здесь появится результат',tip='Узнаем, есть ли метка и какие данные удалось прочитать.'){
  const wrap=el('div','empty');
  wrap.append(icon('scan',36),el('strong','',text),el('p','',tip));
  $('result').replaceChildren(wrap);$('milliseconds').textContent='';
  $('plot').hidden=true;
}
function showPlot(values){
  const max=Math.max(.15,...values.map(v=>Math.abs(v)));
  const graph=svg('svg',{viewBox:'0 0 360 110',role:'img','aria-label':'Вклад каждого пункта в статистику сигнала'});
  const w=360/values.length;
  graph.append(svg('path',{d:'M0 47H360',stroke:'#c3cfca'}));
  values.forEach((v,i)=>{
    const h=Math.abs(v)/max*44;
    const rect=svg('rect',{x:i*w+w*.155,width:w*.69,y:v>0?47-h:47,height:Math.max(h,.8),rx:2,fill:v>=0?'#22957e':'#c99048'});
    const title=svg('title',{});title.textContent='Пункт '+(i+1)+' · '+num(v,3);rect.append(title);graph.append(rect);
    if(values.length<=18||i%2===0){
      const label=svg('text',{x:(i+.5)*w,y:106,fill:'#627770','font-size':11,'text-anchor':'middle'});
      label.textContent=String(i+1);graph.append(label);
    }
  });
  const box=$('plot');
  box.hidden=false;
  box.replaceChildren(el('h3','','Вклад пунктов в оценку'),graph,el('p','small','Зелёные столбцы усиливают статистический сигнал, охристые ослабляют. Точное совпадение порядка проверяется отдельно.'));
}
function result(out){
  const body=$('result');body.replaceChildren();$('plot').hidden=true;
  $('milliseconds').textContent=ms(out.ms);
  const warn=out.ambiguous;
  const h=el('div','result-status '+(warn?'caution':out.detected?'':'missed'));
  if(out.known){
    h.className='result-status caution';
    h.append(icon('warn',26),'Наличие метки не проверялось');
  }else if(out.channel==='index'&&out.detected){
    h.append(icon('checked',26),'Метка в указателе слов');
  }else h.append(icon(warn?'warn':out.detected?'checked':'negative',26),out.detected?'Метка обнаружена':'Метка не обнаружена');
  body.append(h);
  const explain=text=>body.append(el('p','explanation',text));
  const metrics=el('div','metrics');
  const metric=(k,v)=>{const a=el('div','metric');a.append(el('span','',k),el('span','',v));metrics.append(a);};
  const payload=(title,value)=>{const p=el('div','payload');p.append(el('div','',title),el('strong','',value));body.append(p);};
  if(out.known){
    if(out.decoded){
      payload('Возможное сообщение',String(out.utf8??out.decimal));
      metric('HEX',out.hex.toUpperCase());
      explain('Формат должен быть известен заранее. Случайный текст тоже может дать значение.');
    }else explain('Для этого формата не удалось извлечь данные.');
  }else if(['studio','events','experiment','prose','index','tiles','lesson'].includes(out.channel)){
    extendedResult(out,body,payload,metric,explain);
  }else if(out.channel==='words'||out.channel==='tokens'){
    if(out.detected){
      if(out.ambiguous)explain('Метка обнаружена, значение не подтверждено.');else if(out.number!==null)payload(out.number<2?'Прочитанный бит':'Прочитанное число',String(out.number));
      else explain('Метка без дополнительного числа.');
      explain(out.channel==='words'?'В тексте найдено заданное сочетание слов. Регистр и оформление не влияют на проверку.':
        out.number===null?'Обнаружена статистическая закономерность в выборе слов. Возможны случайные совпадения.':
                         'По выбору слов детектор восстановил один бит. Это статистический сигнал, возможна ошибка.');
    }else{
      explain(out.count<8?'Для проверки нужно хотя бы восемь слов. В столь коротком ответе недостаточно сигнала.':'В тексте не удалось уверенно обнаружить метку. Это может быть ответ без метки, слишком короткий текст или результат правок.');
    }
    metric('Слов в тексте',out.count);
    if(out.channel==='tokens'){metric('Фрагментов слов',out.units);metric('Общая p-оценка',displayNumber(out.p));metric('Порог',displayNumber(out.alpha));}
    else metric('Способ','Выбор формулировок');
  }else if(out.channel==='semantic'){
    if(out.detected){
      if(out.ambiguous)explain('Несколько кодов дают один и тот же порядок. Данные не определены.');
      else if(out.number===null)explain('Обнаружена метка без дополнительного числа.');
      else payload('Код из 4 бит',out.number+'  ·  '+binary(out.number));
      explain(out.exact?'Расположение пунктов точно совпадает с оптимальным для одного из проверенных кодов. Это не гарантирует неизменность слов.':
        'Статистическое совпадение. После правок возможно ошибочное чтение числа.');
    }else explain('Сигнал ниже порога. Список мог измениться или быть без метки. Детектор воздержался от чтения числа.');
    metric('Способ','Порядок пунктов · H8');metric('Пунктов',out.count);
    metric('Проверено вариантов',out.tested);metric('Общая p-оценка',displayNumber(out.p));metric('Порог',displayNumber(out.alpha));
    showPlot(out.contributions);
  }else{
    if(out.reason)explain(out.reason==='conflict'?'Проверки дали разные значения. Чтение отменено.':out.reason);explain('Детектор ищет метки этого приложения. По отсутствию сигнала нельзя установить авторство.');
  }
  if(metrics.childNodes.length)body.append(metrics);
}
function updateInspector(){
  const v=$('inspect').value;
  const n=v.split(/\r?\n/).filter(s=>s.trim()).length;
  $('meta').textContent='Символов '+[...v].length+' · строк '+n;
  $('verify').disabled=!v.trim();
  for(const b of all('[data-edit]')){
    const name=b.dataset.edit;
    if(name==='drop'||name==='shuffle')b.hidden=n<5;
    if(name==='reverse')b.hidden=!orderSentences(v).length;
    if(name==='translate')b.textContent=hasCyrillic(v)?'Перевести на английский':'Перевести на русский';
    b.disabled=name==='restore'?(!originals||v===originals):name==='drop'?n<8:name==='shuffle'?n<2:!v.trim();
  }
}
function setInspection(text,original=false){
  clearTimeout(autoTimer);verifyRun++;$('inspect').value=text;
  if(original){originals=text;}
  showOriginal(text);
  checkedText='';message('det-alert');updateInspector();empty();
}
async function verify(move=false){
  clearTimeout(autoTimer);const text=$('inspect').value;
  if(!text.trim()){empty();return;}
  const id=++verifyRun;
  message('det-alert');$('verify').disabled=true;$('milliseconds').textContent='Проверяем…';
  try{
    const out=await request('detect',inspectionRequest(text));
    if(id!==verifyRun||text!==$('inspect').value)return;
    checkedText=text;result(out);
    if(move&&matchMedia('(max-width:850px)').matches)$('panel').scrollIntoView({block:'start',behavior:'smooth'});
  }catch(err){if(id===verifyRun){empty();message('det-alert',human(err));}}
  finally{if(id===verifyRun)updateInspector();}
}
$('verify').onclick=()=>verify(true);
$('check-kind').onchange=()=>{
  const kind=$('check-kind').value;
  checkKind(kind);
  if(['archive','payloads'].includes(kind)){openArchive(kind);return;}
  if($('inspect').value.trim())verify(false);
};
$('inspect').oninput=e=>{
  const v=$('inspect').value;verifyRun++;clearTimeout(autoTimer);message('det-alert');
  if(!originals||e.inputType==='insertFromPaste'||!v.trim())originals=v;
  showOriginal(v);if(checkedText!==v)empty();
  updateInspector();if(v.trim())autoTimer=setTimeout(()=>verify(false),390);
};
$('clear').onclick=()=>{checkKind('auto');setInspection('',true);$('inspect').focus();};
$('paste').onclick=async()=>{
  try{
    const value=await navigator.clipboard.readText();
    if(!value)throw new Error('empty');
    if(value.length>24000){message('det-alert','Текст слишком длинный. Вставьте до 24 000 символов.');return;}
    setInspection(value,true);verify(true);
  }catch{$('inspect').focus();message('det-alert','Вставьте текст вручную с помощью Ctrl+V или ⌘V.');}
};
function checkKind(value){
  $('check-kind').value=value;readerSettings(value);
}
async function loadExample(list){
  const btn=list?$('example-list'):$('example');btn.disabled=true;
  try{
    const out=await request('mark',list?{text:sample,channel:'semantic',number:10}:
      {text:(await request('example')).text,channel:'words',number:1});
    checkKind(list?'semantic':'words');setInspection(out.text,true);verify(true);
  }catch(err){message('det-alert',human(err));}
  finally{btn.disabled=false;}
}
$('example').onclick=()=>loadExample(false);
$('example-list').onclick=()=>loadExample(true);
all('[data-edit]').forEach(b=>b.onclick=()=>{
  const how=b.dataset.edit;
  let v=$('inspect').value,lines=v.split(/\r?\n/).filter(s=>s.trim());
  if(how==='translate'){translateText(v,b);return;}
  if(how==='reverse'){
    const parts=orderSentences(v).reverse();
    v=v.replace(orderPattern,()=>parts.shift());
  }else if(how==='clean'){
    v=lines.map(line=>(line.toLowerCase().replace(/ё/g,'е').match(/[а-я]+|[a-z]+/gu)||[]).join(' ')).join('\n');
    if($('check-kind').value==='auto'&&lines.length>=5&&/^[•*–—-] /m.test($('inspect').value))checkKind('semantic');
  }else if(how==='change'){
    const before=v;
    if(orderSentences(v).length)v=v.replace(orderPattern,line=>line.replace(/^\p{L}+/u,hasCyrillic(line)?'Клиент':'Someone'));
    else v=v.replace(/(\s)([а-яёa-z]{3,})/iu,(match,prefix,word)=>prefix+(hasCyrillic(v)?(word==='пример'?'опыт':'пример'):(word==='sample'?'case':'sample')));
    if(v===before)v+=' Пример.';
  }else if(how==='drop'){
    const drop=[.16,.5,.83].map(f=>Math.floor(f*lines.length));
    v=lines.filter((_,i)=>!drop.includes(i)).join('\n');
  }else if(how==='shuffle'){
    for(let i=lines.length-1;i>0;i--){const j=Math.floor(Math.random()*(i+1));[lines[i],lines[j]]=[lines[j],lines[i]];}
    v=lines.join('\n');
  }else if(how==='restore')v=originals;
  setInspection(v);verify(false);
});
