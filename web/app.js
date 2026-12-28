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
function switchView(page,push=true){
  if(push&&location.pathname!=='/'+page)history.pushState(null,'','/'+page+(study?'?study=order':''));
  $('chat').hidden=page!=='chat';$('detector').hidden=page==='chat';
  document.documentElement.dataset.view=page;
  document.title=(page==='chat'?'Чат':'Детектор')+' · Wassermark';
  for(const a of all('nav a[data-page]')){
    a.classList.toggle('active',a.dataset.page===page);
    if(a.dataset.page===page)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');
  }
  drawer(false); window.scrollTo(0,0);
}
all('[data-page]').forEach(link=>link.addEventListener('click',e=>{
  if(e.ctrlKey||e.shiftKey||e.metaKey||e.button)return;
  e.preventDefault();switchView(link.dataset.page);
}));
function drawer(show){$('controls').classList.toggle('open',show);$('shade').hidden=!show;
  $('open-settings').setAttribute('aria-expanded',String(show));}
$('open-settings').onclick=()=>drawer(true);
$('close-settings').onclick=$('shade').onclick=()=>{drawer(false);$('open-settings').focus();};
window.addEventListener('keydown',e=>{if(e.key==='Escape')drawer(false);});
window.addEventListener('popstate',()=>switchView(location.pathname.endsWith('/detector')?'detector':'chat',false));
switchView(location.pathname.endsWith('/detector')?'detector':'chat',false);
for(let i=0;i<=15;i++)$('code').add(new Option(String(i),String(i)));
$('code').value='10';
function settings(){
  const conf={channel:mode()};
  if(conf.channel==='packet'){
    conf.message=$('secret').value;conf.password=$('lock').checked?$('password').value:'';
    if(new TextEncoder().encode(conf.message).length>160)throw new Error('В скрытой фразе больше 160 байт. Сократите её.');
    if($('lock').checked&&(!conf.message||conf.password.length<8))throw new Error('Введите фразу и пароль длиной не менее 8 символов.');
  }
  if(conf.channel==='semantic')conf.number=$('code').value===''?null:Number($('code').value);
  return conf;
}
function update(){
  const type=mode(),message=$('secret').value,lock=$('lock').checked;
  $('packet-fields').hidden=type!=='packet';
  $('code-fields').hidden=type!=='semantic';
  $('password-wrap').hidden=!lock;
  $('privacy').textContent=lock?'Без пароля детектор увидит только факт записи. Используйте отдельный пароль для опыта.':'Без пароля фразу прочитает любой посетитель детектора.';
  $('manual').disabled=type==='plain';
  const bytes=new TextEncoder().encode(message).length;
  $('byte-count').textContent=bytes+'/160 Б';
  $('byte-count').classList.toggle('over',bytes>160);
  $('bits').textContent=$('code').value===''?'····':binary($('code').value);
  $('mode-note').textContent={
    packet:'Метка сохраняется при копировании. Очистка специальных символов её удаляет.',
    semantic:'Модель составит список. Метка передаётся только порядком пунктов, без скрытых символов.',
    plain:'Ответ модели без изменений. Используйте его как контроль.'
  }[type];
  $('current-mode').textContent={packet:'С меткой',semantic:'В порядке',plain:'Без метки'}[type];
  $('current-model').textContent=initialModels[selected]||'Модель';
  $('model-note').textContent=selected==='fast'?'Для русского запроса используем перевод на английский и обратно. Черновик виден в процессе.':
    selected==='ar'?'Быстрая малая модель. Может ошибаться в фактах и русском языке.':'Локальная генерация. Первый ответ может занять больше времени.';
  const label={plain:'Метка выключена',packet:message?(lock?'Фраза под паролем':'Метка и скрытая фраза'):'Метка включена',
    semantic:$('code').value===''?'Список с меткой':'Код '+$('code').value+' в порядке списка'}[type];
  $('summary').replaceChildren(icon(type==='semantic'?'list':type==='plain'?'message':'scan',16),label);
  $('question').placeholder=type==='semantic'?'Задайте тему для 12 независимых пунктов…':'Напишите сообщение…';
  $('send').disabled=!running&&!selected;
}
$('modes').onchange=$('code').onchange=$('lock').onchange=$('secret').oninput=update;
function setMode(m){document.querySelector('input[value="'+m+'"]').checked=true;update();}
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
if(study){
  $('order-mode').hidden=false;
  $('mode-label').textContent='Опыт с независимыми пунктами';
  $('story').dataset.start='Предложи идеи для школьного научного проекта.';
  $('story').replaceChildren(icon('list'),'Идеи для школьного проекта',icon('arrow'));
  $('welcome').querySelector('h1').textContent='Метка в порядке пунктов';
  $('welcome').querySelector('p').textContent='Только для независимых идей, которые можно менять местами.';
  $('welcome').querySelectorAll('button:not(#story)').forEach(b=>b.hidden=true);
  setMode('semantic');
}
update();status();setInterval(()=>{if(!document.hidden)status();},11000);
function grow(){
  const q=$('question');q.style.height='auto';q.style.height=Math.min(160,q.scrollHeight)+'px';
}
$('question').oninput=grow;
all('.starters button').forEach(b=>b.onclick=()=>{
  if(study)setMode('semantic');$('question').value=b.dataset.start;grow();$('question').focus();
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
  if(out.channel==='packet')label=out.protected?'Скрытая запись под паролем':'Метка в символах · AES-GCM';
  if(out.channel==='semantic')label='Порядок '+out.count+' пунктов'+(out.number===null?' · только метка':' · код '+out.number);
  const a=el('div','status-line '+(out.warning?'warn':out.channel==='plain'?'':'good'));
  a.append(icon(out.warning?'warn':out.channel==='plain'?'message':'check',16),out.warning?'Без метки. '+out.warning:label);
  msg.row.append(a);
  const metrics=[];
  if(out.seconds)metrics.push('Генерация '+elapsed(out.seconds));
  if(out.ms!==undefined&&out.channel!=='plain')metrics.push('метка '+ms(out.ms));
  if(metrics.length)msg.row.append(el('p','stats',metrics.join(' · ')));
  const acts=el('div','msg-actions');
  acts.append(button('Проверить','scan','chip',()=>inspect(out.text)),button('Копировать','copy','copy',()=>copyText(out.text)));
  msg.row.append(acts);scrollFeed();
}
function busy(value){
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
  $('question').value='';$('password').value='';$('secret').value='';$('lock').checked=false;
  message('chat-alert');grow();update();$('question').focus();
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
    historyRows=messages.concat({role:'assistant',content:result.text.replace(/[\u{E0100}-\u{E0144}]/gu,'').slice(0,2450)});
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
  $('manual-note').textContent=mode()==='semantic'?'Вставьте от 8 до 24 пунктов, по одному в каждой строке. '+$('summary').textContent+'.':
                        'Сохраним видимый текст и добавим пакет согласно настройкам чата. Не вводите личные данные.';
  message('manual-alert');$('manual-modal').showModal();
};
$('quit-manual').onclick=()=>$('manual-modal').close();
$('fill-example').onclick=()=>{$('source').value=mode()==='semantic'?sample:'Луна отражает солнечный свет. С Земли мы видим разную часть её освещённой стороны.';};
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
function inspect(text){
  switchView('detector');setInspection(text,true);verify(true);
}
function displayNumber(value){
  if(value<1e-5)return value.toExponential(2).replace('.',',').replace('e-',' × 10⁻').replace(/(?<=⁻)\d+$/,s=>[...s].map(d=>'⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(d)]).join(''));
  return num(value,6);
}
function empty(text='Здесь появится результат',tip='Узнаем, есть ли метка и какие данные удалось прочитать.'){
  const wrap=el('div','empty');
  wrap.append(icon('scan',36),el('strong','',text),el('p','',tip));
  $('result').replaceChildren(wrap);$('milliseconds').textContent='';
  $('plot').hidden=$('unlock').hidden=true;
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
  const body=$('result');body.replaceChildren();$('unlock').hidden=true;$('plot').hidden=true;
  $('milliseconds').textContent=ms(out.ms);
  const warn=out.damaged||out.intact===false||out.ambiguous;
  const h=el('div','result-status '+(warn?'caution':out.detected?'':'missed'));
  h.append(icon(warn?'warn':out.detected?'checked':'negative',26),
    out.damaged?'Запись не читается':out.intact===false?'Запись найдена, текст изменён':out.detected?'Метка обнаружена':'Метка не обнаружена');
  body.append(h);
  const explain=text=>body.append(el('p','explanation',text));
  const metrics=el('div','metrics');
  const metric=(k,v)=>{const a=el('div','metric');a.append(el('span','',k),el('span','',v));metrics.append(a);};
  const payload=(title,value)=>{const p=el('div','payload');p.append(el('div','',title),el('strong','',value));body.append(p);};
  if(out.damaged){
    explain('Есть служебные символы, но целостность пакета не подтверждена. Его могли повредить или создать в другом экземпляре приложения.');
  }else if(out.channel==='packet'){
    explain(out.intact?'Пакет прошёл проверку AES-GCM. Видимое содержимое совпадает с тем, на которое поставили метку.':
      'Пакет подлинный, но видимый текст отличается от исходного. Содержимое пакета относится к первоначальной версии.');
    if(out.message===null){
      $('unlock').hidden=false;
      if(out.wrong_password)explain('Пароль не подошёл. Попробуйте ещё раз.');
      else explain('Скрытая фраза защищена отдельным паролем.');
    }else if(out.message)payload('Скрытая фраза',out.message);
    else explain('Текст помечен без дополнительного сообщения.');
    metric('Способ','Символы Unicode');metric('Источник записи',initialModels[out.source]||'Другая модель');
    metric('Пароль',out.protected?'Используется':'Нет');metric('Служебных символов',out.extra);
  }else if(out.channel==='semantic'&&(out.detected||study)){
    if(out.detected){
      if(out.ambiguous)explain('Несколько кодов дают один и тот же порядок. Данные не определены.');
      else if(out.number===null)explain('Обнаружена метка без дополнительного числа.');
      else payload('Код из 4 бит',out.number+'  ·  '+binary(out.number));
      explain(out.exact?'Расположение пунктов точно совпадает с оптимальным для одного из проверенных кодов. Это не гарантирует неизменность слов.':
        'Статистическое совпадение. После правок возможно ошибочное чтение числа.');
    }else explain('Сигнал ниже порога. Список мог измениться или быть без метки. Детектор воздержался от чтения числа.');
    metric('Способ','Порядок пунктов · H8');metric('Пунктов',out.count);
    metric('Проверено вариантов',out.tested);metric('Общая p-оценка',displayNumber(out.p));metric('Порог','0,01');
    showPlot(out.contributions);
  }else{
    if(study)explain(out.reason);explain('Детектор ищет метки этого приложения. По отсутствию сигнала нельзя установить авторство.');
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
    b.disabled=name==='restore'?(!originals||v===originals):name==='drop'?n<8:name==='shuffle'?n<2:!v.trim();
  }
}
function setInspection(text,original=false){
  clearTimeout(autoTimer);verifyRun++;$('inspect').value=text;
  if(original){originals=text;$('unlock-key').value='';}
  checkedText='';message('det-alert');updateInspector();empty();
}
async function verify(move=false,password=''){
  clearTimeout(autoTimer);const text=$('inspect').value;
  if(!text.trim()){empty();return;}
  const id=++verifyRun;
  message('det-alert');$('verify').disabled=true;$('milliseconds').textContent='Проверяем…';
  try{
    const out=await request('detect',{text,password});
    if(id!==verifyRun||text!==$('inspect').value)return;
    checkedText=text;result(out);
    if(move&&matchMedia('(max-width:850px)').matches)$('panel').scrollIntoView({block:'start',behavior:'smooth'});
  }catch(err){if(id===verifyRun){empty();message('det-alert',human(err));}}
  finally{if(id===verifyRun)updateInspector();}
}
$('verify').onclick=()=>verify(true);
$('unlock').onsubmit=e=>{e.preventDefault();const p=$('unlock-key').value;$('unlock-key').value='';verify(false,p);};
$('inspect').oninput=e=>{
  const v=$('inspect').value;verifyRun++;clearTimeout(autoTimer);message('det-alert');
  if(!originals||e.inputType==='insertFromPaste'||!v.trim())originals=v;
  if(checkedText!==v){$('unlock-key').value='';empty();}
  updateInspector();if(v.trim())autoTimer=setTimeout(()=>verify(false),390);
};
$('clear').onclick=()=>{setInspection('',true);$('inspect').focus();};
$('paste').onclick=async()=>{
  try{
    const value=await navigator.clipboard.readText();
    if(!value)throw new Error('empty');
    if(value.length>24000){message('det-alert','Текст слишком длинный. Вставьте до 24 000 символов.');return;}
    setInspection(value,true);verify(true);
  }catch{$('inspect').focus();message('det-alert','Вставьте текст вручную с помощью Ctrl+V или ⌘V.');}
};
$('example').onclick=async()=>{
  $('example').disabled=true;
  try{
    const out=await request('mark',study?{text:sample,channel:'semantic',number:10}:
      {text:'Луна отражает солнечный свет. С Земли мы видим разную часть её освещённой стороны.',channel:'packet',message:'Группа 7'});
    setInspection(out.text,true);verify(true);
  }catch(err){message('det-alert',human(err));}
  finally{$('example').disabled=false;}
};
all('[data-edit]').forEach(b=>b.onclick=()=>{
  const how=b.dataset.edit;
  let v=$('inspect').value,lines=v.split(/\r?\n/).filter(s=>s.trim());
  if(how==='clean'){
    const before=v;v=v.replace(/[\u{E0100}-\u{E0144}]/gu,'');
    if(v===before)notice('Служебных символов не обнаружено');
  }else if(how==='change'){
    const before=v;
    v=v.replace(/(\s)([а-яёa-z]{3,})/iu,(match,prefix,word)=>prefix+(word==='пример'?'опыт':'пример'));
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
empty();updateInspector();
