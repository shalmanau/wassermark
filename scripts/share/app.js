const $=id=>document.getElementById(id)
const text=$('text'), msg=$('message'), edits=$('edits')
let article,ready=false,busy=false,worker
function status(note,error=false){
  $('status').textContent=note
  $('status').classList.toggle('error',error)
}
function update(){
  const original=article && text.value===article.text
  const size=new TextEncoder().encode(msg.value).length
  $('bytes').textContent=size+' из 4 байт'
  $('bytes').classList.toggle('error',size>4)
  $('count').textContent=(text.value.match(/[\p{L}\p{N}]+/gu)||[]).length+' слов'
  $('hint').textContent=original?'Спрятать сообщение можно в этой статье. Для чтения вставьте любой текст из Wassermark.':'Здесь можно извлечь сообщение. Для записи верните исходную статью.'
  $('hide').disabled=busy||!ready||!original||!msg.value.trim()||size>4
  $('read').disabled=busy||!ready||!text.value.trim()
  $('copy').disabled=busy||!text.value
  $('clear').disabled=busy||!text.value
  $('reset').hidden=!!original||!article
  $('reset').disabled=busy
  msg.readOnly=text.readOnly=busy
}
function replaceText(s){
  text.value=s;text.scrollTop=0;msg.value='';edits.hidden=true;update()
  if(ready)status('')
}
$('about').onclick=()=>$('info').showModal()
$('reset').onclick=()=>replaceText(article.text)
$('clear').onclick=()=>{replaceText('');text.focus()}
text.oninput=()=>{edits.hidden=true;msg.value='';update();if(ready)status('')}
msg.oninput=()=>{update();if(ready)status($('bytes').classList.contains('error')?'Сообщение длиннее 4 байт. Кириллическая буква обычно занимает 2 байта.':'',true)}
$('copy').onclick=async()=>{
  try{await navigator.clipboard.writeText(text.value);status('Текст скопирован.')}
  catch{ text.select();status('Текст выделен. Скопируйте его вручную.') }
}
function submit(action){
  busy=true;update()
  if(action==='read')msg.value=''
  status(action==='read'?'Читаю сообщение…':'Подбираю правки…')
  worker.postMessage({action,text:action==='read'?text.value:JSON.stringify(article),message:msg.value})
}
$('hide').onclick=()=>submit('write')
$('read').onclick=()=>submit('read')
function fail(){busy=ready=false;update();status('Не удалось загрузить инструмент. Обновите страницу.',true)}
function receive({data}){
  busy=false
  if(data.failure)return fail()
  if(data.ready){ready=true;status(article?'':'Статья недоступна. Можно проверить свой текст.',!article)}
  else if(data.error)status(data.error,true)
  else if(data.text){
    replaceText(data.text)
    edits.hidden=false
    edits.querySelector('summary').textContent='Посмотреть правки ('+data.changes.length+')'
    const list=edits.querySelector('ul')
    list.replaceChildren()
    for(const [a,b] of data.changes){
      const li=document.createElement('li'),old=document.createElement('del'),next=document.createElement('ins')
      old.textContent=a;next.textContent=b;li.append(old,' → ',next);list.append(li)
    }
    status('Готово. Поле сообщения очищено. Нажмите «Извлечь» или отправьте текст другу.')
  }else{msg.value=data.message;status('Сообщение извлечено.')}
  update()
}
async function start(){
  try{
    const r=await fetch('./article.json')
    if(r.ok){article=await r.json();if(!text.value)replaceText(article.text)}
  }catch{}
  worker=new Worker('./worker.js');worker.onmessage=receive;worker.onerror=fail
}
start().catch(fail)
