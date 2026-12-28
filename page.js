/* Each public visitor can return to their own authenticated port 3000.
   A supplied fragment is browser-local. Never publish an instance address. */
(() => {
  const local=['localhost','127.0.0.1','0.0.0.0'].includes(location.hostname)||
    location.hostname.endsWith('.chatgpt.site');
  if(local){
    if(location.pathname==='/'||location.pathname==='/index.html')location.replace('/chat');
    if(location.pathname==='/chat.html')location.replace('/chat');
    if(location.pathname==='/detector.html')location.replace('/detector');
    return;
  }
  document.documentElement.classList.add('public');
  const storage='wassermark:personal-preview:v1';
  const suffix='--3000--preview.chatgpt.site';
  const host=/^[a-f0-9]{32}$/;
  const input=new URLSearchParams(location.hash.slice(1)).get('preview');
  let session='';
  try{session=localStorage.getItem(storage)||'';}catch{}
  if(input&&host.test(input)){
    session=input;
    try{localStorage.setItem(storage,session);}catch{}
    history.replaceState(null,'',location.pathname+location.search);
  }
  if(!host.test(session))session='';
  function url(path){return 'https://'+session+suffix+path;}
  function start(){
    document.querySelectorAll('a[href^="/chat"],a[href^="/detector"]').forEach(a=>{
      const path=a.pathname;
      if(!['/chat','/detector'].includes(path))return;
      a.setAttribute('href',session?url(path)+a.search+a.hash:path.slice(1)+'.html'+a.search+a.hash);
      if(session)a.setAttribute('referrerpolicy','no-referrer');
    });
    const form=document.querySelector('[data-connect]');
    if(form){
      const target=form.dataset.connect;
      if(session){
        const matched=document.getElementById('connected');
        matched.hidden=false;
        matched.href=url(target);
      }
      form.addEventListener('submit',e=>{
        e.preventDefault();
        const error=document.getElementById('connect-error');
        try{
          const source=new URL(form.elements.preview.value);
          const id=source.hostname.slice(0,-suffix.length);
          if(source.protocol!=='https:'||source.hostname!==id+suffix||!host.test(id)||source.port||
             source.username||source.password)throw Error('wrong preview');
          session=id;
          try{localStorage.setItem(storage,session);}catch{}
          location.assign(url(target));
        }catch{
          error.hidden=false;
          error.textContent='Подойдёт ссылка из HTTP Preview для порта 3000 в этом проекте.';
        }
      });
    }
  }
  if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',start);
  else start();
})();
