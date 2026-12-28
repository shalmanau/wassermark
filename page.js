(()=> {
  const local=['localhost','127.0.0.1','0.0.0.0'].includes(location.hostname)||location.hostname.endsWith('.chatgpt.site');
  if(!local)document.documentElement.classList.add('public');
  if(local&&(location.pathname==='/'||location.pathname==='/index.html'))location.replace('/chat');
})();
