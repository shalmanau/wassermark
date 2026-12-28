(() => {
  const local = ['127.0.0.1','localhost','0.0.0.0'].includes(location.hostname) ||
    location.hostname.endsWith('.chatgpt.site');
  if (!local) return;
  const show = () => {
    const target=document.querySelector('[data-live-nav]');
    if (target) target.hidden=false;
  };
  show();
  document.addEventListener('journal-updated',show);
})();
