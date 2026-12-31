(async()=>{
  importScripts('./runtime/pyodide.js')
  const [py, response] = await Promise.all([loadPyodide({indexURL:new URL('./runtime/',self.location.href).href}),fetch('./codec.zip')])
  if(!response.ok) throw Error()
  py.unpackArchive(await response.arrayBuffer(),'zip')
  py.runPython('from demo import run')
  const run=py.globals.get('run')
  self.onmessage=({data})=>{
    try{postMessage(JSON.parse(run(data.action,data.text,data.message)))}
    catch(e){postMessage({error:'Не удалось обработать этот текст. Попробуйте другую версию.'})}
  }
  postMessage({ready:true})
})().catch(()=>postMessage({failure:true}))
