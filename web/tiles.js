'use strict';
// A single numeric reading drives the two diagrams. Never look up or retain a previous message.
const tileNames = ['круг','квадрат','треугольник','звезда'];
const inkNames = ['красный','зелёный','синий','жёлтый'];
const compassNames = ['север','восток','юг','запад'];
const tilePalette = ['#d14e47','#148060','#2578be','#da9719'];

function correctedSteps(out){
  const indices=new Set();
  for(const c of out.corrections){
    if(c.op!=='remove'&&c.positions.length===1)indices.add(c.positions[0]);
  }
  return indices;
}
function patchText(out,c){
  const trail=out.profile==='trail';
  const field=[trail?'длина':'количество','цвет',trail?'направление':'форма'][c.role];
  const value=n=>[String(n+2),inkNames[n],(trail?compassNames:tileNames)[n]][c.role];
  if(c.op==='gaps'){
    const what=c.missing?'Восстановлены два пропущенных значения':'Убраны два лишних значения';
    return what+' ('+field+'). Точные места неизвестны. Вариантов расположения — '+c.ways+'.';
  }
  const unique=c.positions.length===1;
  const place=(trail?'Отрезок ':'Плитка ')+(c.positions[0]+1);
  if(c.op==='replace')return place+' · '+field+' · «'+value(c.before)+'» → «'+value(c.after)+'».';
  if(c.op==='remove')return 'Пропущено лишнее значение «'+value(c.before)+'» ('+field+').';
  return (unique?place+' · ':'')+'Восстановлено пропущенное значение «'+value(c.after)+'» ('+field+').';
}
function tileBoard(out){
  const board=svg('svg',{viewBox:'0 0 320 320',role:'img','aria-label':'Четыре ряда по четыре плитки с восстановленными фигурами'});
  const fixed=correctedSteps(out);
  const pts={
    2:[[26,38],[50,38]],3:[[38,24],[25,48],[51,48]],
    4:[[25,25],[51,25],[25,51],[51,51]],5:[[20,20],[56,20],[38,38],[20,56],[56,56]]
  };
  out.steps.forEach(([n,c,s],i)=>{
    const g=svg('g',{transform:'translate('+(i%4*80+2)+' '+(Math.floor(i/4)*80+2)+')'});
    const title=svg('title',{});
    title.textContent='Плитка '+(i+1)+' · '+n+' · '+inkNames[c]+' · '+tileNames[s];
    g.append(title,svg('rect',{width:76,height:76,rx:9,fill:fixed.has(i)?'#e0f6ee':'#f8faf9',
      stroke:fixed.has(i)?'#08776b':'#d7e3df','stroke-width':fixed.has(i)?2.4:1}));
    for(const [x,y] of pts[n]){
      const group=svg('g',{transform:'translate('+x+' '+y+')',fill:tilePalette[c]});
      if(s===0)group.append(svg('circle',{r:9}));
      else if(s===1)group.append(svg('rect',{x:-8,y:-8,width:16,height:16,rx:2}));
      else group.append(svg('path',{d:s===2?'M0 -10 L10 8 L-10 8Z':'M0 -11 L3 -3.4 L11 -3.4 L4.6 1.5 L6.7 9 L0 4.7 L-6.7 9 L-4.6 1.5 L-11 -3.4 L-3 -3.4Z'}));
      g.append(group);
    }
    board.append(g);
  });
  return board;
}
function walkBoard(out){
  const dir=[[0,-1],[1,0],[0,1],[-1,0]],points=[[0,0]];
  for(const [n,,d] of out.steps){
    const [x,y]=points.at(-1),[a,b]=dir[d];
    points.push([x+n*a,y+n*b]);
  }
  const axes=[0,1].map(j=>points.map(p=>p[j]));
  const [x0,y0]=axes.map(a=>Math.min(...a)),[x1,y1]=axes.map(a=>Math.max(...a));
  const unit=Math.min(23,268/Math.max(1,x1-x0),202/Math.max(1,y1-y0));
  const u=x=>160+(x-(x0+x1)/2)*unit,v=y=>124+(y-(y0+y1)/2)*unit;
  const frame=svg('svg',{viewBox:'0 0 320 248',role:'img','aria-label':'Восстановленный путь. Начало отмечено пустым кружком, финиш точкой.'});
  for(let x=x0;x<=x1;x++)frame.append(svg('line',{x1:u(x),y1:v(y0)-12,x2:u(x),y2:v(y1)+12,stroke:'#e0ebe6'}));
  for(let y=y0;y<=y1;y++)frame.append(svg('line',{x1:u(x0)-12,y1:v(y),x2:u(x1)+12,y2:v(y),stroke:'#e0ebe6'}));
  const fixed=correctedSteps(out);
  out.steps.forEach(([n,c,d],i)=>{
    const [a,b]=points[i],[x,y]=points[i+1];
    const g=svg('g',{}),title=svg('title',{});
    title.textContent='Отрезок '+(i+1)+' · '+n+' · '+inkNames[c]+' · '+compassNames[d];
    const line={x1:u(a),y1:v(b),x2:u(x),y2:v(y),'stroke-linecap':'round'};
    if(fixed.has(i))g.append(svg('line',{...line,stroke:'#0b514c','stroke-width':8}));
    g.append(title,svg('line',{...line,stroke:tilePalette[c],'stroke-width':4,opacity:.85}));
    g.append(svg('path',{d:'M0 -6 L5 4 L-5 4Z',fill:tilePalette[c],
      transform:'translate('+u((a+x)/2)+' '+v((b+y)/2)+') rotate('+(90*d)+')'}));
    frame.append(g);
  });
  frame.append(svg('circle',{cx:u(0),cy:v(0),r:6.5,stroke:'#173142','stroke-width':2,fill:'white'}),
    svg('circle',{cx:u(points.at(-1)[0]),cy:v(points.at(-1)[1]),r:4.5,fill:'#173142'}));
  return frame;
}
function showDrawing(out,parent){
  const trail=out.profile==='trail',label=trail?'Восстановленный маршрут':'Восстановленное панно';
  const box=el('figure','reading-board');
  const top=el('figcaption','',label);
  box.append(top);
  for(const change of out.corrections)box.append(el('p','word-fix',patchText(out,change)));
  if(out.corrections.length)box.append(el('p','small','Исправление касается данных. Вставленный текст не изменён.'));
  box.append(trail?walkBoard(out):tileBoard(out));
  if(trail){
    box.append(el('p','small','Пустой кружок — старт, точка — финиш. Отрезки могут совпадать.'));
    box.append(el('p','board-tally','Кратчайший путь назад в шагах — '+out.answer.shortest+'.'));
  }else{
    const tally=el('div','board-tally');
    ['Круги','Квадраты','Треугольники','Звёзды'].forEach((name,i)=>{
      const high=out.answer.winners.includes(i);
      tally.append(el(high?'strong':'span','',name+' · '+out.answer.counts[i]));
    });
    box.append(tally);
  }
  const details=el('details','board-exact');
  details.append(el('summary','',trail?'Все отрезки':'Все плитки'));
  const list=el('ol','');
  for(const [n,c,s] of out.steps)list.append(el('li','',n+' · '+inkNames[c]+' · '+(trail?compassNames:tileNames)[s]));
  details.append(list);box.append(details);
  parent.append(box);
}
function tryDrawingEdit(out){
  const edit=out.change;
  return button('Заменить «'+edit.before+'» на «'+edit.after+'»',null,'chip drawing-edit',
    ()=>inspect(edit.text,out.reader));
}
async function loadTileExample(){
  try{
    const out=await request('encode',{profile:'panel',lang:'ru',format:'utf8',value:'парк'});
    inspect(out.change.text,'auto');
  }catch(err){message('det-alert',human(err));}
}
