'use strict';
const $ = id => document.getElementById(id);
const {frames, truth, cones} = replay;
const last = frames.length - 1, duration=frames[last].time;
let observation=0, inspectedFrame=-1;
const buttonNames={burst:['Repeated swaps','連續誤配'],isolated:['Single swaps','單幀誤配'],clean:['Clean','正常觀測'],drift:['Frame drift','整幀漂移'],circuit:['490 m lap','490 m 首圈']};
const autocross=['isolated','clean','drift'];
const pairedRoute=autocross.includes(scenario);
const text={
  burst:['Repeated swaps · 40.5% lower mean map error','連續誤配時，平均地圖誤差降低 40.5%',
    'Distant cones swap IDs for three frames. Our model gives less weight to distant readings that disagree with the map, limiting how far they pull it off course.',
    '遠方角錐連續三幀配錯編號。當遠距量測和地圖明顯不符，距離感知模型會降低它的權重，減少地圖被拉偏的幅度。'],
  isolated:['Single-frame swaps · 22.8% lower mean map error','單幀誤配時，平均地圖誤差降低 22.8%',
    'Even a one-frame swap can distort the map. Downweighting a suspect reading reduces its influence on the estimated cone positions.',
    '即使只配錯一幀，也可能拉偏角錐位置。距離感知模型會降低可疑量測的權重，減少這筆誤配對建圖的影響。'],
  clean:['Correct IDs · a trade-off in accuracy','配對正確時，降權也可能損失精度',
    'Our model wins this run, but downweighting useful observations can cost accuracy. Across 125 runs, mean map error was 3.1% higher than KIT Huber.',
    '這次距離感知模型較準，但正確的遠距觀測也可能被降權。合計 125 組，平均地圖誤差比 KIT Huber 高 3.1%。'],
  drift:['Shared drift can look like real motion','整幀漂移時，錯誤更難辨識',
    'The cones shift together and still look consistent. Our model wins this run, but its mean map error was 7.8% higher than KIT Huber across 116 runs.',
    '同一幀的角錐一起偏移，彼此的相對位置仍然合理。這次距離感知模型較準，但在 116 組中，平均地圖誤差比 KIT Huber 高 7.8%。'],
  circuit:['490 m lap · 79.8% lower map error on this run','490 公尺首圈，精選案例的地圖誤差降低 79.8%',
    'Repeated swaps favored our model on four of five laps. KIT Huber was more accurate across all 40 laps and converged every time. Press Play to start the lap.',
    '連續誤配的五圈中，距離感知模型有四圈較準。合計 40 圈，KIT Huber 平均誤差較低且全數收斂。按播放從起點重看。']
};
const results={
 burst:['15.11 → 8.99 cm','123'],isolated:['7.31 → 5.64 cm','125'],clean:['4.54 → 4.68 cm','125'],drift:['41.31 → 44.53 cm','116'],circuit:['26.57 → 19.94 cm','5']
};
function scenarioLabels(){
  $('cases').replaceChildren();
  cases.forEach((k,i)=>{
    const a=document.createElement('a');
    a.href='?case='+k+(zh?'&lang=zh':'');a.textContent='0'+(i+1)+'  '+tr(...buttonNames[k]);
    if(pairedRoute&&autocross.includes(k))a.dataset.paired=k;
    if(k===scenario)a.setAttribute('aria-current','page');
    $('cases').append(a);
  });
  const [en,tw,desc,detail]=text[scenario];
  $('caseNum').textContent=tr('SIMULATION REPLAY  /  CASE 0','模擬重播　/　案例 0')+(cases.indexOf(scenario)+1);
  document.querySelector('h1').textContent=tr(en,tw);
  $('description').textContent=tr(desc,detail);
  $('routeHint').hidden=!pairedRoute;
  $('seed').textContent=replay.graph[0].replace('-Holdout-2027','')+'  /  '+tr('Seed ','種子 ')+replay.graph[2];
  const [numbers,n]=results[scenario];
  const lap=scenario==='circuit';
  const final=frames[last].rows;
  const cm=m=>(final[m].map*100).toFixed(2);
  function result(id,label,value){
    const caption=document.createElement('small'), number=document.createElement('b');
    caption.textContent=label;number.textContent=value;
    $(id).replaceChildren(caption,number);
  }
  result('endpoint',tr('Featured run · seed ','精選案例 · 種子 ')+replay.graph[2],cm(1)+' → '+cm(2)+' cm');
  result('cohort',lap?tr('Repeated swaps · 5-lap mean','連續誤配 · 5 圈平均'):
    tr('Mean · '+n+' jointly converged cases',n+' 組共同收斂案例平均'),numbers);
  $('allLaps').hidden=!lap;
  if(lap)result('allLaps',tr('All scenarios · 40-lap mean','全部情境 · 40 圈平均'),'23.41 → 25.39 cm');
  $('summary').textContent=lap?tr(
    'This lap had the largest improvement among five seeds with repeated swaps. Four improved and mean map error fell 25.0%. Across all 40 laps, KIT Huber had lower mean error. Six distance-aware runs reached the iteration limit and their last estimates are included.',
    '這是五個連續誤配種子中改善最大的一圈。五圈中有四圈改善，平均地圖誤差降低 25.0%。合計八種情境的 40 圈後，KIT Huber 的平均誤差較低。距離感知模型有六圈達到迭代上限，統計保留其末次估計。'):
    tr('The scenario mean includes only cases where all three models converged. The model panel follows the current frame.',
       '情境平均只計入三種模型都收斂的案例。右側或下方的模型數值會隨播放更新。');
  $('source').href='https://github.com/Ihave2brush/fsae-graphslam-trust/blob/main/results/'+
    (lap?'inputs/circuit.csv':'benchmarks/scenario_comparison.csv');
  document.querySelector('.ticks').replaceChildren(...Array.from({length:6},(_,i)=>{
    const s=document.createElement('span');s.textContent=+(duration*i/5).toFixed(1)+' s';return s;
  }));
  $('seek').max=last;
  $('cases').setAttribute('aria-label',tr('Scenarios','情境'));
  $('obs').dataset.options='';
}
const colors = ['#526678','#d34b44','#7951cb','#008260'];
const tr = (a,b) => zh ? b : a;
let selected=3, focus=true, zh=false, overlay=false, follow=true, index=scenario==="circuit"?last:scenario==="burst"?70:Math.floor(last*.6), speed=1, playing=false, start=0, raf;
if(pairedRoute&&params.has('frame')&&frames.some(f=>f.frame===Number(params.get('frame'))))
  index=frames.findIndex(f=>f.frame===Number(params.get('frame')));
else if(scenario==='isolated')index=frames.findIndex((f,i)=>i>last*.25&&f.obs.some(([a,b])=>a!==b));
const mean = a => a?.length ? a.reduce((x,y)=>x+y,0)/a.length : null;
const series = [
  ['Map RMSE · cm','地圖 RMSE · cm',150,r=>r.map*100],
  ['Position RMSE · cm','車身位置 RMSE · cm',150,r=>r.position*100],
  ['Mean weight','平均資訊權重',1,r=>mean(r.weights)],
  ['GN iterations','GN 迭代次數',240,r=>r.iterations]
].map(([en,tw,max,get])=>({en,tw,max,values:frames.map(f=>f.rows.map(get))}));
for(const metric of series.slice(0,2)){
  const high=Math.max(...metric.values.flat().filter(Number.isFinite));
  metric.max=Math.ceil(high/5)*5;
}
function canvas(el){
  const w=el.clientWidth,h=el.clientHeight,d=devicePixelRatio;
  if(el.width!==Math.round(w*d)||el.height!==Math.round(h*d)){
    el.width=Math.round(w*d);el.height=Math.round(h*d);
  }
  const c=el.getContext('2d');
  c.setTransform(d,0,0,d,0,0);c.clearRect(0,0,w,h);
  return [c,w,h];
}
function line(c,points,color,width=1,dash=[]){
  c.beginPath();c.setLineDash(dash);c.strokeStyle=color;c.lineWidth=width;
  points.forEach(([x,y],i)=>i?c.lineTo(x,y):c.moveTo(x,y));
  c.stroke();c.setLineDash([]);
}
function circle(c,x,y,r,color,fill=false){
  c.beginPath();c.arc(x,y,r,0,Math.PI*2);c.lineWidth=1.7;
  if(fill){c.fillStyle=color;c.fill()}else{c.strokeStyle=color;c.stroke()}
}
function car(c,[x,y],angle,col,k){
  c.save();c.translate(x,y);c.rotate(-angle);c.scale(k,k);
  c.fillStyle='#182833';
  for(const dx of [-11,6]) for(const dy of [-8,4]) c.fillRect(dx,dy,6,4);
  c.fillStyle=col;c.beginPath();c.moveTo(-12,-5);c.lineTo(4,-5);c.lineTo(14,-2);
  c.lineTo(14,2);c.lineTo(4,5);c.lineTo(-12,5);c.fill();
  c.fillRect(-14,-8,3,16);c.fillRect(12,-7,2,14);
  c.fillStyle='white';c.fillRect(-2,-3,5,6);c.restore();
}
const extent = axis => {
  const vals=[...cones,...truth].map(pt=>pt[axis]);
  return [Math.min(...vals),Math.max(...vals)];
};
const [xmin,xmax]=extent(0), [ymin,ymax]=extent(1);
let hitTargets=[];
function drawTrack(el,models){
  const [c,w,h]=canvas(el), f=frames[index], pose=truth[f.frame];
  if(w<=20||h<=20)return;
  const angle=follow?pose[2]:0, cos=Math.cos(angle), sin=Math.sin(angle);
  const scale=follow?Math.min((w-14)/25,(h-12)/(scenario==='burst'?4.4:12)):
      Math.min((w-20)/(xmax-xmin+4),(h-20)/(ymax-ymin+3));
  const center=follow?[pose[0]+9*cos,pose[1]+9*sin]:[(xmin+xmax)/2,(ymin+ymax)/2];
  const xy=([x,y])=>[w/2+scale*((x-center[0])*cos+(y-center[1])*sin),
                      h/2+scale*((x-center[0])*sin-(y-center[1])*cos)];
  const tint=focus?['#cadde3','#ff8979','#c2a1ff','#55e9bb']:colors;
  c.fillStyle=focus?'#102932':'#f7fafb';c.fillRect(0,0,w,h);
  const grid=scale*(scale>13?1:scale>4?5:20);
  for(let x=w/2%grid;x<w;x+=grid)line(c,[[x,0],[x,h]],focus?'#193740':'#e6edf0');
  for(let y=h/2%grid;y<h;y+=grid)line(c,[[0,y],[w,y]],focus?'#193740':'#e6edf0');
  const path=truth.map(xy);
  c.lineJoin='round';
  line(c,path,focus?'#ffffff0e':'#18334608',scale*3.72);
  line(c,path,focus?'#5e777e':'#b3c5ca',1,[7,7]);
  const size=Math.min(focus?8:5,Math.max(1.4,scale*.26));
  cones.forEach((pt,id)=>{
    const [x,y]=xy(pt);
    c.fillStyle=replay.side[id]===0?'#fa814b':replay.side[id]>0?'#4da5eb':'#eeb432';
    c.beginPath();c.moveTo(x,y-size);c.lineTo(x-size,y+size*.75);c.lineTo(x+size,y+size*.75);c.fill();
  });
  if(focus)hitTargets=[];
  for(const m of models){
    const row=f.rows[m-1];
    if(m&&!row?.poses&&index)continue;
    const track=m&&row?row.poses:truth.slice(0,f.frame+1), pos=track.at(-1), q=xy(pos);
    const col=tint[m];
    line(c,track.map(xy),col,focus?2.5:1.8,m?[]:[4,5]);
    if(m&&row)for(const pt of row.cones)circle(c,...xy(pt),size+Math.min(3,scale*.1),col);
    if(!overlay||m===3){
      f.obs.forEach(([a,b],j)=>{
        const target=xy(row?row.cones[f.ids.indexOf(b)]:cones[b]);
        const active=$('inspect').open&&j===observation;
        if(focus&&$('rays').checked)hitTargets.push({q,target,j});
        if($('rays').checked){
          line(c,[q,target],active?'#f59028':a!==b?'#fc715e':focus?'#abcbd661':'#698d9f66',active?2.8:a!==b?1.6:1,a!==b?[5,4]:[]);
          if(active)circle(c,...target,size+6,'#f59028');
        }
      });
    }
    car(c,q,pos[2]-angle,col,Math.min(focus?2:1.3,Math.max(.54,scale*.055)));
  }
  const swap=$('inspect').open?f.obs[observation]:f.obs.find(([a,b])=>a!==b);
  if(focus&&swap&&swap[0]!==swap[1]&&$('rays').checked&&(!index||f.rows[selected-1]?.poses)){
    const [a,b]=swap,[x,y]=xy(cones[a]),[u,v]=xy(cones[b]);
    const mid=(x+u)/2, base=(y+v)/2;
    const dir=w<540 && base>50 && base<h-50?(base>h/2?1:-1):(base>h/2?-1:1);
    c.beginPath();c.moveTo(x,y);c.quadraticCurveTo(mid,base+dir*65,u,v);
    c.strokeStyle='#ff8879';c.lineWidth=2;c.stroke();
    c.fillStyle='#ffbdad';c.textAlign='center';c.font='bold 13px monospace';
    c.fillText('#'+a+' → #'+b,Math.max(50,Math.min(w-50,mid)),base+dir*45+4);
  }
  if(focus){
    const meters=scale>15?2:scale>5?5:10;
    line(c,[[14,h-14],[14+meters*scale,h-14]],'#b0c6cc',2);
    c.fillStyle='#c4d7db';c.font='11px monospace';c.textAlign='left';c.fillText(meters+' m',14,h-21);
  }
}
function drawChart(el,metric){
  const [c,w,h]=canvas(el),{max,values}=metric;
  const x=i=>27+(w-34)*frames[i].time/duration,y=v=>9+(h-19)*(1-v/max);
  c.font='10px system-ui';c.fillStyle='#627883';c.textAlign='right';
  for(const v of [0,max/2,max]){
    line(c,[[27,y(v)],[w-7,y(v)]],'#e5ebee');c.fillText(v,22,y(v)+3);
  }
  line(c,[[x(index),3],[x(index),h-5]],'#78939a',1,[3,3]);
  for(let m=0;m<3;m++){
    const col=colors[m+1];let path=[];
    values.forEach((a,i)=>{
      if(Number.isFinite(a[m]))path.push([x(i),y(a[m])]);
      else if(path.length){line(c,path,col,1.8);path=[]}
    });
    line(c,path,col,1.8);
    const v=values[index][m];
    if(Number.isFinite(v))circle(c,x(index),y(v),3.3,col,true);
  }
}
function layout(){
  scenarioLabels();
  $('lanes').classList.toggle('multi',!focus&&!overlay&&scenario!=='burst');
  const names=[tr('Ground truth','真值'),tr('Standard GraphSLAM','標準 GraphSLAM'),'KIT Huber',tr('Distance-aware','距離感知模型')];
  $('lanes').classList.toggle('zoom',follow&&!overlay&&!focus);
  $('lanes').classList.toggle('focus',focus);
  $('lanes').replaceChildren();
  for(const models of focus?[[selected]]:overlay?[[0,1,2,3]]:[[0],[1],[2],[3]]){
    const lane=document.createElement('div');lane.className='lane';lane.models=models;
    lane.innerHTML='<div class="rowTitle">'+models.map(m=>'<b style="--c:'+colors[m]+'">'+names[m]+'</b>').join('')+'<output></output></div><div class="canvasBox"><canvas></canvas></div>';
    if(focus)lane.querySelector('canvas').onclick=pickObservation;
    $('lanes').append(lane);
  }
  $('models').replaceChildren();
  $('chartKey').innerHTML=names.slice(1).map((n,i)=>'<b style="color:'+colors[i+1]+'">'+n+'</b>').join('')+'<span>'+tr('Click any curve to seek','點選圖表即可跳轉')+'</span>';
  for(let m=1;m<=3;m++){
    const b=document.createElement('button');
    b.style.setProperty('--c',colors[m]);
    b.setAttribute('aria-pressed',focus&&selected===m);
    b.innerHTML='<span>'+names[m]+'</span><strong></strong><div><i></i></div>';
    b.onclick=()=>{selected=m;$('mode').children[0].click()};
    $('models').append(b);
  }
  $('charts').replaceChildren();
  series.forEach(metric=>{
    const chart=document.createElement('div');chart.className='chart';
    chart.innerHTML='<div class="chartTitle"><b>'+tr(metric.en,metric.tw)+'</b><span class="numbers"></span></div><div class="canvasBox"><canvas></canvas></div>';
    const el=chart.querySelector('canvas');
    el.onclick=e=>seek(timeIndex(Math.max(0,(e.offsetX-27)/(el.clientWidth-34))*duration));
    $('charts').append(chart);
  });
  draw();
}
function draw(){
  const f=frames[index],bad=f.obs.filter(([a,b])=>a!==b).length;
  $('time').textContent=f.time.toFixed(2)+' / '+duration.toFixed(2)+' s';
  $('frame').textContent=tr('Frame ','第 ')+f.frame+' / '+frames[last].frame+tr('',' 幀');
  $('swaps').textContent=!f.obs.length?tr('No observations','無觀測'):bad+' / '+f.obs.length+tr(' swapped',' 筆誤配');
  $('seek').value=index;
  if(pairedRoute)for(const link of $('cases').querySelectorAll('[data-paired]')){
    link.href='?case='+link.dataset.paired+'&frame='+f.frame+(zh?'&lang=zh':'');
  }
  Array.from($('models').children).forEach((b,i)=>{
    const row=f.rows[i], n=row?.map*100;
    b.querySelector('strong').textContent=Number.isFinite(n)?n.toFixed(2)+' cm':row?tr('Iteration limit','達迭代上限'):'—';
    b.querySelector('i').style.width=(Number.isFinite(n)?100*n/series[0].max:0)+'%';
  });
  inspectObservation(f);
  const picked=$('inspect').open?f.obs[observation]:null;
  const swap=picked?(picked[0]!==picked[1]?picked:null):f.obs.find(([a,b])=>a!==b);
  $('eventTitle').textContent=swap?tr('Cone ','角錐 ')+swap[0]+tr(' was read as ',' 被辨識為 ')+swap[1]:
    tr('No swaps in this frame','這一幀沒有誤配');
  $('eventText').textContent=swap?tr('The measurement points to a different cone. Select the observation for its weight.','量測配到了另一顆角錐。點選觀測線可查看各模型給的權重。'):
    tr('The displayed errors include all landmarks estimated up to this frame.','畫面上的地圖誤差涵蓋截至此幀已估測的所有角錐。');
  if(picked&&!swap){
    $('eventTitle').textContent=tr('Correct match · cone ','正確配對 · 角錐 ')+picked[0];
    $('eventText').textContent=tr('The selected observation has the correct ID. Range and bearing may still contain noise.','選取的觀測配對正確，距離與方向仍可能受雜訊影響。');
  }
  if(pairedRoute&&!swap&&!picked){
    $('eventTitle').textContent=tr('Compare the same point on track','同一位置，換個情境看');
    $('eventText').textContent=tr('Switch among cases 02–04 to keep this point on the route. The model panel shows the current frame. The figures above show the finish.',
      '切換案例 02～04 會停在相同位置。這裡顯示當前畫面的誤差，上方則是終點成績。');
  }
  if(scenario==='circuit'&&index===last&&!picked){
    $('eventTitle').textContent=tr('Where the first lap gets harder','首圈建圖的代價');
    $('eventText').textContent=tr('Our model reached the iteration limit on 6 of 40 laps. Its median final solve took 1.28 s versus 0.78 s for KIT Huber on 34 jointly converged laps.','距離感知模型有 6 圈達到迭代上限。34 圈共同收斂案例中，末幀求解時間中位數為 1.28 秒，KIT Huber 為 0.78 秒。');
  }
  for(const lane of $('lanes').children){
    const m=lane.models[0],row=f.rows[m-1];
    const limit=f.rows.some(r=>!r.poses);
    lane.querySelector('output').textContent=overlay?(limit?tr('Iteration limit','達迭代上限'):''):
      !m?f.time.toFixed(2)+' s':!row?'—':!row.poses?tr('Iteration limit','達迭代上限'):
        tr('Map ','地圖 ')+(row.map*100).toFixed(2)+' cm';
    drawTrack(lane.querySelector('canvas'),lane.models);
  }
  series.forEach((metric,i)=>{
    if(!$('metrics').open)return;
    const chart=$('charts').children[i];
    chart.querySelector('.numbers').innerHTML=[0,1,2].map(m=>{
      const v=metric.values[index][m];
      return '<span style="color:'+colors[m+1]+'">'+(Number.isFinite(v)?v.toFixed(i===3?0:i===2?2:1):'—')+'</span>';
    }).join('');
    drawChart(chart.querySelector('canvas'),metric);
  });
  const [c,w,h]=canvas($('events'));c.fillStyle='#e88484';
  for(const i of swaps)c.fillRect(8+(w-16)*(i-.5)/last,0,(w-16)/last+.3,h);
  c.fillStyle='#7043aa';
  for(const i of limits)c.fillRect(6+(w-16)*i/last,0,4,h);
}
const swaps=[],limits=[];
frames.forEach((f,i)=>{
  if(f.obs.some(([a,b])=>a!==b))swaps.push(i);
  if(f.rows.some(r=>!r.poses))limits.push(i);
});
for(const [id,points] of [['swapJump',swaps],['limitJump',limits]]){
  $(id).hidden=!points.length;
  $(id).onclick=()=>seek(points.find(i=>i>index)??points[0]);
}
function playLabel(){$('play').textContent=playing?tr('Ⅱ  Pause','Ⅱ  暫停'):tr('▶  Play','▶  播放')}
function seek(i){
  cancelAnimationFrame(raf);playing=false;index=Math.min(last,Math.max(0,i));playLabel();draw();
}
function timeIndex(t){
  let lo=0,hi=last;
  while(lo<hi){
    const mid=Math.ceil((lo+hi)/2);
    if(frames[mid].time<=t)lo=mid;else hi=mid-1;
  }
  return lo;
}
function tick(now){
  index=Math.min(last,Math.max(0,timeIndex((now-start)*speed/1000)));
  if(index===last)return seek(last);
  draw();raf=requestAnimationFrame(tick);
}
function restartClock(){start=performance.now()-frames[index].time*1000/speed}
$('play').onclick=()=>{
  if(playing)return seek(index);
  if(index===last)index=0;
  playing=true;playLabel();restartClock();raf=requestAnimationFrame(tick);
};
$('endJump').onclick=()=>seek(last);
$('reset').onclick=()=>seek(0);
$('seek').oninput=e=>seek(+e.target.value);
$('rays').onchange=draw;
function segments(id,change){
  const buttons=Array.from($(id).children);
  buttons.forEach((button,i)=>button.onclick=()=>{
    buttons.forEach(b=>b.setAttribute('aria-pressed',b===button));
    change(i,button);layout();
  });
}
segments('mode',i=>{focus=i===0;overlay=i===2});
segments('camera',i=>follow=!!i);
segments('speed',(_,b)=>{speed=parseFloat(b.textContent);restartClock()});
$('language').onclick=()=>{
  zh=!zh;document.documentElement.lang=zh?'zh-Hant':'en';
  document.querySelectorAll('[data-zh]').forEach(el=>{
    el.dataset.en??=el.textContent;el.textContent=zh?el.dataset.zh:el.dataset.en;
  });
  $('language').textContent=tr('繁體中文','English');
  $('seek').setAttribute('aria-label',tr('Replay frame','重播幀'));
  playLabel();layout();
};
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='SELECT'||(e.code==='Space'&&e.target.closest('summary,button:not(#play)')))return;
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
    e.preventDefault();seek(index+(e.key==='ArrowLeft'?-1:1));
  }else if(e.code==='Space'&&e.target.type!=='checkbox'){
    e.preventDefault();$('play').click();
  }
});
$('metrics').ontoggle=draw;
window.addEventListener('resize',draw);

function pickObservation(e){
  const x=e.offsetX,y=e.offsetY;
  let nearest=12,chosen=-1;
  for(const {q:[a,b],target:[u,v],j} of hitTargets){
    const dx=u-a,dy=v-b;
    const t=Math.min(1,Math.max(0,((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy||1)));
    const dist=Math.hypot(x-a-t*dx,y-b-t*dy);
    if(dist<nearest){nearest=dist;chosen=j}
  }
  if(chosen<0)return;
  seek(index);observation=chosen;
  $('inspect').open=true;draw();
  $('inspect').scrollIntoView({block:'nearest',behavior:'smooth'});
}
function inspectObservation(f){
  if(inspectedFrame!==index){
    inspectedFrame=index;
    observation=Math.max(0,f.obs.findIndex(([a,b])=>a!==b));
  }
  if($('inspect').open&&$('obs').dataset.options!==String(index)){
    $('obs').dataset.options=String(index);
    $('obs').replaceChildren(...f.obs.map(([a,b,d],j)=>
      new Option('#'+a+' → #'+b+'   ·   '+d.toFixed(2)+' m'+(a!==b?tr('   swapped','   誤配'):''),j)));
  }
  const obs=f.obs[observation];
  $('selectedObs').textContent=obs?'#'+obs[0]+' → #'+obs[1]:tr('No data','無資料');
  if(!$('inspect').open)return;
  $('obs').disabled=!obs;
  $('obs').value=observation;
  const [c,w,h]=canvas($('curve'));
  c.clearRect(0,0,w,h);
  $('weights').replaceChildren();
  $('curveNote').textContent='';
  $('obsHint').textContent=obs?tr('True ID → assigned ID. The solver sees only the assigned ID.','真實編號 → 配對編號。求解器只看得到配對編號。'):tr('No measurements at this frame.','此幀沒有量測。');
  if(!obs)return;
  const fmt=n=>Number.isFinite(n)?n.toFixed(5):'—';
  const header=tr('Model','模型');
  const labels=[header,tr('Standard GraphSLAM','標準 GraphSLAM'),'KIT Huber',tr('Distance-aware','距離感知模型')];
  labels.forEach((name,i)=>{
    const r=f.rows[i-1];
    const item=document.createElement('div');
    item.innerHTML='<b style="color:'+colors[i]+'">'+name+'</b><span>'+
      (i?fmt(r?.residuals?.[observation]):tr('Residual eₖ','標準化殘差 eₖ'))+'</span><span>'+
      (i?fmt(r?.weights?.[observation]):tr('Info weight','資訊權重'))+'</span>';
    $('weights').append(item);
  });
  const residual=f.rows[2]?.residuals?.[observation];
  if(!Number.isFinite(residual)){
    $('curveNote').textContent=tr('No converged estimate at this frame.','本幀沒有可用的收斂估計。');return;
  }
  const phi=d=>16*(.25+.75/(1+Math.exp(1.5*(Math.max(d,1.5)-15))));
  const reliability=d=>phi(d)/(phi(d)+residual**2);
  const d=obs[2],s=reliability(d),max=Math.max(25,Math.ceil(d/5)*5);
  const top=Math.min(1,Math.ceil(reliability(0)*100)/100);
  const x=v=>36+(w-58)*v/max,y=v=>12+(h-38)*(1-v/top);
  c.font='11px system-ui';c.fillStyle='#506976';c.textAlign='right';
  for(const v of [0,top/2,top]){
    line(c,[[32,y(v)],[w-22,y(v)]],'#d9e4e8');
    c.fillText(+v.toFixed(3),31,y(v)+4);
  }
  c.textAlign='center';
  for(let v=0;v<=max;v+=5)c.fillText(v+' m',x(v),h-6);
  line(c,Array.from({length:201},(_,i)=>[x(i*max/200),y(reliability(i*max/200))]),colors[3],2.4);
  line(c,[[x(d),12],[x(d),h-26]],'#637b83',1,[4,4]);circle(c,x(d),y(s),5,colors[3],true);
  $('curveNote').textContent=tr('Fixed residual · ','固定此筆殘差 · ')+
    'Φ = '+phi(d).toFixed(3)+'   ·   s = '+fmt(s)+'   ·   w = s² = '+fmt(f.rows[2].weights[observation]);
}
$('obs').onchange=e=>{observation=+e.target.value;seek(index)};
$('obs').onfocus=()=>seek(index);
$('inspect').ontoggle=draw;
if(scenario==='circuit')$('camera').children[0].click();
if(params.get('lang')==='zh')$('language').click();
else{playLabel();layout()}
