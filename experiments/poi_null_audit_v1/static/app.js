const $=id=>document.getElementById(id);
const fmt=(v,n=2)=>v==null?'неизвестно':Number(v).toLocaleString('ru-RU',{maximumFractionDigits:n});
const names={TIMEOUT:'Срок истёк без границы',UP_FIRST:'Верхняя граница первой',DOWN_FIRST:'Нижняя граница первой',UNKNOWN:'Путь стал ненаблюдаемым'};
let catalog,current,cursor=0,request=0,summaryLoaded=false;
async function get(url){const r=await fetch(url);if(!r.ok)throw new Error(`HTTP ${r.status}`);return r.json();}
function facts(items){return `<div class="facts">${items.map(([a,b])=>`<div><span>${a}</span><b>${b}</b></div>`).join('')}</div>`;}
function table(headers,rows){return `<div class="tablewrap"><table><thead><tr>${headers.map(x=>`<th>${x}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(x=>`<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;}
function plot(s){
 const W=Math.max(320,Math.round($('chart').clientWidth)),compact=W<600,H=compact?300:430,L=compact?12:58,R=compact?72:83,T=32,B=42,points=s.chart;
 $('chart').setAttribute('viewBox',`0 0 ${W} ${H}`);
 const prices=points.filter(p=>p[1]!=null).map(p=>p[1]);
 const lo=Math.min(...prices,...s.poi,s.origin_bid-s.barrier),hi=Math.max(...prices,...s.poi,s.origin_bid+s.barrier),pad=Math.max(.3,(hi-lo)*.1);
 const ymin=lo-pad,ymax=hi+pad,xmin=Math.min(-30,points[0]?.[0]??-180),xmax=Math.max(20,s.seconds);
 const x=v=>L+(v-xmin)/(xmax-xmin)*(W-L-R),y=v=>T+(ymax-v)/(ymax-ymin)*(H-T-B);
 let html='';for(let i=0;i<6;i++){const p=ymin+(ymax-ymin)*i/5,yy=y(p);html+=`<line x1="${L}" y1="${yy}" x2="${W-R}" y2="${yy}" stroke="#2c3d43"/><text x="${W-R+9}" y="${yy+4}" fill="#a6b6ba">${fmt(p,2)}</text>`;}
 const timeTicks=compact?3:5;for(let i=0;i<=timeTicks;i++){const t=xmin+(xmax-xmin)*i/timeTicks,xx=x(t);html+=`<line x1="${xx}" y1="${T}" x2="${xx}" y2="${H-B}" stroke="#27383e"/><text x="${xx}" y="${H-15}" fill="#a6b6ba" text-anchor="${i===0?'start':'middle'}">${Math.round(t)} с</text>`;}
 html+=`<rect x="${L}" y="${y(s.poi[1])}" width="${W-L-R}" height="${y(s.poi[0])-y(s.poi[1])}" fill="#b39e61" opacity=".13"/><text x="${L+8}" y="${y(s.poi[1])-7}" fill="#d3c497">POI ${fmt(s.poi[0],1)}–${fmt(s.poi[1],1)}</text>`;
 for(const [p,label,color] of [[s.origin_bid+s.barrier,'+2 $/oz','#8fc3b3'],[s.origin_bid-s.barrier,'−2 $/oz','#d6a39a']])html+=`<line x1="${x(0)}" y1="${y(p)}" x2="${W-R}" y2="${y(p)}" stroke="${color}" stroke-dasharray="6 5"/><text x="${W-R-5}" y="${y(p)-7}" fill="${color}" text-anchor="end">${label}</text>`;
 html+=`<line x1="${x(0)}" y1="${T}" x2="${x(0)}" y2="${H-B}" stroke="#c3d1cc" stroke-dasharray="3 5"/><text x="${x(0)+7}" y="21" fill="#c3d1cc">t0 · контакт</text>`;
 let path='',newPart=true;for(const [t,p] of points){if(p==null){newPart=true;continue;}path+=`${newPart?'M':'L'}${x(t).toFixed(2)},${y(p).toFixed(2)} `;newPart=false;}
 html+=`<path d="${path}" fill="none" stroke="#9cc7e8" stroke-width="1.6"/>`;
 if(s.event&&['UP_FIRST','DOWN_FIRST'].includes(s.event.label)){const xx=x(s.event.seconds);html+=`<line x1="${xx}" y1="${T}" x2="${xx}" y2="${H-B}" stroke="#d6bc7a"/><text x="${Math.min(xx+8,W-R-110)}" y="${T+20}" fill="#e2cc95">Первое достижение</text>`;}
 $('chart').innerHTML=html;
}
function render(s){
 current=s;$('title').textContent=s.origin_utc.replace('T',' · ').replace('+00:00',' UTC');
 $('path').textContent=s.path==='real'?'Реальный Bid':'Нулевой путь · случайные знаки';
 $('clock').textContent=`${fmt(s.seconds,0)} / 120 с`;$('chart-note').textContent=s.seconds===0?'Будущее скрыто. Видны только публикации до точного момента контакта.':`Раскрыто ${fmt(s.seconds,0)} с. График строится только по уже показанной части пути.`;
 $('place').textContent=`${fmt(s.poi[0],1)}–${fmt(s.poi[1],1)} · подход ${s.approach_side===1?'сверху':'снизу'}`;
 $('own').innerHTML=facts([['Прежние визиты',fmt(s.own.visits,0)],['Последнее пребывание',`${fmt(s.own.last_dwell,1)} с`],['После ухода',`${fmt(s.own.absence,1)} с`]]);
 $('donor-title').textContent=s.donor.known?`Область от ${fmt(s.donor.price,1)}`:'Подходящего прошлого донора нет';
 $('donor').innerHTML=s.donor.known?facts([['Прежние визиты',fmt(s.donor.values.visits,0)],['Последнее пребывание',`${fmt(s.donor.values.last_dwell,1)} с`],['Возраст ухода донора',`${fmt(s.donor.values.absence,1)} с`]])+`<p class="small">Наблюдение донора: ${new Date(Number(BigInt(s.donor.ns)/1000000n)).toISOString().replace('T',' ').replace('.000Z',' UTC')}</p>`:'';
 $('event').textContent=s.event?names[s.event.label]:'Наблюдение продолжается';
 $('horizon').innerHTML=s.horizon?(s.horizon.known?`<p>Bid через 120 с: изменение <b>${fmt(s.horizon.delta)} $/oz</b>. Максимум вверх ${fmt(s.horizon.mfe)}, вниз ${fmt(s.horizon.mae)}.</p>`:'<p>Полный горизонт ненаблюдаем. Числовой итог не назначается.</p>'):'';
 const labels={geometry:'Геометрия и активность',own:'+ Своя память',foreign:'+ Чужая память'};
 $('predictions').innerHTML=Object.keys(s.probabilities).length?table(['Вход модели','Без границы','На сторону подхода','Через область'],Object.entries(s.probabilities).map(([k,p])=>[labels[k],...p.map(v=>fmt(100*v,1)+'%')])):'<p>Эта дата используется для обучения. Проверочные прогнозы здесь не показываются.</p>';
 plot(s);
}
async function load(){const id=++request;document.querySelectorAll('button').forEach(b=>b.disabled=true);try{const s=await get(`/api/state?scene=${encodeURIComponent($('scene').value)}&seconds=${cursor}`);if(id===request)render(s);}catch(e){$('error').textContent=e.message;}finally{if(id===request)document.querySelectorAll('button').forEach(b=>b.disabled=false);}}
async function aggregate(){if(summaryLoaded)return;const s=await get('/api/summary');summaryLoaded=true;const r=s.study.results[0],nulls=s.study.results.slice(1),m=r.models;
 let h='<h2 class="subheading">Котировки проверены до исходных MBO</h2>';
 h+=`<div class="metrics"><div class="metric">Независимых сравнений книги<strong>${s.audit.days.reduce((a,d)=>a+d.independent_book_checks,0)}</strong>Все совпали</div><div class="metric">Входов со спредом 4–5 тиков<strong>${s.audit.entries_over_three_ticks} из 472</strong>Обычный положительный ask − bid</div><div class="metric">Проверенных сделок в перерыве<strong>0</strong>Обычное расписание GC, UTC с учётом DST</div></div>`;
 h+=table(['Дата','BBO-входов','Медианный спред входа, тики','До комиссии, $/oz','Комиссия, $/oz','После, $/oz'],s.audit.days.map(d=>[d.date,d.bbo_entry_spread_ticks.n,fmt(d.bbo_entry_spread_ticks.quantiles['0.5'],1),fmt(d.gross_per_oz),fmt(d.fee_per_oz),fmt(d.net_per_oz)]));
 h+='<p>−109,6 $/oz — сумма результатов сделок до комиссии. Это не отрицательный спред. У допустимых котировок отрицательного спреда нет. Сигнал допускает до 3 тиков; рыночный вход после задержки иногда получает 4–5.</p>';
 h+='<h2 class="subheading">Своя история против чужой</h2>';
 h+=table(['Модель','Log loss ↓','Brier ↓','Ошибка стороны ↓','Проверочных контактов'],['frequency','geometry','own','foreign'].map(k=>[{frequency:'Частоты',geometry:'Геометрия и активность',own:'+ Своя память',foreign:'+ Чужая память'}[k],fmt(m[k].nll,6),fmt(m[k].brier,6),fmt(m[k].direction_nll,6),m[k].n_test]));
 h+=`<div class="callout">Своя память изменила log loss относительно геометрии на ${fmt(m.contrasts.own_minus_geometry,6)}, относительно чужой — на ${fmt(m.contrasts.own_minus_foreign,6)}. Положительная разница здесь означает ухудшение. Это один ранее исследованный проверочный день; перенос и отсутствие полезного эффекта в популяции не установлены.</div>`;
 h+='<h2 class="subheading">Те же правила на нулевых путях</h2>';
 h+=table(['Расстояние от контакта','Реальных контактов','Граница достигнута','Вверх среди достигнутых','Медиана времени','Контактов N1, медиана'],[10,20,40].map(k=>{const v=r.stats[k],counts=nulls.map(n=>n.stats[k].contacts).sort((a,b)=>a-b);return [`±${k/10} $/oz`,v.contacts,(v.labels.UP_FIRST||0)+(v.labels.DOWN_FIRST||0),fmt(100*v.upper_fraction_resolved,1)+'%',fmt(v.median_event_seconds,2)+' с',counts[Math.floor(counts.length/2)]];}));
 h+='<p>19 путей сохраняют модули нативных приращений, время, разрывы и эпохи. Для каждого заново построены места, посещения, признаки и исходы. Их контакты отличаются от реальных. Порядок приращений и микроструктура важны: это условный контроль, а не универсальная модель биржи.</p>';
 h+='<h2 class="subheading">Чувствительность к известному сигналу δ</h2>';
 h+=table(['δ, доля R','Знак','Обнаружений из 100','Положительное net из 100','Среднее net в синтетике'],s.sensitivity.groups.filter(g=>g.recipe==='linear').map(g=>[fmt(g.delta_R,2),g.orientation===1?'+':'−',g.detected,g.economic_detected,fmt(g.mean_net,3)]));
 h+='<p>R = 2 $/oz. При δ=0,30 ожидаемый ход равен 0,60 $/oz до заданных издержек 0,50 $/oz.</p>';
 h+='<p>Нулевых ложных обнаружений: '+s.sensitivity.null_false_positives+'/100. Слабый δ=0,03 часто остаётся неразличим. Это независимые искусственные продолжения причинного POI-префикса, с явно наблюдаемым состоянием. Полный денежный контракт edge_diagnostics_v1 ещё не сертифицирован.</p>';
 h+='<p class="small">Итоги не подбирают размер ставки, мартингейл или адаптацию. В текущем опыте нет нетронутого периода. Контроль XOR показывает зависимость чувствительности от выразительности модели.</p>';$('summary').innerHTML=h;
}
$('scene').addEventListener('change',()=>{cursor=0;load();});$('reset').onclick=()=>{cursor=0;load();};document.querySelectorAll('[data-step]').forEach(b=>b.onclick=()=>{cursor=Math.min(120,cursor+Number(b.dataset.step));load();});$('aggregate').addEventListener('toggle',()=>{if($('aggregate').open)aggregate().catch(e=>$('error').textContent=e.message);});
window.addEventListener('resize',()=>{if(current)plot(current);});
(async()=>{catalog=await get('/api/catalog');for(const s of catalog.scenes){const o=document.createElement('option');o.value=s.id;o.textContent=`${s.path==='real'?'Реальный':'Нулевой'} · ${s.title}`;$('scene').append(o);}await load();})().catch(e=>$('error').textContent=e.message);
