"use strict";

// Every example is a server-owned prefix. The aggregate drawer is a separate,
// explicitly retrospective report and is never consulted by the example view.
const $ = id => document.getElementById(id);
const S = {state:null,busy:false,requestId:0,scenes:[],protocol:{},seen:new Set(),repeated:false,chart:null,hover:null,summary:null,summaryLoading:false};
const C = {text:"#dce7e5",muted:"#98aaa9",grid:"#2b3a3d",bid:"#89bce8",green:"#87cfb2",red:"#e6a491",amber:"#ddc38c",violet:"#b7a1d7"};
const finite = value => value !== null && value !== undefined && Number.isFinite(Number(value));
const first = (...values) => values.find(value => value !== null && value !== undefined);
const num = (value,digits=2) => finite(value)?Number(value).toLocaleString("ru-RU",{minimumFractionDigits:digits,maximumFractionDigits:digits}):"—";
const signed = value => finite(value)?`${Number(value)>0?"+":""}${num(value,2)}`:"—";
const esc = value => String(value??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const LABEL = {
  WATCH:"Наблюдение",SIGNAL:"Сигнал",WAIT:"Вход не выбран",UNSUPPORTED:"Нет поддержки данных",
  NOT_ORDERED:"Заявки нет",PENDING:"Ожидает исполнения",OPEN:"Позиция открыта",COMPLETE:"Завершено",CENSORED:"Результат неизвестен",EMPTY:"Без исполнения",
  LONG:"LONG",SHORT:"SHORT",TAKE:"Цель",STOP:"Стоп",TIMEOUT:"Выход по времени",TIME:"Выход по времени",
  QUALIFIED:"Место допущено",REJECTED:"Место не допущено",BUSY:"Позиция занята",COOLDOWN:"Пауза после позиции",FREE:"Позиция свободна",
  SIGNAL_REJECT:"Реакция отказа",REJECT:"Отказ",ACCEPT_IN:"Пребывание внутри",PASS:"Проход",
  ENTRY:"Вход",FILL:"Исполнение",EXIT:"Выход",REJECT_REACTION:"Отказ у POI",ACCEPT_RECLAIM:"Пребывание и возврат",
  REJECTION:"Отказ у POI",ACCEPTANCE_BREAK:"Выход после пребывания",NO_REACTION:"Реакция не подтверждена",
  OUTSIDE_SESSION:"Вне окна решений",SPREAD_TOO_WIDE:"Спред выше порога",PORTFOLIO_BUSY:"Позиция занята",INSUFFICIENT_HISTORY:"Недостаточно истории",
  contacts:"Контакты",candidates:"Кандидаты",qualified:"Контактов с подходящей историей",signals:"Сигналы",wait:"WAIT",trades:"Сделки",completed:"Завершено",
  rejected:"Не прошли фильтр",unsupported:"Недостаток данных",wins:"Прибыльных",losses:"Убыточных",flat:"Нулевых",censored:"Неизвестных",empty:"Без исполнения",
  bid:"Чистый Bid",bbo:"Bid / Ask с издержками",clean_bid:"Чистый Bid",economic:"С издержками",net_per_oz:"Результат, $/oz",total_net_per_oz:"Сумма, $/oz",
  mean_net_per_oz:"Среднее, $/oz",median_net_per_oz:"Медиана, $/oz",win_rate:"Доля прибыльных",profit_factor:"Profit factor",max_drawdown_per_oz:"Макс. просадка, $/oz",
  gross_per_oz:"До комиссии, $/oz",fee_per_oz:"Комиссия, $/oz",trade_count:"Число сделок",signal_count:"Число сигналов",position_busy:"Позиция занята",
  risk_rejected:"Не допущено к исполнению",qualified_contacts:"Допущенные контакты",all_contacts:"Все контакты",executed:"Исполнено",turnover:"Оборот",
  ACCEPTED:"Заявка допущена",HALTED_UNKNOWN:"Остановлен после неизвестного результата",ACCEPT_BREAK:"Выход после пребывания внутри",
  QUALIFICATION_FAILED:"Недостаточная история места",REACTION_REJECTION:"Подтверждён возврат на сторону подхода",REACTION_ACCEPT_BREAK:"Выход подтвердился после пребывания внутри",
  FAST_PASS_WITHOUT_ACCEPTANCE:"Проход подтвердился до пребывания внутри",SPREAD:"Спред выше допуска",WATCH_EXPIRED:"Время наблюдения истекло",SESSION_CUTOFF:"Окно новых сигналов закрыто",
  INVALID_QUOTE:"Котировка невалидна",EPOCH_CHANGE:"Сменилась эпоха источника",QUOTE_AGE_EXPIRED:"Возраст котировки достиг предела",
  WAITING_FOR_REACTION:"Ожидается реакция у POI",WAITING_FOR_CONFIRMATION:"Реакция началась; подтверждения ещё нет",
  ACCEPTED_IN:"Пребывание внутри подтверждено",REJECTION_PENDING:"Началась реакция отказа",ACCEPT_BREAK_PENDING:"Движение за противоположный край",REACTION_CANCELLED:"Реакция прервалась",REACTION_CONFIRMED:"Реакция подтверждена",
  prior_visits:"Прежние визиты",previous_dwell_seconds:"Последнее пребывание",recent_three_dwell_seconds:"Сумма последних трёх пребываний",previous_departure_age_seconds:"Давность ухода",completed_history_known:"Три прошлых эпизода известны",
  orders:"Заявки",complete:"Завершённые сделки",win_fraction:"Доля прибыльных",fully_observed:"Полностью наблюдаем",realized_net_per_oz:"Реализованный результат, $/oz",total_net_usd:"Результат при заданном размере, $",
  realized_max_drawdown_per_oz:"Просадка по закрытиям, $/oz",exposure_seconds:"Время в позиции, с",policy:"Выбор тактики",reverse:"Обратная сторона",long:"Всегда LONG",short:"Всегда SHORT",
  qualified_contact_immediate_fade:"Сразу против подхода · допущенные места",all_contacts_immediate_fade:"Сразу против подхода · все контакты",same_reaction_without_place_quality:"Та же реакция без фильтра места",
  reasons:"Причины решения",tactics:"Выбранные тактики",status:"Состояния",days:"По дням",ablation:"Проверка без фильтра места",limitations:"Ограничения",elapsed_seconds:"Время расчёта, с",
  NO_SIGNAL:"Предложения нет",ENTRY_PENDING:"Заявка на вход ожидает исполнения",POSITION_OPEN:"Позиция открыта",
  EXIT_PENDING_TAKE:"Цель сработала; выход ожидает исполнения",EXIT_PENDING_STOP:"Стоп сработал; выход ожидает исполнения",EXIT_PENDING_TIME:"Срок истёк; выход ожидает исполнения",EXIT_PENDING_TIMEOUT:"Срок истёк; выход ожидает исполнения",
  CONTACT:"Повторный контакт",QUALIFY:"Проверка места",ABANDON:"Наблюдение прервано",SIGNAL_SPREAD:"Спред подтверждения",
};
function text(value){if(value===null||value===undefined)return "—";if(typeof value==="object")return Object.entries(value).map(([key,item])=>`${LABEL[key]||key}: ${text(item)}`).join(" · ");return LABEL[value]||String(value);}
function scalar(value){if(value===null||value===undefined)return "неизвестно";if(typeof value==="boolean")return value?"да":"нет";if(typeof value==="number")return num(value,Number.isInteger(value)?0:3);if(Array.isArray(value))return value.map(scalar).join(", ");return String(value);}
function cursor(){return Number(S.state?.cursor_seconds||0);}
function horizon(){return Number(S.state?.horizon_seconds||240);}
function isoClock(iso,full=true){const match=typeof iso==="string"?iso.match(/T(\d{2}:\d{2}:\d{2})(?:\.\d+)?(?:Z|\+00:00)$/):null;return match?match[1].slice(0,full?8:5):null;}
function utcNs(iso){const match=(iso||"").match(/^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(?:Z|\+00:00)$/);return match?BigInt(Date.parse(match[1]+"Z"))*1000000n+BigInt((match[2]||"").padEnd(9,"0")):null;}
function originNs(){return typeof S.state?.origin_ns==="string"?BigInt(S.state.origin_ns):utcNs(S.state?.origin_utc);}
function relativeUtc(iso){try{const value=utcNs(iso),origin=originNs();return value===null||origin===null?null:Number(value-origin)/1e9;}catch{return null;}}
function clockAt(seconds,full=true,exact=null){const given=isoClock(exact,full);if(given)return given;if(!finite(seconds))return "—";try{const origin=originNs();if(origin===null)return `${num(seconds,1)} с`;const ns=origin+BigInt(Math.round(Number(seconds)*1e9));return new Date(Number(ns/1000000000n)*1000).toISOString().slice(11,full?19:16);}catch{return `${num(seconds,1)} с`;}}
function duration(value){return finite(value)?`${Number(value)>0&&Number(value)<.001?"<0,001":num(value,3)} с`:"—";}
function shown(seconds){return finite(seconds)&&Number(seconds)>=0&&Number(seconds)<=cursor()+1e-9;}
function quotePoints(){return (S.state?.quotes||[]).map(p=>({seconds:Number(p[0]),price:finite(p[1])?Number(p[1]):null,valid:finite(p[1])})).filter(p=>finite(p.seconds)&&p.seconds<=cursor()+1e-9);}
function sideName(side){return side===1||side==="LONG"||side==="long"?"LONG":side===-1||side==="SHORT"||side==="short"?"SHORT":"—";}
function fail(message){$("message").textContent=message||"";$("message").hidden=!message;$("connection").textContent=message?"Ошибка запроса":"Причинный просмотр · UTC";}
async function request(url,data){const response=await fetch(url,{method:data===undefined?"GET":"POST",headers:data===undefined?{}:{"Content-Type":"application/json"},body:data===undefined?undefined:JSON.stringify(data),cache:"no-store"});const body=await response.json();if(!response.ok)throw new Error(body.error||`Ошибка сервера ${response.status}`);return body;}
function controls(){const disabled=S.busy||!S.state,finished=!!S.state?.finished||cursor()>=horizon();$("scene").disabled=S.busy;$("reset").disabled=disabled;$("download").disabled=!S.state;document.querySelectorAll("[data-step],#finish").forEach(button=>{button.disabled=disabled||finished;});}
async function loadScene(id){const token=++S.requestId;S.busy=true;controls();fail("");try{const state=await request("/api/session",{scene_id:id});if(token!==S.requestId)return;S.state=state;S.repeated=S.seen.has(id);S.seen.add(id);S.hover=null;render();}catch(error){fail(error.message);}finally{if(token===S.requestId){S.busy=false;controls();}}}
async function mutate(url,payload){if(S.busy||!S.state)return;S.busy=true;controls();fail("");try{S.state=await request(url,{session_id:S.state.session_id,...payload});if(url==="/api/reset")S.repeated=true;S.hover=null;render();}catch(error){fail(error.message);}finally{S.busy=false;controls();}}
function facts(id,rows){$(id).innerHTML=factsHtml(rows);}
function factsHtml(rows){return rows.filter(row=>row[1]!==undefined).map(([name,value])=>`<div><span>${esc(name)}</span><strong>${esc(value)}</strong></div>`).join("");}
function render(){
  const s=S.state;if(!s)return;const p=s.poi||{},past=s.past||{},points=quotePoints(),last=points.at(-1);
  $("quote").textContent=num(last?.price,2);
  $("clock").textContent=`${(s.origin_utc||"").slice(0,10)} · ${clockAt(cursor())} UTC`;
  $("scene-title").textContent=s.title||S.scenes.find(scene=>scene.id===s.scene_id)?.title||"Взаимодействие с POI";
  $("approach").textContent=p.approach_side===1?"Подход сверху":p.approach_side===-1?"Подход снизу":"Сторона подхода";
  $("elapsed").textContent=`${num(cursor(),1)} / ${num(horizon(),0)} с`;
  $("progress-fill").style.width=`${Math.min(100,100*cursor()/horizon())}%`;
  $("visibility-note").textContent=(cursor()===0?"На t0 видны только прошлое и входные условия. Решение появится по мере наблюдения.":`Раскрыто ${num(cursor(),1)} с. Показаны уже известные решения и исполнения.`)+" График уплотнён; условия проверяются по исходным публикациям.";
  $("repeated").hidden=!S.repeated;$("chart-empty").hidden=points.length>0;
  $("place-title").textContent=`POI ${num(p.low,1)}–${num(p.high,1)}`;
  facts("past-facts",[
    ["Bid при первом контакте",num(s.origin_bid,2)],
    ["Прежние визиты",finite(past.prior_visits)?num(past.prior_visits,0):"—"],
    ["Последнее пребывание",duration(past.previous_dwell_seconds)],
    ["Последние три пребывания",duration(past.recent_three_dwell_seconds)],
    ["Отсутствие в POI",duration(past.absence_seconds)],
    ["Начало прежнего визита",past.visit_start_utc?`${isoClock(past.visit_start_utc)} UTC`:undefined],
    ["Подтверждённый уход",past.departure_utc?`${isoClock(past.departure_utc)} UTC`:undefined],
  ]);
  renderGates();renderMachine();renderTrace();renderExecution("bid");renderExecution("bbo");controls();drawChart();
}
function renderGates(){
  const gates=S.state.gates||[],passed=gates.filter(g=>g.passed===true).length;
  $("gate-count").textContent=`${passed} / ${gates.length} условий`;
  $("gate-count").className=`badge ${gates.some(g=>g.passed===false)?"warning":""}`;
  $("gates").innerHTML=gates.length?gates.map(g=>{const unit=g.id?.endsWith("seconds")?" с":g.id?.endsWith("ticks")?" тиков":"",operator=first(g.operator,["previous_departure_age_seconds","signal_spread_ticks"].includes(g.id)?"≤":typeof g.threshold==="number"?"≥":""),condition=`${operator} ${scalar(g.threshold)}${unit}`.trim();return `<div class="gate ${g.passed===true?"pass":g.passed===false?"fail":""}"><span class="gate-icon">${g.passed===true?"✓":g.passed===false?"×":"?"}</span><span class="gate-title">${esc(g.label||text(g.id))}</span><span class="gate-values"><strong>${esc(scalar(g.actual)+unit)}</strong><br>нужно: ${esc(condition)}</span></div>`;}).join(""):"<p class='small-note'>Условия пока не предоставлены.</p>";
}
function renderMachine(){
  const m=S.state.machine||{},signalVisible=shown(m.decision_seconds),status=m.status||"WATCH",terminal=["WAIT","UNSUPPORTED"].includes(status);
  $("machine-title").textContent=text(status);$("machine-status").textContent=status;
  $("machine-status").className=`badge ${status==="SIGNAL"?"signal":status==="WAIT"?"warning":status==="UNSUPPORTED"?"error":""}`;
  $("machine-reason").textContent=m.description||text(m.reason)||"Наблюдение за реакцией";
  $("machine-description").textContent=m.detail||"";$("machine-description").hidden=!m.detail;
  facts("machine-facts",[
    ["Тактика",m.tactic_label|| (m.tactic?text(m.tactic):terminal?"Не выбрана":"пока не выбрана")],
    ["Сторона",signalVisible?sideName(m.side):terminal?"Не выбрана":"пока не определена"],
    ["Решение после контакта",signalVisible?duration(m.decision_seconds):terminal?"Наблюдение завершено":"ещё не принято"],
    ["Состояние портфеля",m.portfolio_status==="NO_SIGNAL"&&status==="WATCH"?"Предложения ещё нет":m.portfolio_status?text(m.portfolio_status):"—"],
  ]);
  $("portfolio-description").textContent=terminal&&m.portfolio_status==="NO_SIGNAL"?"Наблюдение завершено без заявки.":m.portfolio_description||"";$("portfolio-description").hidden=!$("portfolio-description").textContent;
}
function renderTrace(){
  const m=S.state.machine||{},trace=(m.trace||[]).filter(row=>shown(row.seconds));
  const machineRows=new Set(trace);
  if(m.status==="SIGNAL"&&shown(m.decision_seconds))for(const mode of ["bid","bbo"]){
    const ex=S.state.execution?.[mode],name=mode==="bid"?"Bid":"BBO";if(!ex)continue;
    if(ex.state==="NOT_ORDERED")trace.push({seconds:m.decision_seconds,event:`Заявка ${name} не передана`,reason:ex.description||text(ex.reason)});
    else trace.push({seconds:m.decision_seconds,event:`Заявка ${name} принята`,reason:`Ожидание допустимой публикации после задержки ${num(S.protocol.execution?.latency_ms??100,0)} мс.`});
    if(shown(ex.entry_seconds))trace.push({seconds:ex.entry_seconds,event:`FILL ${name}`,reason:`${sideName(ex.side)} по ${num(ex.entry_price,2)}; фиксируются стоп ${num(ex.stop_price,2)} и цель ${num(ex.take_price,2)}.`});
    if(shown(ex.trigger_seconds))trace.push({seconds:ex.trigger_seconds,event:`Триггер выхода ${name}`,reason:text(ex.reason)});
    if(ex.state==="COMPLETE"&&shown(ex.exit_seconds))trace.push({seconds:ex.exit_seconds,event:`EXIT ${name}`,reason:`${text(ex.reason)} · ${num(ex.exit_price,2)} · закрыто ${signed(ex.net_per_oz)} $/oz.`});
    if(ex.state==="CENSORED"&&shown(ex.censor_seconds))trace.push({seconds:ex.censor_seconds,event:`Данные ${name} потеряны`,reason:"Полный результат остаётся неизвестным."});
  }
  trace.sort((a,b)=>Number(a.seconds)-Number(b.seconds));
  const intermediate=trace.filter(row=>["REJECTION_PENDING","ACCEPT_BREAK_PENDING","REACTION_CANCELLED"].includes(row.event));
  const latest=new Set(intermediate.slice(-2)),cancelled=trace.filter(row=>row.event==="REACTION_CANCELLED").length;
  const concise=trace.filter(row=>!machineRows.has(row)||["WATCH","ACCEPTED_IN","SIGNAL","WAIT","ABANDON","REACTION_CONFIRMED"].includes(row.event)||latest.has(row));
  $("trace-status").textContent=`${concise.length} ключевых / ${trace.length} всего · +${num(cursor(),1)} с`;
  $("trace").innerHTML=trace.length?`<p class="trace-summary">Прервано проб реакции: <strong>${cancelled}</strong>. ${intermediate.length>2?`Из ${intermediate.length} промежуточных изменений показаны последние два. `:""}Полная последовательность сохранена ниже.</p>${traceRows(concise)}<details class="raw-trace"><summary>Полный журнал · ${trace.length} записей</summary><div>${traceRows(trace,true)}</div></details>`:"<p>Новых решений ещё нет. Машина использует только раскрытую часть записи.</p>";
}
function traceRows(rows,raw=false){return rows.map(row=>{const event=row.event||"Наблюдение",kind=/SIGNAL/.test(event)?"signal":/FILL|ENTRY/.test(event)?"fill":/EXIT|CLOSE/.test(event)?"exit":"";return `<div class="trace-row ${kind}"><time>+${num(row.seconds,3)} с</time><strong>${esc(text(event))}${raw&&text(event)!==event?`<small>${esc(event)}</small>`:""}</strong><span>${esc(text(row.reason||row.description||""))}</span></div>`;}).join("");}
function renderExecution(mode){
  const ex=S.state.execution?.[mode]||{state:"NOT_ORDERED"},state=ex.state||"NOT_ORDERED";
  const entered=shown(ex.entry_seconds),exited=state==="COMPLETE"&&shown(ex.exit_seconds),censored=state==="CENSORED";
  $(mode+"-state").textContent=text(state);$(mode+"-state").className=`badge ${censored?"warning":exited?"success":""}`;
  if(!entered){
    const blocked=state==="NOT_ORDERED"&&["BUSY","COOLDOWN","HALTED_UNKNOWN"].includes(ex.reason),terminalNoSignal=state==="NOT_ORDERED"&&ex.reason==="NO_SIGNAL"&&["WAIT","UNSUPPORTED"].includes(S.state.machine?.status);
    const explanation=blocked?"Этот сигнал пропущен. Новая заявка по нему не отправляется.":terminalNoSignal?"Алгоритм завершил наблюдение без заявки.":state==="PENDING"?"Решение уже принято. Ожидаем допустимую публикацию после задержки заявки; цена исполнения ещё неизвестна.":state==="EMPTY"?"Заявка не получила допустимого исполнения за установленный срок.":state==="CENSORED"?"Данных недостаточно, чтобы установить исполнение или его результат.":"Заявка пока не отправлена. Будущий результат здесь не раскрывается.";
    const reason=terminalNoSignal?(S.state.machine?.description||text(S.state.machine?.reason)):(ex.description||text(ex.reason));
    $(mode+"-body").innerHTML=`<p class="execution-empty">${esc(explanation)}${ex.reason?`<br>${esc(reason)}`:""}</p>`;return;
  }
  const side=sideName(ex.side),result=exited&&finite(ex.net_per_oz)?`${signed(ex.net_per_oz)} $/oz`:censored?"UNKNOWN":"результат не закрыт";
  const resultClass=exited&&finite(ex.net_per_oz)?Number(ex.net_per_oz)>0?"positive":Number(ex.net_per_oz)<0?"negative":"":"";
  const left=[
    ["Вход",`${num(ex.entry_price,2)} · +${num(ex.entry_seconds,3)} с`],
    ["Стоп от исполнения",num(ex.stop_price,2)],
    ["Цель от исполнения",num(ex.take_price,2)],
  ];
  const right=exited?[
    ["Выход",`${num(ex.exit_price,2)} · +${num(ex.exit_seconds,3)} с`],
    ["Причина выхода",text(ex.reason)],
    ["Встречный ход, $/oz",num(ex.mae_per_oz,3)],
    ["Благоприятный ход, $/oz",num(ex.mfe_per_oz,3)],
    ["До комиссии, $/oz",finite(ex.gross_per_oz)?signed(ex.gross_per_oz):undefined],
    ["Комиссия за круг, $/oz",finite(ex.fee_per_oz)?num(ex.fee_per_oz,2):undefined],
  ]:[
    ["Прошло после входа",duration(Math.max(0,cursor()-Number(ex.entry_seconds)))],
    ["Состояние операции",text(ex.reason)],
    ["Граница сработала",shown(ex.trigger_seconds)?`+${num(ex.trigger_seconds,3)} с`:undefined],
    ["Выход",censored?"не установлен":"пока не наступил"],
  ];
  $(mode+"-body").innerHTML=`${censored?"<div class='ticket-unknown'>Полный результат неизвестен: наблюдение прервано. Известный вход сохраняется, PnL не подменяется нулём.</div>":""}<div class="ticket-top"><div class="ticket-side ${side==="SHORT"?"short":""}">${esc(side)}<small>Фактическое исполнение в модели</small></div><div class="result ${resultClass}">${esc(result)}<small>${exited?"Закрытый результат":"Оценка результата ещё недоступна"}</small></div></div><div class="ticket-facts"><div class="facts">${factsHtml(left)}</div><div class="facts">${factsHtml(right)}</div></div>`;
}
function canvas(){const el=$("price-chart"),rect=el.getBoundingClientRect();if(!rect.width||!rect.height)return null;const ratio=window.devicePixelRatio||1;el.width=Math.round(rect.width*ratio);el.height=Math.round(rect.height*ratio);const ctx=el.getContext("2d");ctx.setTransform(ratio,0,0,ratio,0,0);ctx.font="10px Segoe UI, sans-serif";return {ctx,w:rect.width,h:rect.height};}
function drawChart(){
  const base=canvas(),s=S.state;if(!base||!s)return;const all=quotePoints();if(!all.length)return;
  const {ctx,w,h}=base,p=s.poi||{},past=s.past||{},m=s.machine||{},bid=s.execution?.bid||{},bbo=s.execution?.bbo||{},windowValue=$("window").value;
  let visitStart=first(past.visit_start_seconds,past.previous_visit_start_seconds);
  if(!finite(visitStart))visitStart=relativeUtc(past.visit_start_utc);
  const minX=windowValue==="all"?Math.min(-30,all[0].seconds):windowValue==="episode"?Math.max(all[0].seconds,Math.min(-120,Number(first(visitStart,-300))-60)):-Number(windowValue),maxX=horizon();
  const points=all.filter(q=>q.seconds>=minX),values=points.filter(q=>q.valid).map(q=>q.price);
  [p.low,p.high].filter(finite).forEach(value=>values.push(Number(value)));
  if(shown(bid.entry_seconds))[bid.entry_price,bid.stop_price,bid.take_price].filter(finite).forEach(value=>values.push(Number(value)));
  let minY=Math.min(...values),maxY=Math.max(...values),pad=Math.max(.35,(maxY-minY)*.13);minY-=pad;maxY+=pad;
  const plot={x:14,y:29,w:Math.max(30,w-87),h:h-63},x=value=>plot.x+(value-minX)/(maxX-minX)*plot.w,y=value=>plot.y+(maxY-value)/(maxY-minY)*plot.h;
  ctx.fillStyle=C.muted;ctx.textAlign="left";ctx.fillText("BID · $/oz",14,13);ctx.strokeStyle=C.grid;
  for(let i=0;i<=5;i++){const value=minY+(maxY-minY)*i/5;ctx.beginPath();ctx.moveTo(plot.x,y(value));ctx.lineTo(plot.x+plot.w,y(value));ctx.stroke();ctx.fillText(num(value,2),plot.x+plot.w+8,y(value)+3);}
  ctx.textAlign="center";const ticks=w<600?4:7;
  for(let i=0;i<=ticks;i++){const value=minX+(maxX-minX)*i/ticks;ctx.strokeStyle="#253337";ctx.beginPath();ctx.moveTo(x(value),plot.y);ctx.lineTo(x(value),plot.y+plot.h);ctx.stroke();ctx.fillStyle=C.muted;ctx.fillText(clockAt(value,false),x(value),h-10);}
  ctx.save();ctx.beginPath();ctx.rect(plot.x,plot.y,plot.w,plot.h);ctx.clip();
  const departure=first(past.departure_seconds,relativeUtc(past.departure_utc));
  if(finite(visitStart)&&finite(departure)&&Number(departure)<=0){ctx.fillStyle="#b7a1d712";ctx.fillRect(x(visitStart),plot.y,x(departure)-x(visitStart),plot.h);ctx.fillStyle=C.violet;ctx.textAlign="left";ctx.fillText("прошлый визит",Math.max(plot.x+5,x(visitStart)+5),plot.y+14);}
  if(finite(p.low)&&finite(p.high)){ctx.fillStyle="#ddc38c18";ctx.fillRect(plot.x,y(p.high),plot.w,y(p.low)-y(p.high));horizontal(p.low,C.amber,"",[3,6]);horizontal(p.high,C.amber,`POI ${num(p.low,1)}–${num(p.high,1)}`,[3,6]);}
  if(cursor()<maxX){ctx.fillStyle="#10171973";ctx.fillRect(x(cursor()),plot.y,x(maxX)-x(cursor()),plot.h);}
  vertical(0,"#b6cac6","t0 · контакт",plot.y+14,[3,5]);
  ctx.strokeStyle=C.bid;ctx.lineWidth=1.25;ctx.beginPath();let active=false;
  for(const q of points){if(!q.valid){active=false;continue;}if(active)ctx.lineTo(x(q.seconds),y(q.price));else{ctx.moveTo(x(q.seconds),y(q.price));active=true;}}ctx.stroke();
  const last=points.at(-1);if(last?.valid){ctx.fillStyle=C.bid;ctx.beginPath();ctx.arc(x(last.seconds),y(last.price),3,0,Math.PI*2);ctx.fill();}
  if(shown(m.decision_seconds))vertical(Number(m.decision_seconds),m.status==="SIGNAL"?C.violet:C.amber,`${m.status==="SIGNAL"?`Сигнал ${sideName(m.side)}`:m.status==="WAIT"?"WAIT":"Решение"} +${num(m.decision_seconds,3)} с`,plot.y+33,[2,5]);
  if(shown(bid.entry_seconds)){
    vertical(Number(bid.entry_seconds),C.green,`Вход Bid +${num(bid.entry_seconds,3)} с`,plot.y+51,[2,4]);
    horizontal(bid.entry_price,"#b6cac6","вход Bid",[2,5],Math.max(0,Number(bid.entry_seconds)));
    horizontal(bid.stop_price,C.red,"стоп Bid",[5,5],Math.max(0,Number(bid.entry_seconds)));
    horizontal(bid.take_price,C.green,"цель Bid",[5,5],Math.max(0,Number(bid.entry_seconds)));
  }
  if(bid.state==="COMPLETE"&&shown(bid.exit_seconds))vertical(Number(bid.exit_seconds),C.red,`Выход Bid +${num(bid.exit_seconds,3)} с`,plot.y+69,[2,5]);
  if(shown(bbo.entry_seconds)&&(!shown(bid.entry_seconds)||Math.abs(Number(bbo.entry_seconds)-Number(bid.entry_seconds))>.000001))vertical(Number(bbo.entry_seconds),"#73a69a",`Вход BBO +${num(bbo.entry_seconds,3)} с`,plot.y+87,[1,5]);
  if(bbo.state==="COMPLETE"&&shown(bbo.exit_seconds)&&(!shown(bid.exit_seconds)||Math.abs(Number(bbo.exit_seconds)-Number(bid.exit_seconds))>.000001))vertical(Number(bbo.exit_seconds),"#d4a88c",`Выход BBO +${num(bbo.exit_seconds,3)} с`,plot.y+105,[1,5]);
  if(S.hover){ctx.strokeStyle="#b8ccc766";ctx.setLineDash([3,5]);ctx.beginPath();ctx.moveTo(S.hover.x,plot.y);ctx.lineTo(S.hover.x,plot.y+plot.h);ctx.stroke();ctx.setLineDash([]);}
  ctx.restore();if(cursor()<maxX&&x(maxX)-x(cursor())>65){ctx.fillStyle=C.muted;ctx.textAlign="center";ctx.fillText("ещё скрыто",(x(cursor())+x(maxX))/2,plot.y+plot.h-12);}
  S.chart={plot,minX,maxX,points};
  function horizontal(value,color,title,dash,start=minX){if(!finite(value))return;ctx.strokeStyle=color;ctx.lineWidth=.8;ctx.setLineDash(dash);ctx.beginPath();ctx.moveTo(x(Math.max(minX,start)),y(value));ctx.lineTo(plot.x+plot.w,y(value));ctx.stroke();ctx.setLineDash([]);if(title){const planLabel=title==="стоп Bid"||title==="цель Bid";ctx.fillStyle=color;ctx.textAlign=planLabel?"right":"left";ctx.fillText(title,planLabel?plot.x+plot.w-5:Math.max(plot.x+6,x(start)+5),y(value)-5);}}
  function vertical(value,color,title,lane,dash){if(value<minX||value>maxX)return;ctx.strokeStyle=color;ctx.lineWidth=.8;ctx.setLineDash(dash);ctx.beginPath();ctx.moveTo(x(value),plot.y);ctx.lineTo(x(value),plot.y+plot.h);ctx.stroke();ctx.setLineDash([]);const width=Math.min(plot.w-10,(ctx.measureText(title)?.width||title.length*5.5)+9),left=Math.max(plot.x+4,Math.min(x(value)+5,plot.x+plot.w-width-4));ctx.fillStyle="#152124ed";ctx.fillRect(left-3,lane-11,width+3,16);ctx.fillStyle=color;ctx.textAlign="left";ctx.fillText(title,left,lane,width-4);}
}
async function loadSummary(){if(S.summaryLoading||S.summary)return;S.summaryLoading=true;try{S.summary=await request("/api/summary");renderSummary();}catch(error){$("summary-scope").textContent=`Не удалось загрузить агрегат: ${error.message}`;}finally{S.summaryLoading=false;}}
function metricTable(object){const rows=[];function visit(value,path){if(value&&typeof value==="object"&&!Array.isArray(value)){for(const [key,entry] of Object.entries(value))visit(entry,path.concat(text(key)));}else rows.push([path.join(" · "),scalar(value)]);}visit(object,[]);return `<table class="summary-table"><tbody>${rows.map(([key,value])=>`<tr><td>${esc(key)}</td><td>${esc(value)}</td></tr>`).join("")}</tbody></table>`;}
function comparisonTable(rows){return `<div class="comparison-scroll"><table class="summary-table comparison-table"><thead><tr><th>Правило</th><th>Сделки</th><th>Сумма, $/oz</th><th>Доля +</th></tr></thead><tbody>${Object.entries(rows||{}).map(([name,row])=>`<tr><td>${esc(text(name))}</td><td>${esc(num(first(row.complete,row.completed,row.trades),0))}</td><td>${esc(signed(row.total_net_per_oz))}</td><td>${finite(row.win_fraction)?`${num(100*row.win_fraction,1)}%`:"—"}</td></tr>`).join("")}</tbody></table></div>`;}
function summaryMode(mode,data){
  if(!data?.sequential)return `<div class="summary-group"><h3>${esc(text(mode))}</h3>${metricTable(data)}</div>`;
  const policy=data.sequential.policy||{},primary={};
  for(const key of ["orders","complete","wins","losses","censored","empty","total_net_per_oz","mean_net_per_oz","realized_max_drawdown_per_oz"])if(key in policy)primary[key]=policy[key];
  return `<div class="summary-group"><h3>${esc(text(mode))} · одна позиция</h3>${metricTable(primary)}${policy.fully_observed===false?"<p class='summary-note'>Есть неизвестный результат: полная сумма не установлена.</p>":""}<details class="summary-note"><summary>Сравнение последовательных счетов</summary><p>Время занятости позиции различается между правилами.</p>${comparisonTable(data.sequential)}</details><details class="summary-note"><summary>Стороны на одних и тех же сигналах</summary><p>Независимые пробы могут перекрываться. Это сравнение направления, а не один торговый счёт.</p>${comparisonTable(data.independent_common_signals)}</details><details class="summary-note"><summary>Случайная сторона и WAIT</summary>${metricTable({"Случайная сторона · последовательный счёт":data.coins_sequential,"Случайная сторона · общие сигналы":data.coins_common_signals,WAIT:data.wait})}</details></div>`;
}
function renderSummary(){
  const report=S.summary;if(!report)return;
  $("summary-scope").textContent="Две ранее исследованные даты, фиксированные правила без обучения и подбора. BID-диагностика и отдельный сценарий BBO с издержками. Агрегат относится ко всему прогону и не является прогнозом текущего примера. Торговое преимущество этим просмотром не устанавливается.";
  const counts=report.counts||{};
  $("summary-counts").innerHTML=Object.entries(counts).filter(([,value])=>value===null||typeof value!=="object").map(([key,value])=>`<article class="count-card"><span>${esc(text(key))}</span><strong>${esc(scalar(value))}</strong></article>`).join("");
  const metrics=report.metrics||{},entries=Object.entries(metrics),nested=entries.some(([,value])=>value&&typeof value==="object"&&!Array.isArray(value));
  $("summary-metrics").innerHTML=nested?entries.map(([key,value])=>summaryMode(key,value)).join(""):metricTable(metrics);
  const extras=Object.entries(report).filter(([key])=>!["scope","counts","metrics","protocol"].includes(key));
  const nestedCounts=Object.entries(counts).filter(([,value])=>value&&typeof value==="object").map(([key,value])=>`<details class="summary-note"><summary>${esc(text(key))}</summary>${metricTable(value)}</details>`).join("");
  $("summary-extra").innerHTML=nestedCounts+(report.scope?`<details class="summary-note"><summary>Исходная формулировка области исследования</summary><p>${esc(report.scope)}</p></details>`:"")+extras.map(([key,value])=>value&&typeof value==="object"?`<details class="summary-note"><summary>${esc(text(key))}</summary>${Array.isArray(value)&&value.some(v=>v&&typeof v==="object")?value.map((row,i)=>`<div class="summary-note">${metricTable({[i+1]:row})}</div>`).join(""):metricTable(value)}</details>`:`<p class="summary-note">${esc(text(key))}: ${esc(scalar(value))}</p>`).join("");
}
$("scene").addEventListener("change",event=>loadScene(event.target.value));
$("reset").addEventListener("click",()=>mutate("/api/reset",{}));
document.querySelectorAll("[data-step]").forEach(button=>button.addEventListener("click",()=>mutate("/api/advance",{seconds:Number(button.dataset.step)})));
$("finish").addEventListener("click",()=>mutate("/api/advance",{seconds:Math.max(.1,horizon()-cursor())}));
$("window").addEventListener("change",drawChart);window.addEventListener("resize",drawChart);
$("aggregate").addEventListener("toggle",()=>{if($("aggregate").open)loadSummary();});
$("download").addEventListener("click",()=>{if(!S.state)return;const url=URL.createObjectURL(new Blob([JSON.stringify({scope:"revealed prefix only; mechanical strategy, no fitted model",state:S.state},null,2)],{type:"application/json"})),a=document.createElement("a");a.href=url;a.download=`poi-trader-${S.state.scene_id}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
$("price-chart").addEventListener("pointermove",event=>{const g=S.chart;if(!g||!g.points.length)return;const px=event.clientX-event.currentTarget.getBoundingClientRect().left,seconds=g.minX+(px-g.plot.x)/g.plot.w*(g.maxX-g.minX);if(px<g.plot.x||px>g.plot.x+g.plot.w||seconds>cursor()){S.hover=null;$("chart-hover").hidden=true;drawChart();return;}let low=0,high=g.points.length-1;while(low<high){const mid=(low+high)>>1;if(g.points[mid].seconds<seconds)low=mid+1;else high=mid;}let q=g.points[low];if(low&&Math.abs(g.points[low-1].seconds-seconds)<Math.abs(q.seconds-seconds))q=g.points[low-1];S.hover={x:px};$("chart-hover").textContent=`${clockAt(q.seconds)} UTC · Bid ${num(q.price,2)}\n${q.seconds<0?"До контакта":"После контакта"}: ${num(q.seconds,3)} с${q.valid?"":" · наблюдение отсутствует"}`;$("chart-hover").hidden=false;drawChart();});
$("price-chart").addEventListener("pointerleave",()=>{S.hover=null;$("chart-hover").hidden=true;drawChart();});
async function init(){controls();try{const catalog=await request("/api/scenes");S.scenes=catalog.scenes||[];S.protocol=catalog.protocol||{};if(!S.scenes.length)throw new Error("Подготовленные примеры не найдены.");$("scene").innerHTML=S.scenes.map(scene=>`<option value="${esc(scene.id)}">${esc(scene.title||scene.id)}</option>`).join("");const execution=S.protocol.execution||{};if(finite(execution.latency_ms)&&finite(execution.fee_roundtrip_per_oz))$("economic-note").textContent=`Bid / Ask · задержка ${num(execution.latency_ms,0)} мс · комиссия за круг ${num(execution.fee_roundtrip_per_oz,2)} $/oz. Воздействие на рынок и очередь исполнения не моделируются.`;await loadScene(S.scenes[0].id);}catch(error){fail(error.message);}controls();}
init();
