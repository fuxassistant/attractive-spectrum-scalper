"""A local, portable inspector of sealed prefix images and their physical exits."""
import base64
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def records():
    indexed=json.loads((HERE/"prefix_cases.json").read_text())["cases"]
    blind={c["case_id"]:c for c in json.loads((HERE/"blind_review.json").read_text(encoding="utf-8"))["cases"]}
    result={c["case_id"]:c for c in json.loads((HERE/"outcome_review.json").read_text(encoding="utf-8"))["cases"]}
    observed={c["case_id"]:c for c in json.loads((HERE/"revealed_cases.json").read_text())["cases"]}
    rows=[]
    for row in indexed:
        cid=row["case_id"]
        r={**row,"observation":blind[cid]["observations"][0],"expectation":blind[cid]["inference"],
           "blind_action":blind[cid]["action"],"audit":result[cid]["observed_outcome"],
           "execution":result[cid]["execution_check"],"cash":observed[cid]["actual_cash"]}
        for field in ["prefix","outcome"]:
            data=(HERE/field/(cid+".png")).read_bytes()
            r[field]="data:image/png;base64,"+base64.b64encode(data).decode()
        rows.append(r)
    return rows


PAGE="""<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GC · Малые Renko</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f7f8f7;color:#24343a;font:15px/1.5 Inter,"Segoe UI",sans-serif}
main{max-width:1360px;margin:auto;padding:24px clamp(12px,3vw,46px) 40px}h1{font-weight:650;font-size:clamp(22px,3vw,34px);margin:0 0 4px}
.sub{color:#526268;margin:0 0 20px}nav{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:12px 0}
button,select{font:inherit;border:1px solid #aab7b8;background:white;color:inherit;border-radius:4px;padding:5px 10px;min-height:38px}
button{cursor:pointer}button[aria-pressed=true]{background:#244d50;color:white;border-color:#244d50}
.grid{display:grid;grid-template-columns:minmax(0,1fr);gap:16px}
.grid.dual{grid-template-columns:repeat(2,minmax(0,1fr))}article{min-width:0;background:#fff;border:1px solid #d5dedc;border-radius:5px;overflow:hidden}
img{display:block;width:100%;height:auto}article p{padding:0 15px;margin:8px 0 14px}small{display:block;color:#53636a;margin:16px 0}
@media(max-width:900px){.grid.dual{grid-template-columns:minmax(0,1fr)}main{padding-top:12px}}
</style><main><h1>Решение на малом кирпиче GC</h1>
<p class="sub">Двенадцать физических пакетов перед входом. Цель достигается при первом ходе в два тела от midpoint исполнения. Выход по встречному пакету или через 15 минут.</p>
<nav><label>Пример <select id="picker"></select></label><button id="show" aria-pressed="false">Раскрыть исход</button></nav>
<div class="grid" id="grid"><article><img id="past" alt="Цена и усилие до сигнала"><p id="note"></p><p id="hyp"></p></article>
<article id="after" hidden><img id="future" alt="Нативные котировки, касание и исполнение"><p id="audit"></p><p id="execution"></p></article></div>
<small>Цена в USD за унцию. Ноль на графике соответствует midpoint сигнала. На первой карте пунктирные ценовые ориентиры отложены от известного нуля. Истинные границы на второй карте привязаны к midpoint спустя 100 мс. Выборка примеров предназначена для чтения механики.</small>
</main><script id="records" type="application/json">__CASES__</script><script>
const rows=JSON.parse(document.getElementById('records').textContent);
const el=id=>document.getElementById(id);
const picker=el('picker');
rows.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=r.case_id+' · '+r.date+' · Re'+Math.round(100*r.scale)+' '+r.side;picker.append(o)});
let revealed=false;
function draw(){
 const r=rows[Number(picker.value)];el('past').src=r.prefix;el('future').src=r.outcome;
 el('note').textContent=r.observation;el('hyp').textContent=(r.blind_action==='ENTER'?'Войти. ':'Подождать. ')+r.expectation;
 el('audit').textContent=r.audit;el('execution').textContent=r.execution;el('after').hidden=!revealed;
 el('grid').classList.toggle('dual',revealed);el('show').setAttribute('aria-pressed',String(revealed));
 el('show').textContent=revealed?'Скрыть исход':'Раскрыть исход'
}
picker.addEventListener('change',()=>{revealed=false;draw()});el('show').addEventListener('click',()=>{revealed=!revealed;draw()});draw();
</script></html>"""


if __name__=="__main__":
    text=json.dumps(records(),ensure_ascii=False).replace("<","\\u003c")
    (HERE.parent/"GC_small_brick_examples.html").write_text(PAGE.replace("__CASES__",text),encoding="utf-8")
