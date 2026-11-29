const {chromium}=require('playwright');
const path=require('node:path');
const os=require('node:os');
const fs=require('node:fs');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');

async function main(){
  const b=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
  const errors=[];
  try{
    const page=await b.newPage({viewport:{width:760,height:850}});
    page.on('pageerror',error=>errors.push(error.message));
    await page.goto(pathToFileURL(path.join(os.tmpdir(),'gc-weekly-inspector-preview.html')).href);
    const frame=page.frameLocator('iframe');
    const f=frame.locator('[data-key="family"]');
    await f.waitFor();
    const familyNames=await f.locator('option').allTextContents();
    const receipt={families:familyNames,observed:0};
    for(const family of familyNames){
      await f.selectOption({label:family});
      const v=frame.locator('[data-key="variant"]');
      const variants=await v.locator('option').allTextContents();
      for(const variant of variants){
        await v.selectOption({label:variant});
        for(const week of ["all","2026-01-26","2026-08-31"]){
          await frame.locator('[data-key="week"]').selectOption(week);
          await frame.locator('[data-key="rule"]').selectOption(week==="all"?"1":"0");
          const state=await frame.locator('#gc-weekly-inspector').evaluate(root=>{
            const data=JSON.parse(document.getElementById('gc-weekly-inspector-data').textContent);
            const get=k=>root.querySelector('[data-key="'+k+'"]').value;
            const ix=get('week')==='all'?0:1+data.weeks.indexOf(get('week'));
            const num=data.families[get('family')][get('variant')].rows[ix][1+Number(get('rule'))][2];
            return [root.querySelector('[data-info="net"]').textContent,
              new Intl.NumberFormat('ru-RU',{minimumFractionDigits:1,maximumFractionDigits:1}).format(num)];
          });
          assert.equal(...state);
          receipt.observed++;
        }
      }
    }
    await page.setViewportSize({width:390,height:840});
    await frame.locator('[data-key="family"]').selectOption({label:familyNames[0]});
    await frame.locator('[data-key="variant"]').selectOption({label:'Основная'});
    await frame.locator('[data-key="week"]').selectOption("all");
    await frame.locator('[data-key="rule"]').selectOption("0");
    await page.waitForTimeout(120);
    const width=await frame.locator('#gc-weekly-inspector').evaluate(root=>[root.clientWidth,root.scrollWidth]);
    assert.ok(width[1]<=width[0]+2,JSON.stringify(width));
    await frame.locator('#gc-weekly-inspector').screenshot({path:path.join(__dirname,'inspector-mobile.png')});
    receipt.mobileWidth=390;
    receipt.errors=errors;
    assert.equal(errors.length,0);
    fs.writeFileSync(path.join(__dirname,'verification.json'),JSON.stringify(receipt,null,2));
    process.stdout.write(JSON.stringify(receipt));
  }finally{await b.close()}
}
main().catch(err=>{console.error(err);process.exitCode=1});
