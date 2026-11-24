const {chromium} = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');

async function main() {
  const browser = await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1160,height:900}});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(pathToFileURL(path.join(__dirname,'..','GC_training_cases.html')).href);
    await page.waitForSelector('#price .main-svg');
    for(const id of await page.locator('#example option').evaluateAll(opts=>opts.map(o=>o.value))){
      await page.selectOption('#example',id);
      assert.equal(await page.locator('#outcome').isVisible(),false);
      await page.waitForFunction(()=>document.getElementById('price').data[0].x.every(x=>x<=0));
      for(const scale of ['50','100','150','200','500']){
        await page.selectOption('#scale',scale);
        assert.equal(await page.locator('#price').evaluate(p=>p.data[1].name),'Закрытия Re'+scale);
      }
      await page.click('#reveal');
      assert.equal(await page.locator('#outcome').isVisible(),true);
      await page.selectOption('#alpha','2');
      await page.selectOption('#side','1');
      await page.selectOption('#net','lstm');
      assert.ok((await page.locator('#verdict').innerText()).includes('оценка пути'));
      await page.waitForFunction(()=>document.getElementById('price').data[0].x.some(x=>x>0));
    }
    await page.selectOption('#example','W04');
    await page.selectOption('#window','15');
    await page.selectOption('#side','0');
    await page.click('#reveal');
    await page.screenshot({path:path.join(__dirname,'case-desktop.png'),fullPage:true});
    await page.setViewportSize({width:390,height:844});
    await page.waitForTimeout(350);
    const widths=await page.evaluate(()=>[document.documentElement.clientWidth,document.documentElement.scrollWidth]);
    assert.ok(widths[1]<=widths[0]+2);
    await page.screenshot({path:path.join(__dirname,'case-mobile.png'),fullPage:true});
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(__dirname,'case_check.json'),JSON.stringify({cases:8,scales:5,
      blind_reveal_checks:8,viewport_widths:[1160,390],browser_errors:errors},null,2));
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1});
