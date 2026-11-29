// Usage: node spot_depth_atlas_check.cjs <playwright-directory> <headless-browser> <atlas-directory>
const path=require('node:path');
const fs=require('node:fs');
const {pathToFileURL}=require('node:url');
const [modulePath,binary,dir]=process.argv.slice(2);
const {chromium}=require(modulePath);
async function main(){
  const browser=await chromium.launch({executablePath:binary,headless:true,args:['--disable-background-networking']});
  try {
    const page=await browser.newPage({viewport:{width:1280,height:1020},deviceScaleFactor:1});
    const errors=[];page.on('pageerror',e=>errors.push(e.message));
    await page.route(/^https?:/,r=>r.abort());
    await page.goto(pathToFileURL(path.resolve(dir,'atlas.html')).href);
    await page.waitForFunction(()=>document.querySelector('#msg').hidden);
    const prefix=await page.locator('#slot option').count();
    if(prefix!==201 || await page.locator('#out').isVisible())throw Error('Incorrect prefix state');
    await page.locator('#example').click();
    const notes=await page.locator('#after').innerText();
    if(!notes.includes('Позиция закрыта') || !await page.locator('#out').isVisible())throw Error('Missing filled example');
    await page.screenshot({path:path.join(dir,'example_desktop.png'),fullPage:true});
    await page.setViewportSize({width:390,height:844});
    await page.screenshot({path:path.join(dir,'example_mobile.png'),fullPage:true});
    const overflow=await page.evaluate(()=>document.documentElement.scrollWidth>innerWidth);
    if(overflow)throw Error('Mobile horizontal overflow');
    await page.locator('#reveal').click();
    if(await page.locator('#out').isVisible())throw Error('Reveal could not be hidden');
    await page.locator('#role').selectOption('primary');
    if(!(await page.locator('#before').innerText()).includes('Ожидание'))throw Error('Incorrect model choice');
    await page.locator('#day').selectOption({index:4});await page.locator('#slot').selectOption({index:190});
    await page.locator('#role').selectOption('forced');await page.locator('#reveal').click();
    if(errors.length)throw Error(errors.join(' / '));
    fs.writeFileSync(path.join(dir,'ui_check.json'),JSON.stringify({prefix_slots:prefix,dates:5,initial_future_hidden:true,
      mobile_overflow:overflow,js_errors:errors,native_trail_example:notes,utc:new Date().toISOString()},null,2),'utf8');
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
