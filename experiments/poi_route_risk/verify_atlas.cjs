const {chromium} = require("playwright");
const path = require("node:path");
const fs = require("node:fs");
const {pathToFileURL} = require("node:url");
const assert = require("node:assert/strict");

async function main() {
  const root = path.resolve("research_results/poi_route_risk");
  const browser = await chromium.launch({
    executablePath: process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
    headless: true
  });
  try {
    const page = await browser.newPage({viewport: {width: 1160, height: 930}});
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(pathToFileURL(path.join(root, "atlas.html")).href);
    for (const day of ["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18"]) {
      await page.selectOption("#day", day);
      assert.equal(await page.locator("#life tr").count(), 4);
      assert.ok(await page.locator("#slot option").count() > 10);
      assert.ok(await page.locator("#result").isHidden());
      await page.click("#reveal");
      assert.ok(await page.locator("#result").isVisible());
      await page.selectOption("#slot", {index: 2});
      assert.ok(await page.locator("#result").isHidden());
    }
    await page.selectOption("#day", "2026-06-17");
    await page.selectOption("#slot", "48600");
    await page.selectOption("#side", "1");
    await page.selectOption("#window", "day");
    await page.screenshot({path: path.join(root, "atlas_desktop.png")});
    await page.click("#reveal");
    assert.ok((await page.locator("#result").innerText()).includes("8,50"));
    await page.setViewportSize({width: 390, height: 844});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.screenshot({path: path.join(root, "atlas_mobile.png")});
    assert.deepEqual(errors, []);
    fs.writeFileSync(path.join(root, "atlas_check.json"), JSON.stringify({dates:4, mobileWidth:390, errors}));
  } finally {
    await browser.close();
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
