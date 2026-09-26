/* Check the actual local experiment UI against its report and rendered images. */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');

(async () => {
  const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL || 'msedge', headless: true });
  const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const base = 'http://127.0.0.1:8000/experiments/navi-third/';
  try {
    const response = await page.request.get(`${base}report.json`);
    await page.goto(base);
    if (response.status() === 404) {
      await page.waitForFunction(() => document.querySelector('#status').classList.contains('error'));
      assert.match(await page.locator('#status').textContent(), /has not produced a complete report/);
      assert.equal(await page.locator('#results').isVisible(), false);
      assert.equal(errors.length, 0);
      console.log('PASS: missing results show an unavailable state, with no invented scores');
      return;
    }
    assert.equal(response.status(), 200);
    const report = await response.json();
    await page.locator('#results').waitFor({ state: 'visible' });
    assert.equal(await page.locator('#view option').count(), 8);
    assert.equal(await page.locator('#means tr').count(), 3);
    for (const branch of ['annotated_shared_init', 'estimated_shared_init', 'estimated_own_init']) {
      await page.locator('#branch').selectOption(branch);
      for (const step of ['3000', '500']) {
        await page.locator('#step').selectOption(step);
        const cells = page.locator('#means tr.selected td');
        const means = report.results[branch][step].mean;
        assert.equal(await cells.nth(1).textContent(), means.psnr_db.toFixed(4));
        assert.equal(await cells.nth(4).textContent(), means.silhouette_iou.toFixed(4));
        for (const view of report.heldout_ids) {
          await page.locator('#view').selectOption(String(view));
          const filename = `r_${String(view).padStart(3, '0')}.png`;
          const metrics = report.results[branch][step].per_view.find(row => row.image === filename);
          assert.match(await page.locator('#view-metrics').textContent(), new RegExp(metrics.psnr_db.toFixed(4).replace('.', '\\.')));
          await page.waitForFunction(() => ['reference', 'prediction'].every(id => {
            const image = document.getElementById(id); return image.complete && image.naturalWidth === 512;
          }));
        }
      }
      await page.locator('#step').selectOption('3000');
      const asset = await page.request.get(`http://127.0.0.1:8000/assets/navi-third-${branch}.splat`);
      assert.equal(asset.status(), 200);
      assert.equal((await asset.body()).length, 20000 * 32);
    }
    await page.locator('#branch').selectOption('estimated_own_init');
    await page.locator('#view').selectOption(String(report.heldout_ids[0]));
    await page.waitForFunction(() => document.getElementById('prediction').complete && document.getElementById('prediction').naturalWidth === 512);
    if (process.env.APPEARANCE_SCREENSHOT) {
      await page.screenshot({ path: process.env.APPEARANCE_SCREENSHOT, fullPage: true });
    }
    assert.equal(errors.length, 0, errors.join('\n'));
    console.log('PASS: all 48 render selections, matching report values, and three 20k-Gaussian assets');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
