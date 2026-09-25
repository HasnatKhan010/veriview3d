/* Optional local browser check. Run server first; requires the playwright package. */
const { chromium } = require('playwright');
const assert = require('node:assert/strict');

(async () => {
  const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL || 'msedge', headless: true });
  const page = await browser.newPage({ viewport: { width: 1080, height: 900 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  let sessionId;
  const base = 'http://127.0.0.1:8000';
  try {
    await page.goto(base);
    await page.getByRole('button', { name: 'New session', exact: true }).click();
    await page.waitForFunction(() => document.querySelector('#status').textContent.includes('Session ready'));
    sessionId = (await page.locator('#session').textContent()).replace('Session ', '');
    assert.match(sessionId, /^[a-f0-9]{32}$/);
    // A tiny decoded PNG deliberately triggers low-resolution/low-texture advice.
    const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aRZkAAAAASUVORK5CYII=', 'base64');
    const photo = index => ({ name: `photo-${index}.png`, mimeType: 'image/png', buffer: png });
    await page.locator('#files').setInputFiles(Array.from({ length: 6 }, (_, i) => photo(i)));
    await page.locator('#upload').click();
    assert.match(await page.locator('#status').textContent(), /at most 5/);
    assert.equal((await (await page.request.get(`${base}/api/sessions/${sessionId}`)).json()).photo_count, 0);

    // Delay requests to inspect busy controls while a real five-photo batch runs.
    await page.route('**/api/sessions/*/photos', async route => {
      await new Promise(resolve => setTimeout(resolve, 250));
      await route.continue();
    });
    await page.locator('#files').setInputFiles(Array.from({ length: 5 }, (_, i) => photo(i)));
    await page.locator('#upload').click();
    for (const id of ['new', 'files', 'upload', 'delete']) {
      assert.equal(await page.locator(`#${id}`).isDisabled(), true, `${id} must lock during upload`);
    }
    await page.waitForFunction(() => document.querySelector('#status').textContent.includes('Photos checked'));
    assert.match(await page.locator('#summary').textContent(), /5\/5 photos/);
    assert.equal(await page.locator('#upload').isDisabled(), true);
    assert.equal(await page.locator('#photos li').count(), 5);

    const replacement = page.getByLabel('Replacement for photo 1', { exact: true });
    const replace = page.getByRole('button', { name: 'Replace photo 1', exact: true });
    await replacement.setInputFiles({ name: 'broken.png', mimeType: 'image/png', buffer: Buffer.from('broken') });
    await replace.click();
    await page.waitForFunction(() => document.querySelector('#status').classList.contains('error'));
    assert.match(await page.locator('#status').textContent(), /readable image/i);
    assert.equal(await replace.isEnabled(), true);
    assert.equal((await (await page.request.get(`${base}/api/sessions/${sessionId}`)).json()).photo_count, 5);

    await replacement.setInputFiles(photo('replacement'));
    await replace.click();
    await page.waitForFunction(() => document.querySelector('#status').textContent.includes('Photo 1 replaced'));
    assert.match(await page.locator('#summary').textContent(), /5\/5 photos/);
    assert.match(await page.locator('#photos').textContent(), /full photo resolution/);
    if (process.env.CAPTURE_SCREENSHOT) await page.screenshot({ path: process.env.CAPTURE_SCREENSHOT, fullPage: true });
    await page.locator('#delete').click();
    await page.waitForFunction(() => document.querySelector('#status').textContent.includes('Session and photos deleted'));
    assert.equal((await page.request.get(`${base}/api/sessions/${sessionId}`)).status(), 404);
    sessionId = null;
    assert.equal(await page.locator('#new').isEnabled(), true);
    assert.deepEqual(errors, []);
    console.log('PASS: capacity guard, busy controls, five uploads, failed replacement recovery, replacement at capacity, deletion; no page errors.');
  } finally {
    if (sessionId) await page.request.delete(`${base}/api/sessions/${sessionId}`);
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
