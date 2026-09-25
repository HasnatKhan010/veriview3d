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

    // Browser-created PNG gives the box editor a meaningful image area to drag on.
    const largePng = Buffer.from(await page.evaluate(() => {
      const canvas = document.createElement('canvas');
      canvas.width = 240;
      canvas.height = 180;
      const context = canvas.getContext('2d');
      context.fillStyle = '#b9d4e4';
      context.fillRect(0, 0, 240, 180);
      context.fillStyle = '#b36332';
      context.fillRect(40, 30, 160, 120);
      return canvas.toDataURL('image/png').split(',')[1];
    }), 'base64');
    await replacement.setInputFiles({ name: 'replacement.png', mimeType: 'image/png', buffer: largePng });
    await replace.click();
    await page.waitForFunction(() => document.querySelector('#status').textContent.includes('Photo 1 replaced'));
    assert.match(await page.locator('#summary').textContent(), /5\/5 photos/);
    assert.match(await page.locator('#photos').textContent(), /full photo resolution/);
    await page.getByRole('button', { name: 'Mark object in photo 1', exact: true }).click();
    await page.locator('#box-canvas').waitFor({ state: 'visible' });
    const canvasRect = await page.locator('#box-canvas').boundingBox();
    assert(canvasRect.width > 200 && canvasRect.height > 140);
    await page.mouse.move(canvasRect.x + canvasRect.width * 0.15, canvasRect.y + canvasRect.height * 0.15);
    await page.mouse.down();
    await page.mouse.move(canvasRect.x + canvasRect.width * 0.85, canvasRect.y + canvasRect.height * 0.85);
    await page.mouse.up();
    assert.equal(await page.locator('#save-box').isEnabled(), true);
    await page.locator('#save-box').click();
    await page.waitForFunction(() => document.querySelector('#status').textContent.includes('Object box saved'));
    let report = await (await page.request.get(`${base}/api/sessions/${sessionId}`)).json();
    assert.equal(report.photos[0].box.length, 4);
    assert(report.photos[0].box[0] < 0.2 && report.photos[0].box[2] > 0.8);
    assert.match(await page.locator('#photos li').first().textContent(), /Object box saved/);
    const badBox = await page.request.put(`${base}/api/sessions/${sessionId}/photos/1/box`, {
      data: { box: [0, 0, 2, 1], photo_sha256: report.photos[0].photo_sha256 },
    });
    assert.equal(badBox.status(), 400);
    report = await (await page.request.get(`${base}/api/sessions/${sessionId}`)).json();
    assert(report.photos[0].box);
    const previousVersion = report.photos[0].photo_sha256;
    await page.getByLabel('Replacement for photo 1', { exact: true }).setInputFiles(photo('second-replacement'));
    await page.getByRole('button', { name: 'Replace photo 1', exact: true }).click();
    await page.waitForFunction(() => document.querySelector('#status').textContent.includes('Photo 1 replaced'));
    report = await (await page.request.get(`${base}/api/sessions/${sessionId}`)).json();
    assert.equal(report.photos[0].box, null);
    const staleBox = await page.request.put(`${base}/api/sessions/${sessionId}/photos/1/box`, {
      data: { box: [0.1, 0.1, 0.9, 0.9], photo_sha256: previousVersion },
    });
    assert.equal(staleBox.status(), 400);
    assert.match(await page.locator('#photos li').first().textContent(), /Object box needed/);
    if (process.env.CAPTURE_SCREENSHOT) await page.screenshot({ path: process.env.CAPTURE_SCREENSHOT, fullPage: true });
    await page.locator('#delete').click();
    await page.waitForFunction(() => document.querySelector('#status').textContent.includes('Session and photos deleted'));
    assert.equal((await page.request.get(`${base}/api/sessions/${sessionId}`)).status(), 404);
    sessionId = null;
    assert.equal(await page.locator('#new').isEnabled(), true);
    assert.deepEqual(errors, []);
    console.log('PASS: capacity, busy controls, uploads, replacement, box draw/save/validation/invalidation, deletion; no page errors.');
  } finally {
    if (sessionId) await page.request.delete(`${base}/api/sessions/${sessionId}`);
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
