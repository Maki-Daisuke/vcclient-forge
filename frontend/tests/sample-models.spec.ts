import { createHash } from 'node:crypto';
import { downloadVerifiedSampleFile, sampleModels } from '../src/lib/sample-models';
import { mockSession } from './session-fixtures';
import { expect, test } from './test-fixtures';

test('checks the digest of the complete sample file, independently of its URL', async () => {
  const payload = Buffer.from('sample model or index bytes');
  const file = {
    filename: 'voice.index',
    downloadUrl: 'data:application/octet-stream;base64,' + payload.toString('base64'),
    sha256: createHash('sha256').update(payload).digest('hex'),
    sizeBytes: payload.byteLength,
  };
  const signal = new AbortController().signal;
  const progress: number[] = [];
  const verified = await downloadVerifiedSampleFile(file, signal, bytes => progress.push(bytes));
  expect(verified.name).toBe(file.filename);
  expect(await verified.text()).toBe(payload.toString());
  expect(progress.at(-1)).toBe(payload.byteLength);

  await expect(downloadVerifiedSampleFile({ ...file, sha256: '0'.repeat(64) }, signal, () => {}))
    .rejects.toMatchObject({ filename: file.filename });
});

test('opens the sample picker once for an empty catalog and waits for a download choice', async ({ page }) => {
  const state = await mockSession(page);
  state.models = [];
  state.config.model_id = null;
  await page.addInitScript(() => {
    const desktop = window as unknown as { vcclientForge: object; openedUrls: string[] };
    desktop.vcclientForge = {};
    desktop.openedUrls = [];
    window.open = url => { desktop.openedUrls.push(String(url)); return null; };
  });
  const [sample] = sampleModels;
  let downloads = 0;
  let uploads = 0;
  let modelsRequested = 0;
  await page.route('https://huggingface.co/**', route => route.abort());
  await page.route(sample.downloadUrl, async route => {
    downloads++;
    await route.fulfill({
      headers: { 'Access-Control-Allow-Origin': '*' },
      contentType: 'application/octet-stream',
      body: 'not the selected model',
    });
  });
  await page.route('**/api/models', async route => {
    if (route.request().method() === 'GET') {
      modelsRequested++;
      return route.fallback();
    }
    uploads++;
    await route.abort();
  });
  await page.goto('/');
  const dialog = page.getByRole('dialog', { name: 'サンプルモデル', exact: true });
  await expect(dialog).toBeVisible();
  const card = dialog.getByRole('listitem').filter({ hasText: sample.name });
  await card.getByRole('link', { name: sample.license, exact: true }).click();
  expect(await page.evaluate(() => (window as unknown as { openedUrls: string[] }).openedUrls)).toEqual([sample.termsUrl]);
  const add = card.getByRole('button', { name: 'ダウンロードして追加', exact: false });
  await expect(add).toBeEnabled();
  expect(downloads).toBe(0);
  await add.click();
  await expect(dialog.getByRole('alert')).toContainText('ファイルを検証できませんでした');
  await expect(add).toBeEnabled();
  expect(downloads).toBe(1);
  expect(uploads).toBe(0);
  await dialog.getByRole('button', { name: '閉じる', exact: true }).click();
  const beforeReload = modelsRequested;
  await page.getByRole('button', { name: '再読み込み', exact: true }).click();
  await expect.poll(() => modelsRequested).toBeGreaterThan(beforeReload);
  await expect(page.getByRole('button', { name: 'アップロード', exact: true })).toBeEnabled();
  await expect(dialog).toBeHidden();
});

test('opens the sample picker from the model upload header and restores focus on close', async ({ page }) => {
  await mockSession(page);
  await page.route('https://huggingface.co/**', route => route.abort());
  await page.goto('/');
  const uploadButton = page.getByRole('button', { name: 'アップロード', exact: true });
  const sampleButton = page.getByRole('button', { name: 'サンプルモデル', exact: true });
  const samples = page.getByRole('dialog', { name: 'サンプルモデル', exact: true });
  await expect(uploadButton).toBeEnabled();
  await expect(samples).toBeHidden();
  await expect(sampleButton).toHaveCount(0);
  await uploadButton.click();
  const upload = page.getByRole('dialog', { name: 'モデルアップロード', exact: true });
  const trigger = upload.locator('header').getByRole('button', { name: 'サンプルモデル', exact: true });
  await expect(trigger).toHaveCSS('text-decoration-line', 'underline');
  await trigger.click();
  await expect(samples).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(samples).toBeHidden();
  await expect(upload).toBeVisible();
  await expect(trigger).toBeFocused();
});
