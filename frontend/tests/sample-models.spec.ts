import { createHash } from 'node:crypto';
import {
  downloadSampleFiles,
  downloadVerifiedSampleFile,
  sampleDownloadSize,
  SampleIntegrityError,
  sampleModels,
  type SampleModel,
} from '../src/lib/sample-models';
import { mockSession } from './session-fixtures';
import { expect, test } from './test-fixtures';

const onePixelPng = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
  'base64',
);

function dataUrl(mime: string, payload: Buffer): string {
  return `data:${mime};base64,${payload.toString('base64')}`;
}

function sha256Hex(payload: Buffer): string {
  return createHash('sha256').update(payload).digest('hex');
}

function buildTestSample(overrides: Partial<SampleModel> = {}): SampleModel {
  const modelBytes = Buffer.from('onnx-model-payload');
  return {
    id: 'test_sample',
    name: 'Test Voice',
    filename: 'voice.onnx',
    downloadUrl: dataUrl('application/octet-stream', modelBytes),
    sizeBytes: modelBytes.byteLength,
    sha256: sha256Hex(modelBytes),
    icon: {
      filename: 'voice.png',
      downloadUrl: dataUrl('image/png', onePixelPng),
    },
    sourceUrl: 'https://example.invalid/source',
    termsUrl: 'https://example.invalid/terms',
    license: 'Test terms',
    credit: 'Test Author',
    ...overrides,
  };
}

test('built-in sample catalog includes only .onnx downloads within the 500 MiB WebView2 Blob limit', () => {
  expect(sampleModels).toHaveLength(5);
  for (const sample of sampleModels) {
    expect(sample.filename).toMatch(/\.onnx$/);
    expect(sample.sha256).toMatch(/^[a-f0-9]{64}$/);
    expect(sample.index).toBeUndefined();
    const totalBytes = sampleDownloadSize(sample);
    expect(totalBytes).toBe(sample.sizeBytes);
    expect(totalBytes).toBeDefined();
    expect(totalBytes!).toBeLessThan(500 * 1024 * 1024);
  }
});

test('computes download sizes and downloads .onnx-only or simultaneous .onnx + .index sample bundles', async () => {
  const modelBytes = Buffer.from('onnx-model-payload');
  const indexBytes = Buffer.from('faiss-index-payload-bytes');

  const downloadCases: Array<{
    name: string;
    sample: SampleModel;
    expectedSize: number;
    expectedModelText: string;
    expectedIndexText: string | null;
    expectedIconName: string | null;
  }> = [
    {
      name: 'onnx-only sample without index',
      sample: buildTestSample(),
      expectedSize: modelBytes.byteLength,
      expectedModelText: modelBytes.toString(),
      expectedIndexText: null,
      expectedIconName: 'voice.png',
    },
    {
      name: 'simultaneous onnx + index sample',
      sample: buildTestSample({
        index: {
          filename: 'voice.index',
          downloadUrl: dataUrl('application/octet-stream', indexBytes),
          sizeBytes: indexBytes.byteLength,
          sha256: sha256Hex(indexBytes),
        },
      }),
      expectedSize: modelBytes.byteLength + indexBytes.byteLength,
      expectedModelText: modelBytes.toString(),
      expectedIndexText: indexBytes.toString(),
      expectedIconName: 'voice.png',
    },
  ];

  for (const tc of downloadCases) {
    await test.step(tc.name, async () => {
      expect(sampleDownloadSize(tc.sample)).toBe(tc.expectedSize);
      const progress: number[] = [];
      const { model, index, icon } = await downloadSampleFiles(
        tc.sample,
        new AbortController().signal,
        bytes => progress.push(bytes),
      );
      expect(model.name).toBe('voice.onnx');
      expect(await model.text()).toBe(tc.expectedModelText);
      expect(progress.at(-1)).toBe(tc.expectedSize);
      for (let i = 1; i < progress.length; i++) {
        expect(progress[i]).toBeGreaterThanOrEqual(progress[i - 1]!);
      }
      if (tc.expectedIndexText === null) {
        expect(index).toBeNull();
      } else {
        expect(index).not.toBeNull();
        expect(index!.name).toBe('voice.index');
        expect(await index!.text()).toBe(tc.expectedIndexText);
      }
      if (tc.expectedIconName === null) {
        expect(icon).toBeNull();
      } else {
        expect(icon).not.toBeNull();
        expect(icon!.name).toBe(tc.expectedIconName);
        expect(Buffer.from(await icon!.arrayBuffer())).toEqual(onePixelPng);
      }
    });
  }

  await test.step('rejects corrupt index digest with SampleIntegrityError', async () => {
    const corruptIndexSample = buildTestSample({
      index: {
        filename: 'voice.index',
        downloadUrl: dataUrl('application/octet-stream', indexBytes),
        sizeBytes: indexBytes.byteLength,
        sha256: '0'.repeat(64),
      },
    });
    const promise = downloadSampleFiles(corruptIndexSample, new AbortController().signal, () => {});
    await expect(promise).rejects.toBeInstanceOf(SampleIntegrityError);
    await expect(promise).rejects.toMatchObject({ filename: 'voice.index' });
  });

  const missingSizeCases: Array<{ name: string; sample: SampleModel }> = [
    {
      name: 'missing model sizeBytes',
      sample: buildTestSample({ sizeBytes: undefined }),
    },
    {
      name: 'missing index sizeBytes',
      sample: buildTestSample({
        index: {
          filename: 'voice.index',
          downloadUrl: dataUrl('application/octet-stream', indexBytes),
          sha256: sha256Hex(indexBytes),
        },
      }),
    },
  ];

  for (const tc of missingSizeCases) {
    await test.step(tc.name, () => {
      expect(sampleDownloadSize(tc.sample)).toBeUndefined();
    });
  }
});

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
  const add = card.getByRole('button', { name: 'ダウンロードして追加（110 MB）', exact: true });
  await expect(add).toBeEnabled();
  expect(downloads).toBe(0);
  await add.click();
  await expect(card.getByRole('alert')).toContainText('ファイルを検証できませんでした');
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

test('shows progress inline on the clicked sample card and restores the button on cancel', async ({ page }) => {
  const state = await mockSession(page);
  state.models = [];
  state.config.model_id = null;
  const firstSample = sampleModels[0]!;
  const tsukuyomi = sampleModels.at(-1)!;

  let releaseDownload!: () => void;
  const downloadGate = new Promise<void>(resolve => { releaseDownload = resolve; });
  let markRequested!: () => void;
  const downloadRequested = new Promise<void>(resolve => { markRequested = resolve; });

  await page.route('https://huggingface.co/**', route => route.abort());
  await page.route(tsukuyomi.downloadUrl, async route => {
    markRequested();
    await downloadGate;
    await route.abort().catch(() => {});
  });

  try {
    await page.goto('/');
    const dialog = page.getByRole('dialog', { name: 'サンプルモデル', exact: true });
    await expect(dialog).toBeVisible();

    const firstCard = dialog.getByRole('listitem').filter({ hasText: firstSample.name });
    const tsukuyomiCard = dialog.getByRole('listitem').filter({ hasText: tsukuyomi.name });

    await tsukuyomiCard.getByRole('button', { name: 'ダウンロードして追加（110 MB）', exact: true }).click();
    await downloadRequested;

    await expect(tsukuyomiCard.getByRole('progressbar', { name: 'サンプルモデルをダウンロードしています…' })).toBeVisible();
    await expect(tsukuyomiCard.getByRole('status')).toContainText('サンプルモデルをダウンロードしています… 0%');
    await expect(tsukuyomiCard.getByRole('button', { name: 'ダウンロードして追加（110 MB）' })).toHaveCount(0);

    await expect(firstCard.getByRole('progressbar')).toHaveCount(0);
    await expect(firstCard.getByRole('button', { name: 'ダウンロードして追加（110 MB）', exact: true })).toBeDisabled();

    await dialog.getByRole('button', { name: 'キャンセル', exact: true }).click();

    await expect(tsukuyomiCard.getByRole('progressbar')).toHaveCount(0);
    await expect(tsukuyomiCard.getByRole('alert')).toHaveCount(0);
    const restoredAdd = tsukuyomiCard.getByRole('button', { name: 'ダウンロードして追加（110 MB）', exact: true });
    await expect(restoredAdd).toBeVisible();
    await expect(restoredAdd).toBeEnabled();
  } finally {
    releaseDownload();
  }
});
