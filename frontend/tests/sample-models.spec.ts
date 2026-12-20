import { createHash } from 'node:crypto';
import { createServer } from 'node:http';
import type { AddressInfo, Socket } from 'node:net';
import {
  downloadSampleFiles,
  downloadSampleIcon,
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
    type: 'onnx',
    downloadUrl: [dataUrl('application/octet-stream', modelBytes)],
    sizeBytes: modelBytes.byteLength,
    sha256: sha256Hex(modelBytes),
    icon: {
      downloadUrl: [dataUrl('image/png', onePixelPng)],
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
    expect(sample.type).toBe('onnx');
    expect(sample.downloadUrl.length).toBeGreaterThanOrEqual(1);
    for (const url of sample.downloadUrl) {
      expect(url).toMatch(/^https:\/\/\S+$/);
    }
    expect(sample.icon).toBeDefined();
    expect(sample.icon!.downloadUrl.length).toBeGreaterThanOrEqual(1);
    for (const iconUrl of sample.icon!.downloadUrl) {
      expect(iconUrl).toMatch(/^https:\/\/\S+$/);
    }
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
    expectedModelName: string;
    expectedModelText: string;
    expectedIndexText: string | null;
    expectedIconName: string | null;
  }> = [
    {
      name: 'onnx-only sample without index',
      sample: buildTestSample(),
      expectedSize: modelBytes.byteLength,
      expectedModelName: 'model.onnx',
      expectedModelText: modelBytes.toString(),
      expectedIndexText: null,
      expectedIconName: 'icon.png',
    },
    {
      name: 'pth-only sample without index',
      sample: buildTestSample({ type: 'pth' }),
      expectedSize: modelBytes.byteLength,
      expectedModelName: 'model.pth',
      expectedModelText: modelBytes.toString(),
      expectedIndexText: null,
      expectedIconName: 'icon.png',
    },
    {
      name: 'simultaneous onnx + index sample',
      sample: buildTestSample({
        index: {
          downloadUrl: [dataUrl('application/octet-stream', indexBytes)],
          sizeBytes: indexBytes.byteLength,
          sha256: sha256Hex(indexBytes),
        },
      }),
      expectedSize: modelBytes.byteLength + indexBytes.byteLength,
      expectedModelName: 'model.onnx',
      expectedModelText: modelBytes.toString(),
      expectedIndexText: indexBytes.toString(),
      expectedIconName: 'icon.png',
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
      expect(model.name).toBe(tc.expectedModelName);
      expect(await model.text()).toBe(tc.expectedModelText);
      expect(progress.at(-1)).toBe(tc.expectedSize);
      for (let i = 1; i < progress.length; i++) {
        expect(progress[i]).toBeGreaterThanOrEqual(progress[i - 1]!);
      }
      if (tc.expectedIndexText === null) {
        expect(index).toBeNull();
      } else {
        expect(index).not.toBeNull();
        expect(index!.name).toBe('model.index');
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
        downloadUrl: [dataUrl('application/octet-stream', indexBytes)],
        sizeBytes: indexBytes.byteLength,
        sha256: '0'.repeat(64),
      },
    });
    const promise = downloadSampleFiles(corruptIndexSample, new AbortController().signal, () => {});
    await expect(promise).rejects.toBeInstanceOf(SampleIntegrityError);
    await expect(promise).rejects.toMatchObject({ filename: 'model.index' });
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
          downloadUrl: [dataUrl('application/octet-stream', indexBytes)],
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
    downloadUrl: ['data:application/octet-stream;base64,' + payload.toString('base64')],
    sha256: createHash('sha256').update(payload).digest('hex'),
    sizeBytes: payload.byteLength,
  };
  const signal = new AbortController().signal;
  const progress: number[] = [];
  const verified = await downloadVerifiedSampleFile(file, 'model.index', signal, bytes => progress.push(bytes));
  expect(verified.name).toBe('model.index');
  expect(await verified.text()).toBe(payload.toString());
  expect(progress.at(-1)).toBe(payload.byteLength);

  await expect(downloadVerifiedSampleFile({ ...file, sha256: '0'.repeat(64) }, 'model.index', signal, () => {}))
    .rejects.toMatchObject({ filename: 'model.index' });
});

test('falls back sequentially across mirror URLs on HTTP, mid-stream, and integrity failures without retrying after abort', async () => {
  const modelBytes = Buffer.from('verified-mirror-model-payload-bytes-for-sequential-fallback');
  const modelSha256 = sha256Hex(modelBytes);
  const partialBytes = modelBytes.subarray(0, 20);
  const requestedPaths: string[] = [];
  const sockets = new Set<Socket>();
  let onHoldReached: (() => void) | null = null;

  const server = createServer((req, res) => {
    const path = req.url ?? '/';
    requestedPaths.push(path);
    if (path === '/fail-503') {
      res.writeHead(503, { 'Content-Type': 'text/plain' });
      res.end('mirror unavailable');
      return;
    }
    if (path === '/partial-drop') {
      res.writeHead(200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(modelBytes.byteLength),
      });
      res.write(partialBytes, () => {
        setTimeout(() => {
          res.socket?.destroy();
        }, 20);
      });
      return;
    }
    if (path === '/corrupt-200') {
      const corrupt = Buffer.from('corrupt-mirror-bytes');
      res.writeHead(200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(corrupt.byteLength),
      });
      res.end(corrupt);
      return;
    }
    if (path === '/ok-model') {
      res.writeHead(200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(modelBytes.byteLength),
      });
      res.end(modelBytes);
      return;
    }
    if (path === '/ok-icon') {
      res.writeHead(200, {
        'Content-Type': 'image/png',
        'Content-Length': String(onePixelPng.byteLength),
      });
      res.end(onePixelPng);
      return;
    }
    if (path === '/icon-jpeg-param') {
      res.writeHead(200, {
        'Content-Type': 'image/jpeg; charset=binary',
        'Content-Length': String(onePixelPng.byteLength),
      });
      res.end(onePixelPng);
      return;
    }
    if (path === '/icon-webp') {
      res.writeHead(200, {
        'Content-Type': 'image/webp',
        'Content-Length': String(onePixelPng.byteLength),
      });
      res.end(onePixelPng);
      return;
    }
    if (path === '/icon-svg') {
      const svg = Buffer.from('<svg xmlns="http://www.w3.org/2000/svg"></svg>');
      res.writeHead(200, {
        'Content-Type': 'image/svg+xml',
        'Content-Length': String(svg.byteLength),
      });
      res.end(svg);
      return;
    }
    if (path === '/icon-text') {
      const text = Buffer.from('not an image');
      res.writeHead(200, {
        'Content-Type': 'text/plain',
        'Content-Length': String(text.byteLength),
      });
      res.end(text);
      return;
    }
    if (path === '/hold') {
      res.writeHead(200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(modelBytes.byteLength),
      });
      res.write(partialBytes, () => {
        onHoldReached?.();
      });
      return;
    }
    res.writeHead(404);
    res.end();
  });
  server.on('connection', socket => {
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
  });

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  const baseUrl = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;

  try {
    await test.step('recovers from 503 and mid-stream drop, resetting progress before succeeding on 3rd mirror', async () => {
      requestedPaths.length = 0;
      const progress: number[] = [];
      const file = await downloadVerifiedSampleFile(
        {
          downloadUrl: [`${baseUrl}/fail-503`, `${baseUrl}/partial-drop`, `${baseUrl}/ok-model`],
          sizeBytes: modelBytes.byteLength,
          sha256: modelSha256,
        },
        'model.onnx',
        new AbortController().signal,
        bytes => progress.push(bytes),
      );
      expect(requestedPaths).toEqual(['/fail-503', '/partial-drop', '/ok-model']);
      const partialIndex = progress.indexOf(partialBytes.byteLength);
      const resetIndex = progress.lastIndexOf(0);
      expect(partialIndex).toBeGreaterThanOrEqual(0);
      expect(resetIndex).toBeGreaterThan(partialIndex);
      expect(progress.at(-1)).toBe(modelBytes.byteLength);
      expect(Buffer.from(await file.arrayBuffer())).toEqual(modelBytes);
    });

    await test.step('recovers when 1st mirror returns 200 OK with corrupt bytes and 2nd mirror is valid', async () => {
      requestedPaths.length = 0;
      const file = await downloadVerifiedSampleFile(
        {
          downloadUrl: [`${baseUrl}/corrupt-200`, `${baseUrl}/ok-model`],
          sizeBytes: modelBytes.byteLength,
          sha256: modelSha256,
        },
        'model.onnx',
        new AbortController().signal,
        () => {},
      );
      expect(requestedPaths).toEqual(['/corrupt-200', '/ok-model']);
      expect(Buffer.from(await file.arrayBuffer())).toEqual(modelBytes);
    });

    const exhaustedCases: Array<{
      name: string;
      paths: string[];
      expectIntegrityError: boolean;
    }> = [
      {
        name: 'exhausts all mirrors ending in HTTP failure',
        paths: ['/fail-503', '/corrupt-200', '/fail-503'],
        expectIntegrityError: false,
      },
      {
        name: 'exhausts all mirrors ending in integrity failure',
        paths: ['/fail-503', '/corrupt-200'],
        expectIntegrityError: true,
      },
    ];

    for (const tc of exhaustedCases) {
      await test.step(tc.name, async () => {
        requestedPaths.length = 0;
        const promise = downloadVerifiedSampleFile(
          {
            downloadUrl: tc.paths.map(p => `${baseUrl}${p}`),
            sizeBytes: modelBytes.byteLength,
            sha256: modelSha256,
          },
          'model.onnx',
          new AbortController().signal,
          () => {},
        );
        if (tc.expectIntegrityError) {
          await expect(promise).rejects.toBeInstanceOf(SampleIntegrityError);
        } else {
          await expect(promise).rejects.toThrow('Sample download failed');
        }
        expect(requestedPaths).toEqual(tc.paths);
      });
    }

    await test.step('aborting during 1st mirror rejects immediately without requesting subsequent mirrors', async () => {
      requestedPaths.length = 0;
      const controller = new AbortController();
      onHoldReached = () => controller.abort();
      const promise = downloadVerifiedSampleFile(
        {
          downloadUrl: [`${baseUrl}/hold`, `${baseUrl}/ok-model`, `${baseUrl}/fail-503`],
          sizeBytes: modelBytes.byteLength,
          sha256: modelSha256,
        },
        'model.onnx',
        controller.signal,
        () => {},
      );
      await expect(promise).rejects.toThrow();
      onHoldReached = null;
      expect(requestedPaths).toEqual(['/hold']);
    });

    await test.step('downloadSampleIcon skips 503 and non-image 200 mirrors and returns valid PNG from 3rd mirror', async () => {
      requestedPaths.length = 0;
      const icon = await downloadSampleIcon(
        {
          downloadUrl: [`${baseUrl}/fail-503`, `${baseUrl}/corrupt-200`, `${baseUrl}/ok-icon`],
        },
        new AbortController().signal,
      );
      expect(requestedPaths).toEqual(['/fail-503', '/corrupt-200', '/ok-icon']);
      expect(icon).not.toBeNull();
      expect(icon!.name).toBe('icon.png');
      expect(icon!.type).toBe('image/png');
      expect(Buffer.from(await icon!.arrayBuffer())).toEqual(onePixelPng);
    });

    const iconMimeCases: Array<{
      name: string;
      paths: string[];
      expectedName: string | null;
      expectedType: string | null;
    }> = [
      {
        name: 'derives .png from image/png',
        paths: ['/ok-icon'],
        expectedName: 'icon.png',
        expectedType: 'image/png',
      },
      {
        name: 'derives .jpg from image/jpeg with Content-Type parameters',
        paths: ['/icon-jpeg-param'],
        expectedName: 'icon.jpg',
        expectedType: 'image/jpeg',
      },
      {
        name: 'derives .webp from image/webp',
        paths: ['/icon-webp'],
        expectedName: 'icon.webp',
        expectedType: 'image/webp',
      },
      {
        name: 'skips image/svg+xml and text/plain and falls back to next mirror',
        paths: ['/icon-svg', '/icon-text', '/icon-webp'],
        expectedName: 'icon.webp',
        expectedType: 'image/webp',
      },
      {
        name: 'returns null when all mirrors serve unsupported MIME types',
        paths: ['/icon-svg', '/icon-text'],
        expectedName: null,
        expectedType: null,
      },
    ];

    for (const tc of iconMimeCases) {
      await test.step(tc.name, async () => {
        requestedPaths.length = 0;
        const icon = await downloadSampleIcon(
          { downloadUrl: tc.paths.map(p => `${baseUrl}${p}`) },
          new AbortController().signal,
        );
        expect(requestedPaths).toEqual(tc.paths);
        if (tc.expectedName === null) {
          expect(icon).toBeNull();
        } else {
          expect(icon).not.toBeNull();
          expect(icon!.name).toBe(tc.expectedName);
          expect(icon!.type).toBe(tc.expectedType);
          expect(Buffer.from(await icon!.arrayBuffer())).toEqual(onePixelPng);
        }
      });
    }
  } finally {
    for (const socket of sockets) socket.destroy();
    await new Promise<void>(resolve => server.close(() => resolve()));
  }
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
  await page.route(sample.downloadUrl[0]!, async route => {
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
  await page.route(tsukuyomi.downloadUrl[0]!, async route => {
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
