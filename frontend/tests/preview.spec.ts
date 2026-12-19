import { test, expect } from './test-fixtures';
import { mockCatalog, openControlSections } from './catalog-fixtures';
import { readFileSync } from 'node:fs';

const { version } = JSON.parse(readFileSync(new URL('../../package.json', import.meta.url), 'utf8')) as { version: string };

test.beforeEach(async ({ page }) => { await mockCatalog(page, { expandSections: false }); });

test('initialization only reads backend data and keeps browser audio and device access disabled', async ({ page }) => {
  const errors: string[] = [];
  const backendRequests: string[] = [];
  page.on('pageerror', error => errors.push(error.message));
  page.on('request', request => {
    if (/\/api\//.test(request.url())) backendRequests.push(request.url());
  });
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = () => { throw new Error('Unexpected microphone access'); };
    navigator.mediaDevices.enumerateDevices = () => { throw new Error('Unexpected device enumeration'); };
    window.WebSocket = class { constructor() { throw new Error('Unexpected WebSocket'); } } as unknown as typeof WebSocket;
  });
  await page.goto('/');
  await openControlSections(page);
  await expect(page.getByRole('heading', { name: 'VCClient Forge' })).toBeVisible();
  await expect(page.getByRole('heading', { name: '2. Test model B' })).toBeVisible();
  await expect(page.getByRole('button', { name: '開始', exact: true })).toBeEnabled();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'パススルー', exact: true })).toBeDisabled();
  await expect(page.getByRole('button', { name: '録音', exact: true })).toBeEnabled();
  const sliders = page.getByRole('slider');
  await expect(sliders).toHaveCount(10);
  for (const name of ['入力音量', '出力音量']) await expect(page.getByRole('slider', { name, exact: true })).toBeEnabled();
  for (const name of ['ピッチ調整', 'フォルマント調整', 'Index使用率']) await expect(page.getByRole('slider', { name, exact: true })).toBeDisabled();
  await page.getByRole('button', { name: '配色を切り替える' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await expect.poll(() => [...new Set(backendRequests.map(url => new URL(url).pathname))].sort()).toEqual([
    '/api/devices/audio',
    '/api/devices/audio/inputs/8/formats',
    '/api/devices/audio/outputs/11/rates',
    '/api/devices/compute',
    '/api/models',
    '/api/models/model_b/icon',
    '/api/session',
    '/api/settings',
  ]);
  expect(errors).toEqual([]);
});

test('starts closed and restores each section after reloading', async ({ page }) => {
  await page.goto('/');
  const groups = page.locator('.controls-column > details.control-group');
  for (const group of await groups.all()) await expect(group).not.toHaveAttribute('open');
  await groups.nth(1).locator('summary').click();
  await groups.nth(2).locator('summary').click();
  await expect.poll(() => page.evaluate(() => localStorage.getItem('vcclient-forge.control-sections.v1')))
    .toContain('"volume":true');
  await page.reload();
  await expect(groups.nth(0)).not.toHaveAttribute('open');
  await expect(groups.nth(1)).toHaveAttribute('open');
  await expect(groups.nth(2)).toHaveAttribute('open');
  await expect(groups.nth(3)).not.toHaveAttribute('open');
  await groups.nth(1).locator('summary').click();
  await expect.poll(() => page.evaluate(() => localStorage.getItem('vcclient-forge.control-sections.v1')))
    .toContain('"input":false');
  await page.reload();
  await expect(groups.nth(1)).not.toHaveAttribute('open');
  await expect(groups.nth(2)).toHaveAttribute('open');
  await page.evaluate(() => localStorage.setItem('vcclient-forge.control-sections.v1', '{invalid'));
  await page.reload();
  for (const group of await groups.all()) await expect(group).not.toHaveAttribute('open');
  await groups.nth(0).locator('summary').click();
  await expect(groups.nth(0)).toHaveAttribute('open');
});

test('controls remain usable when storage access throws', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', { get() { throw new Error('Storage unavailable'); } });
  });
  await page.goto('/');
  const groups = page.locator('.controls-column > details.control-group');
  for (const group of await groups.all()) await expect(group).not.toHaveAttribute('open');
  await groups.nth(0).locator('summary').click();
  await expect(groups.nth(0)).toHaveAttribute('open');
});

test('dialogs open, trap focus, close with Escape, and restore focus', async ({ page }) => {
  await page.goto('/');
  await expect(page.getByRole('heading', { name: '2. Test model B' })).toBeVisible();
  for (const { trigger } of [
    { trigger: page.getByRole('button', { name: 'アップロード', exact: true }) },
    { trigger: page.getByRole('region', { name: 'モデル選択' }).getByRole('button', { name: '詳細設定', exact: true }) },
    { trigger: page.getByRole('navigation', { name: '詳細設定' }).getByRole('button', { name: '詳細設定', exact: true }) },
    { trigger: page.getByRole('button', { name: 'このアプリについて', exact: true }) },
  ]) {
    await trigger.click();
    const dialog = page.getByRole('dialog');
    await expect(dialog).toBeVisible();
    for (const field of await dialog.locator('input, select, textarea').all()) {
      await expect(field).toBeEnabled();
    }
    await page.keyboard.press('Tab');
    expect(await dialog.evaluate(element => element.contains(document.activeElement))).toBe(true);
    await page.keyboard.press('Escape');
    await expect(dialog).toHaveCount(0);
    await expect(trigger).toBeFocused();
  }
});

test('nested model dialogs restore their parent', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('region', { name: 'モデル選択' }).getByRole('button', { name: '詳細設定', exact: true }).click();
  await page.getByRole('dialog').getByRole('button', { name: 'モデルを削除', exact: true }).click();
  await expect(page.getByRole('dialog', { name: 'このモデルを削除しますか？' })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog', { name: 'このモデルを削除しますか？' })).toHaveCount(0);
  await expect(page.getByRole('button', { name: 'モデルを削除', exact: true })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
});

test('all community languages and narrow RTL layouts render without page overflow', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto('/');
  for (const language of ['en', 'ja', 'ko', 'de', 'ar', 'el', 'es', 'fr', 'it', 'la', 'ms', 'ru', 'zh']) {
    await page.locator('.header-actions select').selectOption(language);
    await expect(page.locator('html')).toHaveAttribute('lang', language);
    await expect(page.locator('html')).toHaveAttribute('dir', language === 'ar' ? 'rtl' : 'ltr');
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    await expect(page.locator('main')).not.toContainText(/common\.|forge\./);
  }
});

test('about dialog shows version, external attributes, and opens links via window.open in desktop host', async ({ page }) => {
  await page.addInitScript(() => {
    const opened: string[] = [];
    (window as unknown as { openedUrls: string[]; vcclientForge: object }).openedUrls = opened;
    (window as unknown as { vcclientForge: object }).vcclientForge = { openLogWindow: () => true };
    window.open = ((url?: string | URL) => {
      if (url) opened.push(String(url));
      return null;
    }) as typeof window.open;
  });
  await page.goto('/');
  await page.getByRole('button', { name: 'このアプリについて', exact: true }).click();
  const dialog = page.getByRole('dialog', { name: 'このアプリについて' });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByText(`v${version}`, { exact: true })).toBeVisible();
  await expect(dialog).toContainText('Forked from w-okada/voice-changer');

  const upstreamLink = dialog.getByRole('link', { name: 'w-okada/voice-changer' });
  const forgeLink = dialog.getByRole('link', { name: /Project Page/ });
  const issuesLink = dialog.getByRole('link', { name: /GitHub Issues/ });
  for (const [link, href] of [
    [upstreamLink, 'https://github.com/w-okada/voice-changer'],
    [forgeLink, 'https://github.com/Maki-Daisuke/vcclient-forge'],
    [issuesLink, 'https://github.com/Maki-Daisuke/vcclient-forge/issues'],
  ] as const) {
    await expect(link).toHaveAttribute('href', href);
    await expect(link).toHaveAttribute('target', '_blank');
    await expect(link).toHaveAttribute('rel', /\bnoopener\b/);
    await link.click();
  }
  expect(await page.evaluate(() => (window as unknown as { openedUrls: string[] }).openedUrls)).toEqual([
    'https://github.com/w-okada/voice-changer',
    'https://github.com/Maki-Daisuke/vcclient-forge',
    'https://github.com/Maki-Daisuke/vcclient-forge/issues',
  ]);
});
