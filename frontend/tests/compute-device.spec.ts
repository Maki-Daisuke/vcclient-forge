import { expect, test } from './test-fixtures';
import { mockSession } from './session-fixtures';
import { openControlSections } from './catalog-fixtures';

async function openInference(page: import('@playwright/test').Page) {
  await page.goto('/');
  await openControlSections(page);
  return page.getByRole('combobox', { name: '優先デバイス' });
}

test('lists compute devices and saves the selection on start', async ({ page }) => {
  const state = await mockSession(page);
  const select = await openInference(page);
  await expect(select).toBeEnabled();
  await expect(select).toHaveValue('2');
  await expect(select.locator('option')).toHaveText(['CPU', '[CUDA] NVIDIA Test GPU', '[DirectML] Test GPU']);
  await select.selectOption('1');
  await expect(select).toHaveValue('1');
  expect(state.writes).toHaveLength(0);
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect.poll(() => state.writes.length).toBeGreaterThanOrEqual(1);
  expect(state.writes[0].compute_device_id).toBe(1);
  expect(state.writes[0].default_chunk_sec).toBeNull();
  await expect.poll(() => state.sessionWrites.length).toBeGreaterThanOrEqual(1);
  expect(state.sessionWrites[0].compute_device_id).toBe(1);
  await expect(select).toHaveValue('1');
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  await expect(select).toBeDisabled();
  await expect(page.getByRole('button', { name: '自動選択' })).toBeDisabled();
});

test('auto-selects a device and recommended chunk duration and saves them when starting', async ({ page }) => {
  const state = await mockSession(page);
  let release!: () => void;
  const pending = new Promise<void>(resolve => { release = resolve; });
  await page.route('**/api/devices/compute/auto-select', async route => {
    expect(route.request().method()).toBe('POST');
    await pending;
    await route.fulfill({
      json: {
        compute_device_id: 1,
        device: { id: 1, name: '[CUDA] NVIDIA Test GPU' },
        recommended_chunk_sec: 0.2,
      },
    });
  });
  const select = await openInference(page);
  const chunkSlider = page.getByRole('slider', { name: 'チャンクフレーム（秒）', exact: true });
  await expect(chunkSlider).toHaveAttribute('aria-valuetext', '0.3 s');
  await page.getByRole('button', { name: '自動選択' }).click();
  await expect(page.getByRole('button', { name: 'デバイスを確認中…' })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'デバイスを確認中…' }).locator('.pending-spinner')).toBeVisible();
  await expect(select).toBeDisabled();
  await expect(page.getByRole('button', { name: '開始', exact: true })).toBeDisabled();
  release();
  await expect(select).toHaveValue('1');
  await expect(chunkSlider).toHaveAttribute('aria-valuetext', '0.2 s');
  await expect(page.getByRole('button', { name: '自動選択' })).toBeEnabled();
  await expect(page.getByRole('button', { name: '自動選択' }).locator('.pending-spinner')).toHaveCount(0);
  expect(state.writes).toHaveLength(0);
  expect(state.modelWrites).toHaveLength(0);
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect.poll(() => state.sessionWrites.length).toBe(1);
  expect(state.modelWrites).toEqual([{ id: 'model_b', data: { chunk_sec: 0.2 } }]);
  expect(state.writes[0].compute_device_id).toBe(1);
  expect(state.writes[0].default_chunk_sec).toBe(0.2);
  expect(state.sessionWrites[0].compute_device_id).toBe(1);
  expect(state.sessionWrites[0].chunk_sec).toBe(0.2);
});

test('keeps the previous selection when auto-selection fails', async ({ page }) => {
  const state = await mockSession(page);
  await page.route('**/api/devices/compute/auto-select', route => route.fulfill({ status: 500 }));
  const select = await openInference(page);
  await page.getByRole('button', { name: '自動選択' }).click();
  await expect(page.getByRole('alert')).toContainText('自動選択できませんでした');
  await expect(select).toHaveValue('2');
  await expect(page.getByRole('button', { name: '自動選択' })).toBeEnabled();
  expect(state.writes).toHaveLength(0);
});

test('rejects an auto-selection response for an unknown device or out-of-range chunk duration', async ({ page }) => {
  await mockSession(page);
  let responsePayload: Record<string, unknown> = {
    compute_device_id: 99,
    device: { id: 99, name: 'Unknown device' },
    recommended_chunk_sec: 0.2,
  };
  await page.route('**/api/devices/compute/auto-select', route => route.fulfill({
    json: responsePayload,
  }));
  const select = await openInference(page);
  await page.getByRole('button', { name: '自動選択' }).click();
  await expect(page.getByRole('alert')).toContainText('自動選択できませんでした');
  await expect(select).toHaveValue('2');

  responsePayload = {
    compute_device_id: 1,
    device: { id: 1, name: '[CUDA] NVIDIA Test GPU' },
    recommended_chunk_sec: 0.01,
  };
  await page.getByRole('button', { name: '自動選択' }).click();
  await expect(page.getByRole('alert')).toContainText('自動選択できませんでした');
  await expect(select).toHaveValue('2');
});

test('shows an unavailable list without hiding other settings', async ({ page }) => {
  await mockSession(page);
  await page.route('**/api/devices/compute', route => route.fulfill({ status: 503 }));
  const select = await openInference(page);
  await expect(select).toBeDisabled();
  await expect(select.locator('option:checked')).toContainText('一覧を取得できません');
  await expect(page.getByRole('button', { name: '開始', exact: true })).toBeEnabled();
});

test('does not label an unknown selected ID as CPU or another device', async ({ page }) => {
  const state = await mockSession(page);
  state.config.compute_device_id = 99;
  const select = await openInference(page);
  await expect(select.locator('option:checked')).toContainText('デバイス #99');
  await expect(select.locator('option:checked')).toHaveAttribute('disabled', '');
  await expect(select).toBeEnabled();
});

test('reports an invalid compute device rejected by the session endpoint', async ({ page }) => {
  const state = await mockSession(page);
  state.startStatus = 422;
  state.startErrorCode = 'invalid_compute_device';
  state.startErrorMessage = 'Compute device 1 does not exist.';
  const select = await openInference(page);
  await expect(select).toBeEnabled();
  await select.selectOption('1');
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('利用できません');
  expect(state.config.compute_device_id).toBe(1);
});

test('remaps a shifted compute device ID by canonical_id on start', async ({ page }) => {
  const state = await mockSession(page);
  state.config.compute_device_id = 2;
  let devices = [
    { id: 0, canonical_id: 'cpu', name: 'CPU' },
    { id: 1, canonical_id: 'openvino:cpu:0', name: '[OpenVINO] CPU' },
    { id: 2, canonical_id: 'webgpu:0', name: '[WebGPU] RX 9060 XT' },
  ];
  await page.route('**/api/devices/compute', route => route.fulfill({ json: devices }));
  const select = await openInference(page);
  await expect(select).toHaveValue('2');

  devices = [
    { id: 0, canonical_id: 'cpu', name: 'CPU' },
    { id: 1, canonical_id: 'openvino:gpu:0', name: '[OpenVINO] GPU' },
    { id: 2, canonical_id: 'openvino:cpu:0', name: '[OpenVINO] CPU' },
    { id: 3, canonical_id: 'webgpu:0', name: '[WebGPU] RX 9060 XT' },
  ];
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect.poll(() => state.sessionWrites.length).toBe(1);
  expect(state.writes[0].compute_device_id).toBe(3);
  expect(state.sessionWrites[0].compute_device_id).toBe(3);
  await expect(select).toHaveValue('3');
});

test('aborts start when the previously selected compute device disappears', async ({ page }) => {
  const state = await mockSession(page);
  state.config.compute_device_id = 2;
  let devices = [
    { id: 0, canonical_id: 'cpu', name: 'CPU' },
    { id: 1, canonical_id: 'openvino:cpu:0', name: '[OpenVINO] CPU' },
    { id: 2, canonical_id: 'webgpu:0', name: '[WebGPU] RX 9060 XT' },
  ];
  await page.route('**/api/devices/compute', route => route.fulfill({ json: devices }));
  const select = await openInference(page);
  await expect(select).toHaveValue('2');

  devices = [
    { id: 0, canonical_id: 'cpu', name: 'CPU' },
    { id: 1, canonical_id: 'openvino:gpu:0', name: '[OpenVINO] GPU' },
    { id: 2, canonical_id: 'openvino:cpu:0', name: '[OpenVINO] CPU' },
  ];
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('利用できません');
  expect(state.writes).toHaveLength(0);
  expect(state.sessionWrites).toHaveLength(0);
  await expect(select).toBeEnabled();
  await expect(select).toHaveValue('');
  await expect(select.locator('option')).toHaveText(['—', 'CPU', '[OpenVINO] GPU', '[OpenVINO] CPU']);

  await select.selectOption('2');
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect.poll(() => state.sessionWrites.length).toBe(1);
  expect(state.sessionWrites[0].compute_device_id).toBe(2);
});

test('refreshes compute devices automatically after backend reconnect', async ({ page }) => {
  const state = await mockSession(page);
  state.config.compute_device_id = 2;
  let devices = [
    { id: 0, canonical_id: 'cpu', name: 'CPU' },
    { id: 1, canonical_id: 'openvino:cpu:0', name: '[OpenVINO] CPU' },
    { id: 2, canonical_id: 'webgpu:0', name: '[WebGPU] RX 9060 XT' },
  ];
  await page.route('**/api/devices/compute', route => route.fulfill({ json: devices }));
  const select = await openInference(page);
  await expect(select).toHaveValue('2');

  const disconnected = page.waitForResponse(res => new URL(res.url()).pathname === '/api/session' && res.status() === 503);
  state.infoFail = true;
  await disconnected;

  devices = [
    { id: 0, canonical_id: 'cpu', name: 'CPU' },
    { id: 1, canonical_id: 'openvino:gpu:0', name: '[OpenVINO] GPU' },
    { id: 2, canonical_id: 'openvino:cpu:0', name: '[OpenVINO] CPU' },
    { id: 3, canonical_id: 'webgpu:0', name: '[WebGPU] RX 9060 XT' },
  ];
  state.infoFail = false;

  await expect(select.locator('option')).toHaveText([
    'CPU',
    '[OpenVINO] GPU',
    '[OpenVINO] CPU',
    '[WebGPU] RX 9060 XT',
  ]);
  await expect(select).toHaveValue('3');
});
