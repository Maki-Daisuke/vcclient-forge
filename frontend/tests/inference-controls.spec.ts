import { expect, test } from './test-fixtures';
import { mockSession } from './session-fixtures';
import { openControlSections, waitForControlSection } from './catalog-fixtures';

const chunk = 'チャンクフレーム（秒）';
const extra = 'Extraフレーム（秒）';
const saved = 'main > .configuration-status';

test('shows the selected compute device when inference settings are collapsed', async ({ page }) => {
  const state = await mockSession(page, { expandSections: false });
  await page.goto('/');
  const section = page.locator('details.inference-section');
  const badge = section.locator('.control-group-summary-value');
  await expect(badge).toBeVisible();
  await expect(badge).toHaveText('[DirectML] Test GPU');
  await section.locator('summary').click();
  await waitForControlSection(page, 'inference');
  await expect(badge).toBeHidden();
  await section.getByLabel('優先デバイス').selectOption('1');
  expect(state.config.compute_device_id).toBe(2);
  await section.locator('summary').click();
  await waitForControlSection(page, 'inference', false);
  await expect(badge).toBeVisible();
  await expect(badge).toHaveText('[CUDA] NVIDIA Test GPU');
  await page.reload();
  await expect(badge).toHaveText('[DirectML] Test GPU');
});

test('explains inference controls are unavailable during conversion', async ({ page }) => {
  const state = await mockSession(page);
  state.active = true;
  await page.goto('/');
  await openControlSections(page);
  for (const name of ['優先デバイス', chunk, extra]) {
    const group = page.getByRole('group', { name, exact: true });
    const tooltip = group.getByRole('tooltip', { includeHidden: true });
    await expect(tooltip).toHaveText('音声の停止中に変更できます。');
    await group.hover();
    await expect(tooltip).toBeVisible();
    await group.focus();
    await expect(tooltip).toBeVisible();
  }
});

test('saves chunk in the selected model and retains other slot fields', async ({ page }) => {
  const state = await mockSession(page);
  const other = structuredClone(state.models.find(model => model.id === 'model_a')!);
  await page.goto('/');
  await openControlSections(page);
  const slider = page.getByRole('slider', { name: chunk });
  await slider.press('End');
  await expect(slider).toHaveAttribute('aria-valuetext', '1 s');
  expect(state.modelWrites).toHaveLength(0);
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  expect(state.modelWrites).toHaveLength(1);
  expect(state.modelWrites[0]).toMatchObject({ id: 'model_b', data: { chunk_sec: 1 } });
  expect(state.models.find(model => model.id === 'model_a')).toEqual(other);
  await page.getByRole('button', { name: '停止', exact: true }).click();
  await page.getByRole('button', { name: 'Test model A', exact: true }).click();
  await expect(slider).toHaveAttribute('aria-valuetext', '0.5 s');
  await page.getByRole('button', { name: 'Test model B', exact: true }).click();
  await expect(slider).toHaveAttribute('aria-valuetext', '1 s');
  await page.getByRole('button', { name: '再読み込み', exact: true }).click();
  await expect(slider).toHaveAttribute('aria-valuetext', '1 s');
});

test('rechecks stopped audio before writing staged inference settings on start', async ({ page }) => {
  const state = await mockSession(page);
  await page.goto('/');
  await openControlSections(page);
  const slider = page.getByRole('slider', { name: chunk });
  await expect(slider).toBeEnabled();
  state.active = true;
  await slider.press('End');
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.locator(saved).getByRole('alert')).toContainText('音声を停止');
  expect(state.writes).toHaveLength(0);
  expect(state.modelWrites).toHaveLength(0);
});

test('keeps stopped-only settings in the UI while saving live gains, then applies them on start', async ({ page }) => {
  const state = await mockSession(page);
  let release!: () => void;
  state.modelGate = new Promise<void>(resolve => { release = resolve; });
  await page.goto('/');
  await openControlSections(page);
  await page.getByLabel('優先デバイス').selectOption('1');
  await page.getByRole('slider', { name: chunk }).press('End');
  await page.getByRole('slider', { name: extra }).press('End');
  expect(state.writes).toHaveLength(0);
  expect(state.modelWrites).toHaveLength(0);
  await page.getByRole('slider', { name: '入力音量', exact: true }).press('ArrowRight');
  await expect.poll(() => state.writes.length).toBe(1);
  expect(state.config.compute_device_id).toBe(2);
  expect(state.config.extra_frame_sec).toBe(0.68);
  expect(state.models.find(model => model.id === 'model_b')!.chunk_sec).toBe(0.3);
  const start = page.getByRole('button', { name: '開始', exact: true });
  await expect(start).toBeEnabled();
  await start.click();
  await expect.poll(() => state.modelWrites.length).toBe(1);
  await expect(page.getByRole('status').filter({ hasText: 'ウォームアップ中' })).toBeVisible();
  await expect(page.getByRole('tooltip', { name: 'ウォームアップ中……' })).toBeVisible();
  state.modelGate = null;
  release();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  expect(state.models.find(model => model.id === 'model_b')!.chunk_sec).toBe(1);
  expect(state.config.compute_device_id).toBe(1);
  expect(state.config.extra_frame_sec).toBe(2);
  expect(state.config.input_gain).toBe(2.71);
});

test('keeps staged model edits when saving at start fails', async ({ page }) => {
  const state = await mockSession(page);
  state.modelStatus = 503;
  await page.goto('/');
  await openControlSections(page);
  const slider = page.getByRole('slider', { name: chunk });
  await slider.press('End');
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('HTTP 503');
  expect(state.active).toBe(false);
  await expect(slider).toHaveAttribute('aria-valuetext', '1 s');
  state.modelStatus = 200;
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  expect(state.models.find(model => model.id === 'model_b')!.chunk_sec).toBe(1);
});

test('retains staged configuration after a failed start and applies it on retry', async ({ page }) => {
  const state = await mockSession(page);
  state.putStatus = 503;
  await page.goto('/');
  await openControlSections(page);
  const device = page.getByLabel('優先デバイス');
  const extraSlider = page.getByRole('slider', { name: extra });
  await device.selectOption('1');
  await extraSlider.press('End');
  expect(state.writes).toHaveLength(0);

  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('HTTP 503');
  expect(state.active).toBe(false);
  expect(state.operations).not.toContain('start');
  expect(state.config.compute_device_id).toBe(2);
  expect(state.config.extra_frame_sec).toBe(0.68);
  await expect(device).toHaveValue('1');
  await expect(extraSlider).toHaveAttribute('aria-valuetext', '2 s');

  state.putStatus = 200;
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  expect(state.config.compute_device_id).toBe(1);
  expect(state.config.extra_frame_sec).toBe(2);
});

test('applies staged settings for multiple models without losing the selected model', async ({ page }) => {
  const state = await mockSession(page);
  await page.goto('/');
  await openControlSections(page);
  const chunkSlider = page.getByRole('slider', { name: chunk });
  await chunkSlider.press('End');
  await page.getByRole('button', { name: 'Test model A', exact: true }).click();
  await expect(chunkSlider).toHaveAttribute('aria-valuetext', '0.5 s');
  await chunkSlider.press('End');
  await page.getByRole('radio', { name: 'RMVPE' }).check();
  expect(state.modelWrites).toHaveLength(0);
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  expect(state.config.model_id).toBe('model_a');
  expect(state.modelWrites.map(write => write.id)).toEqual(['model_a', 'model_b']);
  expect(state.models.find(model => model.id === 'model_a')).toMatchObject({ chunk_sec: 1, pitch_estimator: 'rmvpe' });
  expect(state.models.find(model => model.id === 'model_b')).toMatchObject({ chunk_sec: 1 });
});

test('stages Boost Mode while stopped, locks it while running, and applies it on start', async ({ page }) => {
  const state = await mockSession(page);
  await page.goto('/');
  await openControlSections(page);
  const boost = page.getByRole('checkbox', { name: 'Boost Mode', exact: true });
  await expect(boost).not.toBeChecked();
  await expect(boost).toBeEnabled();
  await boost.check();
  await expect(boost).toBeChecked();
  expect(state.writes).toHaveLength(0);

  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  expect(state.writes).toHaveLength(1);
  expect(state.config.boost_mode).toBe(true);
  expect(state.sessionWrites[0]?.boost_mode).toBe(true);

  await expect(boost).toBeDisabled();
  const group = page.getByRole('group', { name: 'Boost Mode', exact: true });
  const tooltip = group.getByRole('tooltip', { includeHidden: true });
  await expect(tooltip).toHaveText('音声の停止中に変更できます。');
  await group.hover();
  await expect(tooltip).toBeVisible();
});

test('hides Boost Mode on macOS backends and resets any stale boost_mode flag on start', async ({ page }) => {
  const state = await mockSession(page);
  state.config.model_id = 'model_a';
  state.config.compute_device_id = 1;
  state.config.boost_mode = true;
  await page.route('**/api/devices/compute', route => route.fulfill({
    json: [
      { id: 0, provider: 'cpu', name: 'CPU' },
      { id: 1, provider: 'coreml', name: '[CoreML] Apple M2 (ANE + GPU + CPU)' },
      { id: 2, provider: 'coreml', name: '[CoreML] Apple M2 (GPU + CPU)' },
    ],
  }));
  await page.route('**/api/devices/audio', route => route.fulfill({
    json: {
      inputs: [{ index: 8, name: 'MacBook Pro Microphone', host_api: 'Core Audio', max_input_channels: 1 }],
      outputs: [{ index: 11, name: 'MacBook Pro Speakers', host_api: 'Core Audio' }],
    },
  }));

  await page.goto('/');
  await openControlSections(page);

  await expect(page.getByRole('combobox', { name: '優先デバイス' })).toHaveValue('1');
  await expect(page.getByRole('checkbox', { name: 'Boost Mode', exact: true })).toHaveCount(0);
  await expect(page.getByRole('slider', { name: 'Index使用率', exact: true })).toBeEnabled();
  await expect(page.getByRole('slider', { name: 'フォルマント調整', exact: true })).toBeEnabled();

  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  expect(state.config.boost_mode).toBe(false);
  expect(state.sessionWrites[0]?.boost_mode).toBe(false);
  await expect(page.getByRole('slider', { name: 'フォルマント調整', exact: true })).toBeEnabled();
});
