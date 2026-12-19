import { openControlSections } from './catalog-fixtures';
import { test, expect, type Page } from './test-fixtures';
import { mockSession } from './session-fixtures';

const openNoiseGate = (page: Page) => page.getByRole('slider', { name: 'ノイズゲートのしきい値', exact: true });
const saved = (page: Page) => expect(page.locator('main > .configuration-status')).toHaveAttribute('data-state', 'saved');

for (const filter of [
  { heading: 'ハイパスフィルタ', checkbox: 'ハイパスフィルタを有効にする', slider: 'ハイパスのカットオフ', initiallyEnabled: true },
  { heading: 'ローパスフィルタ', checkbox: 'ローパスフィルタを有効にする', slider: 'ローパスのカットオフ', initiallyEnabled: false },
]) {
  test(`${filter.heading} cutoff follows its enable checkbox while stopped`, async ({ page }) => {
    const state = await mockSession(page);
    await page.goto('/');
    await openControlSections(page);
    await expect(page.getByRole('heading', { name: filter.heading, exact: true })).toBeVisible();
    const checkbox = page.getByRole('checkbox', { name: filter.checkbox });
    const slider = page.getByRole('slider', { name: filter.slider });
    if (filter.initiallyEnabled) {
      await expect(slider).toBeEnabled();
      await checkbox.uncheck();
      await saved(page);
      await expect(slider).toBeDisabled();
      await checkbox.check();
      await saved(page);
      await expect(slider).toBeEnabled();
    } else {
      await expect(slider).toBeDisabled();
      await checkbox.check();
      await saved(page);
      await expect(slider).toBeEnabled();
      await checkbox.uncheck();
      await saved(page);
      await expect(slider).toBeDisabled();
    }
    expect(state.sessionWrites).toHaveLength(0);
  });
}

test('applies filter switches and cutoffs during native audio using the complete configuration', async ({ page }) => {
  const state = await mockSession(page);
  state.active = true;
  await page.goto('/');
  await openControlSections(page);
  const status = page.locator('.configuration-status');
  await page.getByRole('checkbox', { name: 'ローパスフィルタを有効にする' }).check();
  await expect(status).toHaveAttribute('data-state', 'saved');
  await page.getByRole('slider', { name: 'ハイパスのカットオフ' }).press('ArrowRight');
  await expect(status).toHaveAttribute('data-state', 'saved');
  await page.getByRole('slider', { name: 'ローパスのカットオフ' }).press('ArrowLeft');
  await expect(status).toHaveAttribute('data-state', 'saved');
  expect(state.config.enable_low_pass_filter).toBe(true);
  expect(state.config.high_pass_filter_cutoff).toBe(141);
  expect(state.config.low_pass_filter_cutoff).toBe(9499);
  expect(state.operations).toEqual([]);
  expect(state.maxInFlight).toBe(1);
});

for (const scenario of [
  { name: 'inverted cutoffs', active: false, high: 140, low: 100, rate: 48000 },
  { name: 'cutoff above the effective Nyquist limit while running', active: true, high: 140, low: 9500, rate: 300 },
]) {
  test(`does not write ${scenario.name} and permits retry after correction`, async ({ page }) => {
    const state = await mockSession(page);
    state.active = scenario.active;
    state.config.high_pass_filter_cutoff = scenario.high;
    state.config.low_pass_filter_cutoff = scenario.low;
    state.inputSampleRate = scenario.rate;
    await page.goto('/');
    await openControlSections(page);
    await page.getByRole('checkbox', { name: 'ローパスフィルタを有効にする' }).check();
    const status = page.locator('.configuration-status');
    await expect(status.getByRole('alert')).toContainText('カットオフ');
    expect(state.writes).toHaveLength(0);
    if (scenario.active) expect(state.sessionWrites).toHaveLength(0);
    state.config.low_pass_filter_cutoff = 9500;
    state.inputSampleRate = 48000;
    await status.getByRole('button', { name: '保存を再試行' }).click();
    await expect(status).toHaveAttribute('data-state', 'saved');
    expect(state.writes).toHaveLength(1);
    expect(state.config.enable_low_pass_filter).toBe(true);
  });
}

test('requires a model before editing filters', async ({ page }) => {
  const state = await mockSession(page);
  state.config.model_id = null;
  await page.goto('/');
  await openControlSections(page);
  await expect(page.getByRole('checkbox', { name: 'ハイパスフィルタを有効にする' })).toBeDisabled();
  await expect(page.getByRole('slider', { name: 'ハイパスのカットオフ' })).toBeDisabled();
  await expect(page.locator('.noise-section')).toContainText('使用するモデルを選んでください');
  expect(state.writes).toHaveLength(0);
});

test('toggles RNNoise noise suppression both stopped and live', async ({ page }) => {
  const state = await mockSession(page);
  await page.goto('/');
  await openControlSections(page);

  const status = page.locator('main > .configuration-status');
  const toggle = page.getByRole('checkbox', { name: 'RNNoiseノイズ抑制を有効にする' });
  await expect(toggle).toBeEnabled();
  await expect(toggle).toBeChecked();

  await toggle.uncheck();
  await expect(status).toHaveAttribute('data-state', 'saved');
  expect(state.config.enable_noise_suppression).toBe(false);
  expect(state.sessionWrites).toHaveLength(0);

  state.active = true;
  await page.reload();
  await openControlSections(page);
  await expect(toggle).toBeEnabled();
  await expect(toggle).not.toBeChecked();

  await toggle.check();
  await expect(status).toHaveAttribute('data-state', 'saved');
  expect(state.config.enable_noise_suppression).toBe(true);
  expect(state.sessionWrites).toHaveLength(1);
  expect(state.sessionWrites[0].enable_noise_suppression).toBe(true);
});

test('updates the noise gate during native audio while retaining the complete configuration', async ({ page }) => {
  const state = await mockSession(page);
  state.active = true;
  await page.goto('/');
  await openControlSections(page);
  const gate = openNoiseGate(page);
  await expect(gate).toBeEnabled();
  await expect(gate).toHaveAttribute('aria-valuetext', '-55 dB');
  await expect(gate).toHaveAttribute('aria-valuemin', '-100');
  await expect(gate).toHaveAttribute('aria-valuemax', '0');
  await expect(page.locator('.noise-section')).not.toContainText('−100 dB 以下ではノイズゲートが無効');
  await expect(page.getByRole('checkbox', { name: 'ノイズゲートを有効にする' })).toBeChecked();
  state.config.high_pass_filter_cutoff = 188;
  await gate.press('ArrowRight');
  await saved(page);
  expect(state.config.noise_gate).toBe(-54);
  expect(state.config.high_pass_filter_cutoff).toBe(188);
  expect(state.operations).toEqual([]);
});

test('keeps failed noise-gate edits for explicit retry and merges fresh settings', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  const state = await mockSession(page);
  state.putStatus = 500;
  await page.goto('/');
  await openControlSections(page);
  const gate = openNoiseGate(page);
  await gate.press('ArrowRight');
  const status = page.locator('main > .configuration-status');
  await expect(status.getByRole('alert')).toContainText('HTTP 500');
  const bounds = await status.boundingBox();
  expect(bounds).not.toBeNull();
  expect(bounds!.y).toBeGreaterThanOrEqual(0);
  expect(bounds!.y + bounds!.height).toBeLessThanOrEqual(812);
  await gate.press('Home');
  await expect(gate).toHaveAttribute('aria-valuenow', '-100');
  expect(state.writes).toHaveLength(1);
  state.config.high_pass_filter_cutoff = 222;
  state.putStatus = 200;
  await status.getByRole('button', { name: '保存を再試行' }).click();
  await expect(status).toHaveAttribute('data-state', 'saved');
  expect(state.config.noise_gate).toBe(-100);
  expect(state.config.high_pass_filter_cutoff).toBe(222);
});

test('disables the noise gate at -100 dB and restores the previous threshold when enabled', async ({ page }) => {
  const state = await mockSession(page);
  state.active = true;
  await page.goto('/');
  await openControlSections(page);
  const toggle = page.getByRole('checkbox', { name: 'ノイズゲートを有効にする' });
  const gate = openNoiseGate(page);
  await toggle.uncheck();
  await saved(page);
  expect(state.config.noise_gate).toBe(-100);
  await expect(gate).toBeDisabled();
  await expect(gate).toHaveAttribute('aria-valuetext', '-100 dB');
  await toggle.check();
  await saved(page);
  expect(state.config.noise_gate).toBe(-55);
  await expect(gate).toBeEnabled();
});

test('treats legacy noise-gate values below -100 dB as disabled without changing them on load', async ({ page }) => {
  const state = await mockSession(page);
  state.config.noise_gate = -120;
  await page.goto('/');
  await openControlSections(page);
  const toggle = page.getByRole('checkbox', { name: 'ノイズゲートを有効にする' });
  const gate = openNoiseGate(page);
  await expect(toggle).not.toBeChecked();
  await expect(gate).toBeDisabled();
  await expect(gate).toHaveAttribute('aria-valuetext', '-100 dB');
  expect(state.writes).toHaveLength(0);
  await toggle.check();
  await saved(page);
  expect(state.config.noise_gate).toBe(-60);
});
