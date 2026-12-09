import { expect, test } from './test-fixtures';
import { openControlSections } from './catalog-fixtures';
import { mockSession } from './session-fixtures';

test('preserves per-device WASAPI settings when updating a running session', async ({ page }) => {
  const state = await mockSession(page);
  state.config.audio_input_wasapi_exclusive = true;
  state.config.audio_output_wasapi_exclusive = false;
  state.config.audio_monitor_wasapi_exclusive = true;
  state.active = true;
  await page.goto('/');
  await openControlSections(page);

  await page.getByRole('slider', { name: '入力音量', exact: true }).press('ArrowRight');
  await expect.poll(() => state.writes.length).toBe(1);
  expect(state.sessionWrites[0]).not.toHaveProperty('wasapi_exclusive_enabled');
  expect(state.sessionWrites[0]).toMatchObject({
    audio_input_wasapi_exclusive: true,
    audio_output_wasapi_exclusive: false,
    audio_monitor_wasapi_exclusive: true,
  });
});

test('disables both WASAPI modes of a device selected for the other output', async ({ page }) => {
  await mockSession(page);
  await page.goto('/');
  await openControlSections(page);

  const output = page.getByRole('combobox', { name: '出力デバイス（スピーカー）', exact: true });
  const monitor = page.getByRole('combobox', { name: 'モニター用出力デバイス（スピーカー）', exact: true });
  await expect(monitor.locator('option[value="11"]')).toBeDisabled();
  await expect(monitor.locator('option[value="11:exclusive"]')).toBeDisabled();

  await monitor.selectOption('25:exclusive');
  await expect(output.locator('option[value="25"]')).toBeDisabled();
  await expect(output.locator('option[value="25:exclusive"]')).toBeDisabled();

  await monitor.selectOption('-1');
  await expect(output.locator('option[value="25"]')).toBeEnabled();
  await expect(output.locator('option[value="25:exclusive"]')).toBeEnabled();
});

test('hides advanced audio controls and resets their settings when switched off', async ({ page }) => {
  const state = await mockSession(page);
  state.config.audio_input_device_sample_rate = -1;
  state.config.audio_output_device_sample_rate = -1;
  await page.goto('/');
  await openControlSections(page);

  const advanced = page.getByRole('switch', { name: '詳細設定', exact: true });
  const legacy = page.getByRole('checkbox', { name: 'レガシーデバイスを表示' });
  const rates = page.getByRole('spinbutton', { name: /サンプルレート/ });
  const input = page.getByRole('combobox', { name: '入力デバイス（マイク）', exact: true });
  const output = page.getByRole('combobox', { name: '出力デバイス（スピーカー）', exact: true });
  const monitor = page.getByRole('combobox', { name: 'モニター用出力デバイス（スピーカー）', exact: true });

  await expect(advanced).not.toBeChecked();
  await expect(input.locator('option[value$=":exclusive"]')).toHaveCount(0);
  await expect(legacy).toHaveCount(0);
  await expect(rates).toHaveCount(0);

  await advanced.check();
  await legacy.check();
  await input.selectOption('8:exclusive');
  await monitor.selectOption('25:exclusive');
  await expect(rates).toHaveCount(3);
  for (const rate of await rates.all()) {
    await rate.fill('96000');
    await rate.press('Tab');
  }

  await advanced.uncheck();
  await expect(input).toHaveValue('-1');
  await expect(output).toHaveValue('11');
  await expect(monitor).toHaveValue('-1');
  await expect(input.locator('option[value$=":exclusive"]')).toHaveCount(0);
  await expect(rates).toHaveCount(0);
  await expect(legacy).toHaveCount(0);

  await advanced.check();
  await expect(legacy).not.toBeChecked();
  for (const rate of await rates.all()) await expect(rate).toHaveValue('');
  await advanced.uncheck();
  await input.selectOption('8');
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  expect(state.sessionWrites[0]).toMatchObject({
    audio_input_wasapi_exclusive: false,
    audio_monitor_wasapi_exclusive: false,
    audio_monitor_device_index: -1,
    audio_input_device_sample_rate: -1,
    audio_output_device_sample_rate: -1,
    audio_monitor_device_sample_rate: -1,
  });
  await expect(advanced).toBeDisabled();
});

test('applies WASAPI mode per stream and preserves the rate when switching modes', async ({ page }) => {
  const state = await mockSession(page);
  await page.goto('/');
  await openControlSections(page);
  await expect(page.getByRole('switch', { name: '詳細設定', exact: true })).toBeChecked();

  const input = page.getByRole('combobox', { name: '入力デバイス（マイク）', exact: true });
  const output = page.getByRole('combobox', { name: '出力デバイス（スピーカー）', exact: true });
  await input.selectOption({ label: 'USB microphone (WASAPI・排他)' });
  await expect(output.locator('option:checked')).toHaveText('USB speakers (WASAPI・共有)');
  const inputRate = page.getByRole('spinbutton', { name: '入力デバイスのサンプルレート (Hz)' });
  const outputRate = page.getByRole('spinbutton', { name: '出力デバイスのサンプルレート (Hz)' });
  const monitorRate = page.getByRole('spinbutton', { name: 'モニターデバイスのサンプルレート (Hz)' });
  await expect(monitorRate).toBeDisabled();
  await inputRate.fill('96000');
  await inputRate.press('Tab');
  await outputRate.fill('0');
  await outputRate.press('Tab');
  await expect(outputRate).toHaveValue('');
  await outputRate.fill('0');
  await outputRate.press('Tab');
  await expect(outputRate).toHaveValue('');
  expect(state.writes).toHaveLength(0);

  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  const expected = {
    audio_input_wasapi_exclusive: true,
    audio_output_wasapi_exclusive: false,
    audio_monitor_wasapi_exclusive: false,
    audio_input_device_sample_rate: 96000,
    audio_output_device_sample_rate: -1,
  };
  expect(state.config).toMatchObject(expected);
  expect(state.sessionWrites[0]).toMatchObject(expected);
  await expect(input).toBeDisabled();
  await expect(inputRate).toBeDisabled();

  await page.getByRole('button', { name: '停止', exact: true }).click();
  await input.selectOption({ label: 'USB microphone (WASAPI・共有)' });
  await expect(inputRate).toHaveValue('96000');
  await page.getByRole('button', { name: '開始', exact: true }).click();
  await expect(page.getByRole('button', { name: '停止', exact: true })).toBeVisible();
  expect(state.config.audio_input_wasapi_exclusive).toBe(false);
  expect(state.sessionWrites[1]).toMatchObject({
    audio_input_wasapi_exclusive: false,
    audio_input_device_sample_rate: 96000,
  });
});
