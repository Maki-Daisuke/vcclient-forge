<script lang="ts">
  import DeviceField from './DeviceField.svelte';
  import CheckField from './CheckField.svelte';
  import PendingIndicator from './PendingIndicator.svelte';
  import { useCatalog } from '../lib/catalog.svelte';
  import { useUi } from '../lib/ui.svelte';
  import { useSession } from '../lib/session.svelte';
  const ui = useUi();
  const session = useSession();
  const catalog = useCatalog();
  const settings = $derived(session.settings);
  let deviceError = $state(false);
  let showLegacy = $state(false);
  let advancedOpened = $state(false);
  const devices = $derived(catalog.deviceState.status === 'ready' ? catalog.deviceState.devices : null);
  const windowsDevices = $derived(devices &&
    [...devices.input, ...devices.output]
      .some(device => /^windows\b/i.test(device.host) || /^mme$/i.test(device.host) || /wasapi/i.test(device.host)));
  const canEditServerDevices = $derived(session.canConfigure && settings?.inputMode === 'server');
  const serverFields = [
    { key: 'inputDevice', direction: 'input', label: 'input_device', rateLabel: 'input_device_rate', otherOutput: undefined },
    { key: 'outputDevice', direction: 'output', label: 'output_device', rateLabel: 'output_device_rate', otherOutput: 'monitorDevice' },
    { key: 'monitorDevice', direction: 'output', label: 'monitor_device', rateLabel: 'monitor_device_rate', otherOutput: 'outputDevice' },
  ] as const;
  const showAdvanced = $derived(advancedOpened || serverFields.some(({ key }) =>
    settings?.[`${key}Exclusive`] || (settings?.[`${key}Rate`] ?? -1) > 0));
</script>

<fieldset class="mode-field" aria-label={ui.t('forge.mode')} disabled={!session.canConfigure || !settings?.inputMode}>
  <div class="segmented-control">
    <label><input type="radio" name="input-mode" value="server" checked={settings?.inputMode === 'server'}
      onchange={() => session.useServerMode()} /><span>{ui.t('common.controls.server_mode')} {#if !session.error && session.draft.inputMode === 'server'}<PendingIndicator />{/if}</span></label>
    <label><input type="radio" name="input-mode" value="client" checked={settings?.inputMode === 'client'} onchange={() => session.useClientMode()} /><span>{ui.t('common.settings_dialog.client_mode')} {#if !session.error && session.draft.inputMode === 'client'}<PendingIndicator />{/if}</span></label>
  </div>
  {#if !settings?.inputMode}<span class="muted">—</span>{/if}
</fieldset>
{#if settings?.inputMode === 'client'}
<section class="settings-section audio-device-section">
  <label class="select-field"><span>{ui.t('common.settings_dialog.input_device')}</span>
    <select bind:value={session.clientAudio.inputId} disabled={!session.canConfigure}>
      <option value="">{ui.t('forge.browser_default')}</option>
      {#each session.clientAudio.inputs as device (device.deviceId)}
        <option value={device.deviceId}>{device.label || ui.t('forge.browser_device')}</option>
      {/each}
    </select>
  </label>
  <label class="select-field"><span>{ui.t('common.settings_dialog.output_device')}</span>
    <select bind:value={session.clientAudio.outputId} disabled={!session.canConfigure || !session.clientAudio.canSelectOutput}>
      <option value="">{ui.t('forge.browser_default')}</option>
      {#each session.clientAudio.outputs as device (device.deviceId)}
        <option value={device.deviceId}>{device.label || ui.t('forge.browser_device')}</option>
      {/each}
    </select>
  </label>
  <div class="device-actions">
    <button class="button small" disabled={!session.canConfigure} onclick={async () => {
      deviceError = false;
      try { await session.clientAudio.requestDevices(); } catch { deviceError = true; }
    }}>{ui.t('forge.devices_rescan')}</button>
  </div>
  {#if deviceError}<p role="alert">{ui.t('forge.browser_devices_error')}</p>{/if}
  {#if !session.clientAudio.canSelectOutput}<p class="muted">{ui.t('forge.browser_output_default')}</p>{/if}
</section>
{:else}
<section class="settings-section audio-device-section">
  {#each serverFields as { key, direction, label, rateLabel, otherOutput } (key)}
    {@const id = settings?.[key]}
    {@const rate = settings?.[`${key}Rate`]}
    {@const needsSelection = session.devicesNeedingSelection.includes(key)}
    <div class="server-device-row" class:with-rate={showAdvanced}>
      <DeviceField label={ui.t(`common.settings_dialog.${label}`)} {id} {direction}
        unavailableId={otherOutput && !session.devicesNeedingSelection.includes(otherOutput) ? settings?.[otherOutput] : undefined}
        exclusive={settings?.[`${key}Exclusive`] ?? false} showExclusive={showAdvanced}
        disabled={!canEditServerDevices} pending={!session.error && session.draft[key] !== undefined}
        wasapiOnly={!!windowsDevices && !showLegacy} {needsSelection}
        onchange={(value, exclusive) => session.selectDevice(key, value, exclusive)} />
      {#if showAdvanced}<label class="select-field">
        <span>{ui.t(`forge.${rateLabel}`)} (Hz)</span>
        <input type="number" min="0" step="1" placeholder={ui.t('forge.sample_rate_auto')}
          value={rate != null && rate > 0 ? rate : ''}
          disabled={!canEditServerDevices || needsSelection || !devices?.[direction].some(device => device.id === id)}
          onchange={event => {
            const input = event.currentTarget;
            const auto = input.value === '' || input.valueAsNumber === 0;
            if (input.validity.valid && (auto || Number.isSafeInteger(input.valueAsNumber))) {
              if (auto) input.value = '';
              session.setDeviceSampleRate(key, auto ? -1 : input.valueAsNumber);
            } else {
              input.value = rate != null && rate > 0 ? String(rate) : '';
            }
          }} />
      </label>{/if}
    </div>
  {/each}
  <div class="device-actions">
    <label class="advanced-switch">
      <input type="checkbox" role="switch" checked={showAdvanced} disabled={!canEditServerDevices}
        onchange={event => {
          advancedOpened = event.currentTarget.checked;
          if (!advancedOpened) {
            showLegacy = false;
            session.resetAdvancedAudioSettings();
          }
        }} />
      <span>{ui.t('common.advanced_area.advanced_settings')}</span>
    </label>
    {#if showAdvanced && windowsDevices}<CheckField label={ui.t('forge.show_legacy_devices')} checked={showLegacy} disabled={false} onchange={value => showLegacy = value} />{/if}
    <button class="button small" disabled={!session.canConfigure} onclick={() => session.rescanAudioDevices()}>{ui.t(session.deviceRescanning ? 'forge.devices_rescanning' : 'forge.devices_rescan')}</button>
  </div>
  {#if session.deviceRescanError}<p class="muted" role="alert">{ui.t('forge.devices_rescan_error')}</p>{/if}
</section>
{/if}
<style>
  .mode-field { border: 0; padding: 8px 0; margin: 0; min-width: 0; }
  .segmented-control { display: flex; width: 100%; padding: 4px; border-radius: 7px; background: var(--surface-soft); }
  .segmented-control label { position: relative; flex: 1 1 0; min-width: 0; }
  .segmented-control input { position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
  .segmented-control span { display: block; padding: 10px 12px; border-radius: 5px; color: var(--text); font-size: .9rem; font-weight: 600; text-align: center; overflow-wrap: anywhere; cursor: pointer; }
  .segmented-control input:checked + span { background: var(--segment-selected); color: var(--segment-selected-text); }
  .segmented-control input:disabled + span { color: var(--disabled); cursor: not-allowed; }
  .segmented-control input:checked:disabled + span { background: var(--segment-selected); color: var(--segment-selected-text); }
  .segmented-control input:focus-visible + span { outline: 3px solid var(--accent); outline-offset: 2px; }
  .device-actions { display: flex; flex-wrap: wrap; justify-content: flex-end; align-items: center; gap: 10px; }
  .device-actions :global(.check-field) { margin-block: 0; }
  .audio-device-section { padding-bottom: 0; margin-bottom: 0; }
  .server-device-row { display: grid; grid-template-columns: minmax(0, 1fr); gap: 10px; align-items: end; }
  .server-device-row.with-rate { grid-template-columns: minmax(0, 2fr) minmax(0, 1fr); }
  .server-device-row input { width: 100%; min-width: 0; }
  .advanced-switch { display: inline-flex; align-items: center; gap: 8px; margin-inline-end: auto; font-size: .875rem; }
  .advanced-switch input {
    appearance: none;
    display: grid;
    align-items: center;
    flex: none;
    width: 34px;
    height: 20px;
    margin: 0;
    padding: 2px;
    border: 1px solid var(--muted);
    border-radius: 999px;
    background: var(--surface-soft);
    cursor: pointer;
  }
  .advanced-switch input::after {
    content: '';
    width: 14px;
    height: 14px;
    border-radius: 50%;
    background: var(--muted);
  }
  .advanced-switch input:checked { background: var(--accent); border-color: var(--accent); }
  .advanced-switch input:checked::after { justify-self: end; background: var(--surface); }
  .advanced-switch input:disabled, .advanced-switch input:disabled + span { opacity: .65; cursor: not-allowed; }
</style>
