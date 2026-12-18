<script lang="ts">
  import DeviceField from './DeviceField.svelte';
  import CheckField from './CheckField.svelte';
  import PendingIndicator from './PendingIndicator.svelte';
  import OutputSampleRate from './OutputSampleRate.svelte';
  import { useCatalog } from '../lib/catalog.svelte';
  import { useUi } from '../lib/ui.svelte';
  import { useSession } from '../lib/session.svelte';
  import { loadAudioInputFormats, type AudioInputFormat } from '../lib/api';
  const ui = useUi();
  const session = useSession();
  const catalog = useCatalog();
  const settings = $derived(session.settings);
  let deviceError = $state(false);
  let showLegacy = $state(false);
  let advancedOpened = $state(false);
  let inputFormats = $state<AudioInputFormat[] | null>(null);
  let formatError = $state(false);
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
  const inputChannel = $derived(settings?.inputDeviceChannel ?? 1);
  const inputRate = $derived(settings?.inputDeviceRate ?? -1);
  const inputDevice = $derived(devices?.input.find(device => device.id === settings?.inputDevice));
  const inputExclusive = $derived(settings?.inputDeviceExclusive ?? false);
  const savedInputRate = $derived(catalog.settings?.inputDevice === inputDevice?.id ? catalog.settings?.inputDeviceRate ?? -1 : -1);
  const inputMode = $derived(settings?.inputMode);
  const canProbeFormats = $derived(session.active === false && !session.starting);
  const maxInputChannels = $derived(inputRate === -1 ? inputFormats?.[0]?.channels ?? 0
    : inputFormats?.find(format => format.sampleRate === inputRate)?.channels ?? 0);
  const inputRates = $derived(inputFormats?.map(format => format.sampleRate).sort((a, b) => a - b) ?? []);
  const hasAdvancedSettings = $derived(inputChannel > 1 || serverFields.some(({ key }) =>
    settings?.[`${key}Exclusive`] || (settings?.[`${key}Rate`] ?? -1) > 0));
  const showAdvanced = $derived(advancedOpened || hasAdvancedSettings);

  $effect(() => {
    if (inputMode === 'server' && hasAdvancedSettings) advancedOpened = true;
  });

  $effect(() => {
    const device = inputDevice;
    const exclusive = inputExclusive;
    const savedRate = savedInputRate;
    if (!canProbeFormats) return;
    inputFormats = null;
    formatError = false;
    if (!showAdvanced || inputMode !== 'server' || !device
      || session.devicesNeedingSelection.includes('inputDevice')) return;
    const controller = new AbortController();
    void loadAudioInputFormats(device.id, exclusive, savedRate, controller.signal).then(
      formats => { if (!controller.signal.aborted) inputFormats = formats; },
      () => { if (!controller.signal.aborted) formatError = true; },
    );
    return () => controller.abort();
  });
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
      <option value="" disabled={session.clientAudio.monitorId === 'default'}>{ui.t('forge.browser_default')}</option>
      {#each session.clientAudio.outputs as device (device.deviceId)}
        <option value={device.deviceId} disabled={device.deviceId === session.clientAudio.monitorId}>{device.label || ui.t('forge.browser_device')}</option>
      {/each}
    </select>
  </label>
  <label class="select-field"><span>{ui.t('common.settings_dialog.monitor_device')}</span>
    <select bind:value={session.clientAudio.monitorId} disabled={!session.canConfigure || !session.clientAudio.canSelectOutput}>
      <option value="">{ui.t('common.settings_dialog.unselected')}</option>
      {#each session.clientAudio.outputs as device (device.deviceId)}
        <option value={device.deviceId} disabled={device.deviceId === session.clientAudio.outputId || (session.clientAudio.outputId === '' && device.deviceId === 'default')}>{device.label || ui.t('forge.browser_device')}</option>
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
    {@const rateName = `${ui.t(`forge.${rateLabel}`)} (Hz)`}
    {@const needsSelection = session.devicesNeedingSelection.includes(key)}
    <div class="server-device-row" class:with-rate={showAdvanced} class:with-channel={showAdvanced && key === 'inputDevice'}>
      <DeviceField label={ui.t(`common.settings_dialog.${label}`)} {id} {direction}
        unavailableId={otherOutput && !session.devicesNeedingSelection.includes(otherOutput) ? settings?.[otherOutput] : undefined}
        exclusive={settings?.[`${key}Exclusive`] ?? false} showExclusive={showAdvanced}
        disabled={!canEditServerDevices} pending={!session.error && session.draft[key] !== undefined}
        wasapiOnly={!!windowsDevices && !showLegacy} {needsSelection}
        onchange={(value, exclusive) => session.selectDevice(key, value, exclusive)} />
      {#if showAdvanced && key === 'inputDevice'}
        <label class="select-field">
          <span>{ui.t('forge.input_device_channel')}</span>
          <select value={inputChannel <= maxInputChannels || session.active ? String(inputChannel) : ''}
            disabled={!canEditServerDevices || needsSelection || maxInputChannels === 0}
            onchange={event => session.setInputDeviceChannel(Number(event.currentTarget.value))}>
            <option value="" disabled hidden>—</option>
            {#if session.active && inputChannel > maxInputChannels}
              <option value={String(inputChannel)}>{inputChannel}</option>
            {/if}
            {#each { length: maxInputChannels } as _, index (index)}
              <option value={String(index + 1)}>{index + 1}</option>
            {/each}
          </select>
        </label>
      {/if}
      {#if showAdvanced && key === 'inputDevice'}<label class="select-field">
        <span>{ui.t('forge.sample_rate')} (Hz)</span>
          <select aria-label={rateName} value={String(inputRate)}
            disabled={!canEditServerDevices || needsSelection || !inputFormats?.length}
            onchange={event => {
              const rate = Number(event.currentTarget.value);
              const format = rate === -1 ? inputFormats?.[0] : inputFormats?.find(format => format.sampleRate === rate);
              if (format) session.setDeviceSampleRate(key, rate, format.channels);
            }}>
            <option value="-1">{ui.t('forge.sample_rate_auto')}</option>
            {#if inputRate > 0 && !inputRates.includes(inputRate)}
              <option value={String(inputRate)} disabled>{inputRate}</option>
            {/if}
            {#each inputRates as candidate (candidate)}
              <option value={String(candidate)}>{candidate}</option>
            {/each}
          </select>
      </label>
      {:else if showAdvanced}
        <OutputSampleRate ariaLabel={rateName}
          device={needsSelection ? undefined : devices?.output.find(device => device.id === id)}
          exclusive={settings?.[`${key}Exclusive`] ?? false}
          savedRate={catalog.settings?.[key] === id ? catalog.settings?.[`${key}Rate`] ?? -1 : -1}
          rate={rate ?? -1} canProbe={canProbeFormats} disabled={!canEditServerDevices || needsSelection}
          onchange={value => session.setDeviceSampleRate(key, value)} />
      {/if}
    </div>
  {/each}
  {#if showAdvanced && (formatError || inputFormats?.length === 0)}
    <p class="muted" role="alert">{ui.t('forge.input_formats_unavailable')}</p>
  {/if}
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
  .server-device-row {
    --device-column-gap: 10px;
    --rate-column-width: calc((100% - var(--device-column-gap)) / 3);
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: var(--device-column-gap);
    align-items: end;
  }
  .server-device-row.with-rate { grid-template-columns: minmax(0, 1fr) var(--rate-column-width); }
  .server-device-row.with-channel { grid-template-columns: minmax(0, 1fr) auto var(--rate-column-width); }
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
