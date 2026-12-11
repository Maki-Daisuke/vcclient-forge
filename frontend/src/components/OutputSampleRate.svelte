<script lang="ts">
  import { loadAudioOutputRates } from '../lib/api';
  import type { AudioDevice } from '../lib/audio-devices';
  import { useUi } from '../lib/ui.svelte';

  let { ariaLabel, device, exclusive, savedRate, rate, canProbe, disabled, onchange }: {
    ariaLabel: string;
    device: AudioDevice | undefined;
    exclusive: boolean;
    savedRate: number;
    rate: number;
    canProbe: boolean;
    disabled: boolean;
    onchange: (rate: number) => void;
  } = $props();

  const ui = useUi();
  let rates = $state<number[]>([]);
  let unavailable = $state(false);

  $effect(() => {
    if (!canProbe) return;
    rates = [];
    unavailable = false;
    if (!device) return;
    const request = new AbortController();
    void loadAudioOutputRates(device.id, exclusive, savedRate, request.signal).then(
      result => {
        if (request.signal.aborted) return;
        rates = result;
        unavailable = !result.length;
      },
      () => { if (!request.signal.aborted) unavailable = true; },
    );
    return () => request.abort();
  });
</script>

<label class="select-field">
  <span>{ui.t('forge.sample_rate')} (Hz)</span>
  <select aria-label={ariaLabel} value={String(rate)} disabled={disabled || !rates.length}
    onchange={event => onchange(Number(event.currentTarget.value))}>
    <option value="-1">{ui.t('forge.sample_rate_auto')}</option>
    {#if rate > 0 && !rates.includes(rate)}
      <option value={String(rate)} disabled>{rate}</option>
    {/if}
    {#each rates as candidate (candidate)}
      <option value={String(candidate)}>{candidate}</option>
    {/each}
  </select>
  {#if unavailable}<small class="muted" role="alert">{ui.t('forge.output_rates_unavailable')}</small>{/if}
</label>
