<script lang="ts">
  import RangeField from './RangeField.svelte';
  import PendingIndicator from './PendingIndicator.svelte';
  import { useUi } from '../lib/ui.svelte';
  import { useSession } from '../lib/session.svelte';
  import type { PitchEstimator } from '../lib/settings';
  const PITCH_ESTIMATOR_LABELS: Record<PitchEstimator, string> = {
    rmvpe: 'RMVPE',
    fcpe: 'FCPE',
    astraf0: 'AstraF0',
  };
  const PITCH_ESTIMATORS: readonly PitchEstimator[] = ['rmvpe', 'fcpe', 'astraf0'];
  const ui = useUi();
  const session = useSession();
  const modelSettings = $derived(session.modelSettings);
  const boostMode = $derived(modelSettings?.boostMode === true);
  const indexLocked = $derived(session.indexRatioLockedInBoost);
  const indexDisabledReason = $derived(session.boostIndexDisabledReason);
  const indexReason = $derived(
    modelSettings && !modelSettings.hasIndex
      ? 'forge.index_unavailable'
      : modelSettings && indexLocked
        ? indexDisabledReason === 'too_large'
          ? 'forge.index_boost_too_large'
          : indexDisabledReason === 'unsupported'
            ? 'forge.index_boost_unsupported'
            : 'forge.index_boost_zero_locked'
        : null,
  );
  const showIndexNotice = $derived(
    session.active === true && (indexDisabledReason === 'too_large' || indexDisabledReason === 'unsupported'),
  );
  const formantLocked = $derived(boostMode && (session.active === true || session.starting));
  const formantReason = $derived(modelSettings && !modelSettings.supportsPitch ? 'forge.formant_unavailable'
    : modelSettings && formantLocked ? 'forge.formant_boost_locked' : null);
  const estimatorDisabled = $derived(!session.canConfigure || !session.settings?.inputMode || !modelSettings?.supportsPitch || !modelSettings?.pitchEstimator);
  const estimatorReason = $derived(modelSettings && !modelSettings.supportsPitch ? 'forge.pitch_unavailable'
    : session.active === true ? 'forge.pitch_estimator_stopped' : 'forge.pitch_estimator_unavailable');
</script>

<section class="voice-settings" aria-label={ui.t('common.controls.voice_control')}>
  <div class="field-grid">
    <!-- svelte-ignore a11y_no_noninteractive_tabindex: The disabled group must be focusable to expose its tooltip. -->
    <div class="estimator-wrapper start-button-wrapper" role="group" aria-label={ui.t('common.voice_controls.pitch_estimator')}
      tabindex={estimatorDisabled ? 0 : undefined} aria-describedby={estimatorDisabled ? 'pitch-estimator-reason' : undefined}>
      <fieldset class="radio-field estimator-field" disabled={estimatorDisabled}>
        <legend class="visually-hidden">{ui.t('common.voice_controls.pitch_estimator')}</legend>
        <h3>{ui.t('common.voice_controls.pitch_estimator')} {#if !session.error && session.modelDraft?.edits.pitchEstimator !== undefined}<PendingIndicator />{/if}</h3>
        <div class="estimator-options">
          {#each PITCH_ESTIMATORS as estimator}
            <label><input type="radio" name="pitch-estimator" value={estimator} checked={modelSettings?.pitchEstimator === estimator}
              onchange={() => session.setPitchEstimator(estimator)} />{PITCH_ESTIMATOR_LABELS[estimator]}</label>
          {/each}
          {#if !modelSettings?.pitchEstimator}<span class="muted">—</span>{/if}
        </div>
      </fieldset>
      {#if estimatorDisabled}<span id="pitch-estimator-reason" class="start-tooltip" role="tooltip">{ui.t(estimatorReason)}</span>{/if}
    </div>
    <!-- svelte-ignore a11y_no_noninteractive_tabindex: The disabled group must be focusable to expose its tooltip. -->
    <div class="model-range-wrapper start-button-wrapper" role={indexReason ? 'group' : undefined}
      aria-label={indexReason ? ui.t('forge.index_rate') : undefined}
      tabindex={indexReason ? 0 : undefined}
      aria-describedby={indexReason ? 'index-rate-reason' : undefined}>
      <RangeField label={ui.t('forge.index_rate')} heading value={modelSettings?.indexRatio == null ? null : Math.round(modelSettings.indexRatio * 100)} max={100} step={1} unit="%"
        disabled={!session.canAdjustModel || !modelSettings?.hasIndex || indexLocked}
        onchange={value => session.setModelValue('indexRatio', value / 100)} oncommit={() => session.flush()} />
      {#if indexReason}<span id="index-rate-reason" class="start-tooltip" role="tooltip">{ui.t(indexReason)}</span>{/if}
      {#if showIndexNotice && indexReason}<p class="boost-index-notice muted" role="status">{ui.t(indexReason)}</p>{/if}
    </div>
    <!-- svelte-ignore a11y_no_noninteractive_tabindex: The disabled group must be focusable to expose its tooltip. -->
    <div class="model-range-wrapper start-button-wrapper" role={modelSettings && !modelSettings.supportsPitch ? 'group' : undefined}
      aria-label={modelSettings && !modelSettings.supportsPitch ? ui.t('common.controls.pitch_adjust') : undefined}
      tabindex={modelSettings && !modelSettings.supportsPitch ? 0 : undefined}
      aria-describedby={modelSettings && !modelSettings.supportsPitch ? 'pitch-adjust-reason' : undefined}>
      <RangeField label={ui.t('common.controls.pitch_adjust')} heading value={modelSettings?.pitch ?? null} min={-24} max={24} step={1}
        disabled={!session.canAdjustModel || !modelSettings?.supportsPitch}
        onchange={value => session.setModelValue('pitch', value)} oncommit={() => session.flush()} />
      {#if modelSettings && !modelSettings.supportsPitch}<span id="pitch-adjust-reason" class="start-tooltip" role="tooltip">{ui.t('forge.pitch_unavailable')}</span>{/if}
    </div>
    <!-- svelte-ignore a11y_no_noninteractive_tabindex: The disabled group must be focusable to expose its tooltip. -->
    <div class="model-range-wrapper start-button-wrapper" role={formantReason ? 'group' : undefined}
      aria-label={formantReason ? ui.t('forge.formant_shift') : undefined}
      tabindex={formantReason ? 0 : undefined}
      aria-describedby={formantReason ? 'formant-shift-reason' : undefined}>
      <RangeField label={ui.t('forge.formant_shift')} heading value={modelSettings?.formantShift ?? null} min={-3} max={3} step={0.1}
        disabled={!session.canAdjustModel || !modelSettings?.supportsPitch || formantLocked}
        onchange={value => session.setModelValue('formantShift', value)} oncommit={() => session.flush()} />
      {#if formantReason}<span id="formant-shift-reason" class="start-tooltip" role="tooltip">{ui.t(formantReason)}</span>{/if}
    </div>
  </div>
</section>
<style>
  .estimator-wrapper, .model-range-wrapper { display: block; min-width: 0; }
  .estimator-field { flex-direction: column; align-items: flex-start; gap: 6px; padding: 7px 0; }
  .estimator-options { display: flex; flex-wrap: wrap; align-items: center; gap: 16px; min-height: 20px; }
  .estimator-wrapper:focus-visible, .model-range-wrapper:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .boost-index-notice { margin: 4px 0 0; font-size: 0.78rem; line-height: 1.35; }
</style>
