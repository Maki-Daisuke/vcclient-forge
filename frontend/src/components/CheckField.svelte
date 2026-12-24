<script lang="ts">
  let { label, ariaLabel, checked = null, mixed = false, disabled = true, tooltip, onchange }: { label: string; ariaLabel?: string; checked?: boolean | null; mixed?: boolean; disabled?: boolean; tooltip?: string; onchange?: (value: boolean) => void } = $props();
  const tooltipId = $props.id();
</script>

{#snippet field()}
  <label class="check-field"><input type="checkbox" aria-label={ariaLabel} disabled={disabled || checked === null} checked={checked === true} indeterminate={checked === null || mixed} onchange={event => onchange?.(event.currentTarget.checked)} /><span>{label}</span></label>
{/snippet}
{#if tooltip}
  <!-- svelte-ignore a11y_no_noninteractive_tabindex: The disabled control's explanation must be keyboard accessible. -->
  <span class="start-button-wrapper" role="group" aria-label={ariaLabel ?? label} aria-describedby={tooltipId} tabindex={disabled || checked === null ? 0 : undefined}>
    {@render field()}
    <span id={tooltipId} class="start-tooltip" role="tooltip">{tooltip}</span>
  </span>
{:else}
  {@render field()}
{/if}
