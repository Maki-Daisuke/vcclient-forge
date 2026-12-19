<script lang="ts">
  import placeholderUrl from '../assets/human.png';
  let { src, alt = '' }: { src: string | readonly string[] | null; alt?: string } = $props();
  let failure = $state<{ src: string | readonly string[] | null; count: number } | null>(null);
  const urls = $derived(typeof src === 'string' ? (src ? [src] : []) : (src ?? []).filter(Boolean));
  const failedCount = $derived(failure?.src === src ? failure.count : 0);
  const currentSrc = $derived(urls[failedCount] ?? null);
</script>

<img src={currentSrc ?? placeholderUrl} {alt} draggable="false" onerror={() => { if (currentSrc) failure = { src, count: failedCount + 1 }; }} />
