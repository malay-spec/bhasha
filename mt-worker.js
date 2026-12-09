// Translator worker (NLLB-200). Runs separately from the hearing model so each gets its own memory space;
// browsers limit one engine instance to 4 GB, and both models together can exceed that.
import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
env.allowLocalModels = false;
env.useBrowserCache = true;

let mt = null;
function tracker() {
  const files = {};
  return (p) => {
    if (p.status === 'progress' && p.total) {
      files[p.file] = [p.loaded, p.total];
      const [l, t] = Object.values(files).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
      self.postMessage({ type: 'progress', label: 'Translator', pct: Math.round((l / t) * 100), mb: Math.round(t / 1e6) });
    }
  };
}
self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') {
      mt ??= await pipeline('translation', 'Xenova/nllb-200-distilled-600M', { device: 'wasm', dtype: 'q8', progress_callback: tracker() });
      self.postMessage({ type: 'loaded' });
    } else if (data.type === 'translate') {
      const out = await mt(data.text, { src_lang: data.src, tgt_lang: 'eng_Latn', no_repeat_ngram_size: 3, max_new_tokens: data.max });
      self.postMessage({ type: 'done', id: data.id, text: out[0]?.translation_text || '' });
    } else if (data.type === 'dispose') {
      try { await mt?.dispose(); } catch {} mt = null;
    }
  } catch (e) {
    self.postMessage({ type: 'fail', id: data.id, text: String((e && e.message) || e) });
  }
};
