// Speech → English worker. Everything runs inside the browser; models are downloaded once and cached.
//
// Two steps, so problems can be told apart:
//   1. HEARING     – Whisper turns speech into text in the speaker's own script ("what was heard").
//   2. TRANSLATION – NLLB-200 (Meta's 200-language translator) turns that text into English.
// Fast mode skips step 2 and lets Whisper translate directly (lighter, rougher).
// "Best" hearing uses Whisper large-v3-turbo on the graphics chip (WebGPU) – far better for Indian languages.
import { pipeline, env, Tensor } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

env.allowLocalModels = false;
env.useBrowserCache = true;

const TURBO = 'onnx-community/whisper-large-v3-turbo';

// Unicode script ranges → NLLB language codes
const SCRIPTS = [
  ['gurmukhi',   /[਀-੿]/g, 'pan_Guru'],
  ['gujarati',   /[઀-૿]/g, 'guj_Gujr'],
  ['bengali',    /[ঀ-৿]/g, 'ben_Beng'],
  ['devanagari', /[ऀ-ॿ]/g, 'hin_Deva'],
  ['tamil',      /[஀-௿]/g, 'tam_Taml'],
  ['telugu',     /[ఀ-౿]/g, 'tel_Telu'],
  ['kannada',    /[ಀ-೿]/g, 'kan_Knda'],
  ['malayalam',  /[ഀ-ൿ]/g, 'mal_Mlym'],
  ['arabic',     /[؀-ۿ]/g, 'urd_Arab'],
  ['han',        /[㐀-鿿]/g, 'zho_Hans'],
  ['latin',      /[A-Za-z]/g,        'eng_Latn'],
];
// Script each language should be written in (Punjabi is often written by Whisper in Devanagari/Urdu script;
// NLLB still understands those, so they are accepted too).
const EXPECTED = {
  punjabi: ['gurmukhi', 'devanagari', 'arabic'], marathi: ['devanagari'], hindi: ['devanagari'], tamil: ['tamil'],
  telugu: ['telugu'], kannada: ['kannada'], chinese: ['han'], bengali: ['bengali'], gujarati: ['gujarati'],
  malayalam: ['malayalam'], urdu: ['arabic'],
};
const NLLB_CODE = { marathi: 'mar_Deva', hindi: 'hin_Deva', punjabi: 'pan_Guru' };

function dominantScript(text) {
  let best = null, n = 0;
  for (const [name, re, code] of SCRIPTS) {
    const c = (text.match(re) || []).length;
    if (c > n) { n = c; best = { name, code }; }
  }
  return best;
}

// ---------- clean-up of known failure patterns ----------
// Whisper invents these on silence/noise; models sometimes loop ("Bridge Bridge Bridge…").
const HALLUCINATIONS = /^(the end\.?|thank you\.?|thanks for watching!?|you|bye\.?|subtitles? by.*|[\s\p{P}\p{S}]*)$/iu;
function collapseRepeats(text) {
  // Remove back-to-back repeats of the same 1–12 word phrase, keeping one copy.
  let w = text.split(/\s+/).filter(Boolean);
  const norm = (x) => x.toLowerCase().replace(/[^\p{L}\p{N}]/gu, '');
  for (let n = 12; n >= 1; n--) {
    const out = [];
    for (let i = 0; i < w.length;) {
      const a = w.slice(i, i + n).map(norm).join(' ');
      let j = i + n;
      while (n > 0 && j + n <= w.length && w.slice(j, j + n).map(norm).join(' ') === a && a) j += n;
      const copies = (j - i) / n;
      if (n === 1 && copies < 3) { out.push(...w.slice(i, j)); i = j; continue; } // keep "very very"
      out.push(...w.slice(i, i + n));
      i = j;
    }
    w = out;
  }
  return w.join(' ').replace(/[,;]\s*$/, '.');
}
function looksBroken(text) {
  const w = text.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
  return w.length >= 8 && new Set(w).size / w.length < 0.35;                    // mostly the same words
}
function tidy(text) {
  const t = collapseRepeats((text || '').trim());
  return HALLUCINATIONS.test(t) ? '' : t;
}

let asr = null, asrKey = null, asrModel = null, mt = null, mtLoading = null, device = 'wasm', loading = Promise.resolve();

let f16 = false;
async function hasWebGPU() {
  try { const a = navigator.gpu && await navigator.gpu.requestAdapter(); f16 = !!a?.features.has('shader-f16'); return !!a; }
  catch { return false; }
}

function tracker(label) {
  const files = {};
  return (p) => {
    if (p.status === 'progress' && p.total) {
      files[p.file] = [p.loaded, p.total];
      const [l, t] = Object.values(files).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
      self.postMessage({ type: 'progress', label, pct: Math.round((l / t) * 100), mb: Math.round(t / 1e6) });
    }
  };
}

async function load(model, loadId, forceWasm) {
  const gpu = !forceWasm && await hasWebGPU();
  device = gpu ? 'webgpu' : 'wasm';
  const key = model + ':' + device;
  if (!asr || asrKey !== key) {
    if (asr) { try { await asr.dispose(); } catch {} asr = null; }
    const turbo = model === TURBO;
    self.postMessage({ type: 'status', text: `Loading hearing model (${turbo ? 'Best' : model.split('-').pop()})…` });
    const dtype = turbo ? (f16 ? { encoder_model: 'q4f16', decoder_model_merged: 'q4f16' } : { encoder_model: 'q4', decoder_model_merged: 'q4' })
      : gpu ? { encoder_model: 'fp32', decoder_model_merged: 'q4' }
            : { encoder_model: 'q8', decoder_model_merged: 'q8' };
    try {
      asr = await pipeline('automatic-speech-recognition', model, { device, dtype, progress_callback: tracker('Hearing model') });
    } catch (e) {
      if (!(turbo && f16)) throw e;   // some graphics chips mis-handle 16-bit models: retry with the 32-bit version
      asr = await pipeline('automatic-speech-recognition', model, { device, dtype: { encoder_model: 'q4', decoder_model_merged: 'q4' },
                                                                     progress_callback: tracker('Hearing model') });
    }
    asrKey = key; asrModel = model;
  }
  self.postMessage({ type: 'ready', loadId, gpu, device: gpu ? 'GPU' : 'CPU' });
}

// The translator lives in its own worker (own memory space) – see mt-worker.js.
let mtWorker = null, mtSeq = 0;
const mtWaiting = new Map();
function loadMT() {
  if (mt) { self.postMessage({ type: 'mt-ready' }); return; }
  if (mtLoading) return;
  mtWorker ??= new Worker(new URL('./mt-worker.js?v=8', import.meta.url), { type: 'module' });
  mtLoading = new Promise((resolve, reject) => {
    mtWorker.onmessage = ({ data }) => {
      if (data.type === 'progress') self.postMessage(data);
      else if (data.type === 'loaded') { mt = true; mtLoading = null; resolve(); self.postMessage({ type: 'mt-ready' }); }
      else if (data.type === 'done' || data.type === 'fail') {
        const w = mtWaiting.get(data.id); mtWaiting.delete(data.id);
        if (!w) { if (!mt) { mtLoading = null; reject(new Error(data.text)); self.postMessage({ type: 'mt-error', text: data.text }); } return; }
        data.type === 'done' ? w.resolve(data.text) : w.reject(new Error(data.text));
      }
    };
    mtWorker.onerror = (e) => { mtLoading = null; mt = null; self.postMessage({ type: 'mt-error', text: e.message || 'translator stopped' }); };
    mtWorker.postMessage({ type: 'load' });
  }).catch(() => {});
}
function mtTranslate(text, src, max) {
  return new Promise((resolve, reject) => {
    const id = ++mtSeq; mtWaiting.set(id, { resolve, reject });
    mtWorker.postMessage({ type: 'translate', id, text, src, max });
  });
}
async function unloadMT() {
  mtWorker?.terminate(); mtWorker = null; mt = null;   // frees all of the translator's memory
}

async function whisper(audio, language, task) {
  const seconds = audio.length / 16000;
  const opts = {
    task, chunk_length_s: 30, stride_length_s: 5,
    max_new_tokens: Math.min(220, Math.round(12 + seconds * 9)),   // stops runaway loops
    no_repeat_ngram_size: 4,
  };
  if (language && language !== 'auto') opts.language = language;
  return tidy((await asr(audio, opts)).text);
}

// Real language detection, limited to the app's languages.
const DETECT = { pa: 'punjabi', mr: 'marathi', ta: 'tamil', te: 'telugu', kn: 'kannada', zh: 'chinese',
  bn: 'bengali', gu: 'gujarati', ml: 'malayalam', hi: 'hindi', ur: 'urdu', en: 'english' };
async function detectLanguage(audio) {
  const tok = asr.tokenizer.model.tokens_to_ids;
  const { input_features } = await asr.processor(audio.subarray(0, 16000 * 30));
  const sot = tok.get('<|startoftranscript|>');
  const out = await asr.model({ input_features, decoder_input_ids: new Tensor('int64', [BigInt(sot)], [1, 1]) });
  const logits = out.logits.data;
  return Object.entries(DETECT)
    .map(([code, name]) => ({ name, score: logits[tok.get(`<|${code}|>`)] ?? -Infinity }))
    .sort((a, b) => b.score - a.score);
}

async function translateText(text, language, script) {
  let src = script.code;
  if (script.name === 'devanagari' && NLLB_CODE[language]) src = NLLB_CODE[language];
  if (script.name === 'arabic' && language === 'punjabi') src = 'pnb_Arab';
  const words = text.split(/\s+/).length;
  return tidy(await mtTranslate(text, src, Math.min(200, 16 + words * 4)));
}

async function processAudio(req) {
  let { audio, language, mode } = req;
  const turbo = asrModel === TURBO;               // Turbo can't translate by itself: always two-step
  const twoStep = (mode === 'accurate' || turbo) && mt;
  let detected = null, heard = null;

  if (language === 'auto') {
    const ranked = await detectLanguage(audio);
    language = ranked[0].name;
    if (language === 'english') {
      const t = await whisper(audio, 'english', 'transcribe');
      return { english: t, heard: t, via: 'english', detected: 'english' };
    }
    // Close scores (e.g. Tamil/Kannada): confirm by the script of the transcript.
    const close = ranked.filter((c) => c.score > ranked[0].score - 2 && EXPECTED[c.name]).slice(0, 3);
    if (close.length > 1) {
      for (const c of close) {
        const t = await whisper(audio, c.name, 'transcribe');
        if (EXPECTED[c.name].includes(dominantScript(t)?.name)) { language = c.name; heard = t; break; }
      }
    }
    detected = language;
  }

  if (!twoStep) {
    if (turbo) { // translator not ready yet: show what was heard; English follows once it's loaded
      heard ??= await whisper(audio, language, 'transcribe');
      return { english: '', heard, via: 'waiting', detected };
    }
    const english = await whisper(audio, language, 'translate');
    heard ??= req.showHeard ? await whisper(audio, language, 'transcribe') : '';
    return { english: looksBroken(english) ? '' : english, heard, via: 'fast', detected };
  }

  heard ??= await whisper(audio, language, 'transcribe');
  if (!heard) return { english: '', heard: '', via: 'nothing', detected };
  const script = dominantScript(heard);
  const ok = script && EXPECTED[language]?.includes(script.name);
  if (!ok) {
    // Hearing model wrote it in the wrong script (e.g. Marathi in English letters) – the translator can't use that.
    return { english: '', heard, via: 'unclear', detected };
  }
  const english = await translateText(heard, language, script);
  return { english: looksBroken(english) ? '' : english, heard, via: 'accurate', detected };
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') {
      await (loading = load(data.model, data.loadId, data.forceWasm));
    } else if (data.type === 'loadMT') {
      loadMT();
    } else if (data.type === 'unloadMT') {
      if (!mtLoading) await unloadMT();
    } else if (data.type === 'process') {
      await loading.catch(() => {});
      const t0 = performance.now();
      const r = await processAudio(data);
      self.postMessage({ type: 'result', id: data.id, ...r, ms: Math.round(performance.now() - t0) });
    }
  } catch (e) {
    const text = String((e && e.message) || e);
    const fatal = /^\d+$/.test(text.trim()) || /memory|allocation|abort/i.test(text);
    self.postMessage({ type: 'error', text, fatal, id: data.id });
  }
};
