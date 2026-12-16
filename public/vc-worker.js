// Dedicated Web Worker: runs all ONNX inference + heavy DSP off the main UI thread
// so the page never freezes during model loading or voice conversion.

import {
  OV2_SR,
  SPEC_CHANNELS,
  SR_16K,
  analyzeSentenceDelivery,
  analyzeSpeechProsody,
  applyNoiseGate,
  applyPitchShift,
  computeFacodecProsodyMel,
  computeLinearSpec,
  conditionSpeechAudio,
  extractLogF0,
  knnMatchFeatures,
  measureRealSilenceSec,
  peakNormalize,
  splitSpeechByPauses,
} from './audio-dsp.js';

// Load onnxruntime-web as an ES module inside the worker
import * as ort from '/ort/ort.min.mjs';

ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = Math.min(4, self.navigator?.hardwareConcurrency || 2);

const HF_BASE = 'https://huggingface.co/OpenVoiceOS-Model-Exports';
const HF_MODEL_URLS = {
  'tone_ref_encoder_q8.onnx': `${HF_BASE}/openvoice-v2/resolve/main/tone_ref_encoder_q8.onnx`,
  'tone_converter_q8.onnx': `${HF_BASE}/openvoice-v2/resolve/main/tone_converter_q8.onnx`,
  'facodec_encoder_q8.onnx': `${HF_BASE}/facodec/resolve/main/facodec_encoder_q8.onnx`,
  'facodec_timbre_q8.onnx': `${HF_BASE}/facodec/resolve/main/facodec_timbre_q8.onnx`,
  'facodec_quantize_q8.onnx': `${HF_BASE}/facodec/resolve/main/facodec_quantize_q8.onnx`,
  'facodec_decoder_q8.onnx': `${HF_BASE}/facodec/resolve/main/facodec_decoder_q8.onnx`,
  'wavlm_layer6_q8.onnx': `${HF_BASE}/knn-vc/resolve/main/wavlm_layer6_q8.onnx`,
  'hifigan_knnvc_q8.onnx': `${HF_BASE}/knn-vc/resolve/main/hifigan_knnvc_q8.onnx`,
  'cpc_encoder_q8.onnx': `${HF_BASE}/triaan-vc/resolve/main/cpc_encoder_q8.onnx`,
  'triaan_vc_q8.onnx': `${HF_BASE}/triaan-vc/resolve/main/triaan_vc_q8.onnx`,
  'pwg_vocoder_q8.onnx': `${HF_BASE}/triaan-vc/resolve/main/pwg_vocoder_q8.onnx`,
};

const MODEL_CACHE_NAME = 'voice-anonymizer-models-v1';
const isLocalHost =
  self.location.hostname === '127.0.0.1' || self.location.hostname === 'localhost';

const sessionCache = new Map();
const refFeatureCache = new Map();
let triaanMelStats = null;
let transformersModule = null;
let whisperPipeline = null;
let whisperLoadPromise = null;
let whisperDeviceUsed = 'wasm';
let kokoroInstance = null;
let kokoroLoadPromise = null;
let kokoroDeviceUsed = 'wasm';
const ttsPipelineCache = new Map();

const STT_TTS_LANG_MAP = {
  'en-US': { whisperLang: 'english', useKokoro: true, defaultVoice: 'af_heart' },
  'ur-PK': { whisperLang: 'hindi', useKokoro: true, defaultVoice: 'hf_alpha' },
  'hi-IN': { whisperLang: 'hindi', useKokoro: true, defaultVoice: 'hf_alpha' },
  'es-ES': { whisperLang: 'spanish', useKokoro: true, defaultVoice: 'ef_dora' },
  'fr-FR': { whisperLang: 'french', useKokoro: true, defaultVoice: 'ff_siwis' },
  'ar-SA': { whisperLang: 'arabic', useKokoro: false, ttsModel: 'Xenova/mms-tts-ara' },
};

async function detectDevice() {
  try {
    if (self.navigator?.gpu) {
      const adapter = await self.navigator.gpu.requestAdapter();
      if (adapter) return 'webgpu';
    }
  } catch {}
  return 'wasm';
}

async function getTransformers() {
  if (transformersModule) return transformersModule;
  transformersModule = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.4.2');
  transformersModule.env.allowLocalModels = false;
  if (transformersModule.env.backends?.onnx) {
    transformersModule.env.backends.onnx.logLevel = 'error';
  }
  return transformersModule;
}

async function getWhisper(silent = false) {
  if (whisperPipeline) return whisperPipeline;
  if (whisperLoadPromise) return whisperLoadPromise;

  whisperLoadPromise = (async () => {
    const { pipeline } = await getTransformers();
    const device = await detectDevice();
    if (!silent) {
      postStatus(`Loading Whisper Base STT (${device.toUpperCase()}, cached once)...`);
    }
    if (device === 'webgpu') {
      try {
        whisperPipeline = await pipeline(
          'automatic-speech-recognition',
          'onnx-community/whisper-base',
          {
            dtype: {
              encoder_model: 'fp32',
              decoder_model_merged: 'q4',
            },
            device: 'webgpu',
          },
        );
        whisperDeviceUsed = 'webgpu';
        return whisperPipeline;
      } catch {
        // Fallback cleanly to WASM if WebGPU shader/memory fails
      }
    }
    whisperPipeline = await pipeline(
      'automatic-speech-recognition',
      'onnx-community/whisper-base',
      {
        dtype: {
          encoder_model: 'fp32',
          decoder_model_merged: 'q8',
        },
        device: 'wasm',
      },
    );
    whisperDeviceUsed = 'wasm';
    return whisperPipeline;
  })().catch((err) => {
    whisperLoadPromise = null;
    throw err;
  });

  return whisperLoadPromise;
}

async function getKokoro(silent = false) {
  if (kokoroInstance) return kokoroInstance;
  if (kokoroLoadPromise) return kokoroLoadPromise;

  kokoroLoadPromise = (async () => {
    const device = await detectDevice();
    if (!silent) {
      postStatus(`Loading Kokoro-82M human-like TTS (${device.toUpperCase()}, cached once)...`);
    }
    const { KokoroTTS } = await import('https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/+esm');
    try {
      kokoroInstance = await KokoroTTS.from_pretrained('onnx-community/Kokoro-82M-v1.0-ONNX', {
        dtype: device === 'webgpu' ? 'fp32' : 'q8',
        device,
      });
      kokoroDeviceUsed = device;
    } catch {
      kokoroInstance = await KokoroTTS.from_pretrained('onnx-community/Kokoro-82M-v1.0-ONNX', {
        dtype: 'q8',
        device: 'wasm',
      });
      kokoroDeviceUsed = 'wasm';
    }
    return kokoroInstance;
  })().catch((err) => {
    kokoroLoadPromise = null;
    throw err;
  });

  return kokoroLoadPromise;
}

function normalizeForDedupe(str) {
  return str
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function stripNonSpeechTags(str) {
  return str
    // Remove Whisper sound-effect / stage-direction tags: *sigh*, [Music], (groans), <...>
    .replace(/\*[^*]{1,40}\*/g, ' ')
    .replace(/\[[^\]]{1,40}\]/g, ' ')
    .replace(/\([^)]{1,40}\)/g, ' ')
    .replace(/<[^>]{1,40}>/g, ' ')
    // Remove musical symbols and stray markdown/punctuation symbols TTS would read aloud
    .replace(/[♪♫*_#~^|`\\]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function cleanAndDedupeSegments(rawSegments) {
  const cleaned = [];
  let prevNorm = '';
  let repeatCount = 0;

  for (const seg of rawSegments) {
    // Strip stage directions (*sigh*, [Music], (laughs)) and stray symbols first
    let text = stripNonSpeechTags(seg.text);
    // Collapse intra-sentence repeated phrases (e.g. "I am not good. I am not good.")
    text = text.replace(/\b(\w+(?:\s+\w+){1,6})(?:[\s,.;:!?]+\1){2,}/gi, '$1').trim();
    if (!text) continue;

    const norm = normalizeForDedupe(text);
    if (!norm) continue;

    if (norm === prevNorm) {
      repeatCount++;
      // Drop consecutive duplicate hallucinations
      if (repeatCount >= 1) continue;
    } else {
      prevNorm = norm;
      repeatCount = 0;
    }

    cleaned.push({ ...seg, text });
  }
  return cleaned;
}

async function runSttTtsPipeline(src16k, langCode, voiceId, matchProsody, extraPitchShift) {
  const cfg = STT_TTS_LANG_MAP[langCode] || STT_TTS_LANG_MAP['en-US'];

  // Load Whisper + Kokoro in parallel so Kokoro is already warm the instant STT finishes
  const [sttPipe, kokoro] = await Promise.all([
    getWhisper(false),
    cfg.useKokoro ? getKokoro(false) : Promise.resolve(null),
  ]);

  // Split for Whisper ONLY at long silences (>= 1600ms) so Whisper runs 1-2x instead of 10x
  // (Whisper always pads every call to 30s internally, so fewer calls = 5-8x faster + better context)
  const totalSrcSec = src16k.length / SR_16K;
  // Measure overall peak RMS once so real-silence measurement is accurately calibrated
  let srcPeakRms = 0.05;
  for (let p = 0; p + 320 <= src16k.length; p += 320) {
    let sq = 0;
    for (let i = 0; i < 320; i++) sq += src16k[p + i] * src16k[p + i];
    const r = Math.sqrt(sq / 320);
    if (r > srcPeakRms) srcPeakRms = r;
  }

  const islands = splitSpeechByPauses(src16k, SR_16K, 1600, 160);
  const allWords = [];

  for (let idx = 0; idx < islands.length; idx++) {
    const island = islands[idx];
    postStatus(
      islands.length > 1
        ? `Transcribing section ${idx + 1}/${islands.length} (${whisperDeviceUsed.toUpperCase()})...`
        : `Transcribing speech (${whisperDeviceUsed.toUpperCase()})...`,
    );

    const baseOpts = {
      language: cfg.whisperLang,
      task: 'transcribe',
      chunk_length_s: 30,
      stride_length_s: 5,
      condition_on_previous_text: false,
      no_repeat_ngram_size: 3,
      repetition_penalty: 1.2,
    };

    let sttOut;
    try {
      sttOut = await sttPipe(island.samples, { ...baseOpts, return_timestamps: 'word' });
    } catch {
      sttOut = await sttPipe(island.samples, { ...baseOpts, return_timestamps: true });
    }

    const speechStart = island.speechStartSec ?? island.startSec;
    const speechEnd = island.speechEndSec ?? island.endSec;
    const rawChunks = Array.isArray(sttOut?.chunks) ? sttOut.chunks : [];
    const islandWords = [];

    if (rawChunks.length > 0) {
      for (const c of rawChunks) {
        const cleanedWord = stripNonSpeechTags(c.text || '');
        if (!cleanedWord) continue;
        const [localS, localE] = Array.isArray(c.timestamp) ? c.timestamp : [0, speechEnd - speechStart];
        const s = Math.max(speechStart, island.startSec + (typeof localS === 'number' ? localS : 0));
        const e = Math.min(
          speechEnd,
          island.startSec +
            (typeof localE === 'number' && localE > (localS || 0)
              ? localE
              : (typeof localS === 'number' ? localS + 0.2 : island.endSec - island.startSec)),
        );
        islandWords.push({ text: cleanedWord, startSec: s, endSec: Math.max(s + 0.08, e), islandIdx: idx });
      }
    }

    if (islandWords.length === 0) {
      const cleanedFull = stripNonSpeechTags(sttOut?.text || '');
      if (cleanedFull) {
        islandWords.push({ text: cleanedFull, startSec: speechStart, endSec: speechEnd, islandIdx: idx });
      }
    }

    if (islandWords.length > 0) {
      islandWords[0].startSec = speechStart;
      islandWords[islandWords.length - 1].endSec = speechEnd;
      allWords.push(...islandWords);
    }
  }

  // Group word-level timestamps into natural spoken clauses, splitting ONLY where a real pause occurred
  let segments = [];
  let curClause = null;

  for (let i = 0; i < allWords.length; i++) {
    const w = allWords[i];
    if (!curClause) {
      curClause = {
        text: w.text,
        startSec: w.startSec,
        endSec: w.endSec,
        wordCount: 1,
        islandIdx: w.islandIdx,
        pauseAfterSec: 0,
      };
      continue;
    }

    const crossIsland = w.islandIdx !== curClause.islandIdx;
    const rawGapSec = Math.max(0, w.startSec - curClause.endSec);
    // Trust Whisper's speech-aware word gap directly (works even with background music/noise),
    // and also allow real waveform silence to catch pauses if Whisper timestamps are tight.
    const realSilentSec = crossIsland
      ? rawGapSec
      : rawGapSec >= 0.15
        ? measureRealSilenceSec(src16k, SR_16K, curClause.endSec, w.startSec, srcPeakRms)
        : 0;
    const effectiveGapSec = Math.max(rawGapSec, realSilentSec);

    const endsSentence = /[.!?।،۔]$/.test(curClause.text);
    const endsCommaOrPause = /[,;:—…]$/.test(curClause.text);
    const shouldSplit =
      crossIsland ||
      effectiveGapSec >= 0.34 ||
      endsSentence ||
      (endsCommaOrPause && effectiveGapSec >= 0.22) ||
      curClause.wordCount >= 22;

    if (shouldSplit) {
      // Preserve natural measured gap; for sentence boundaries ensure at least a clean 0.28s breath pause
      const minPause = endsSentence ? 0.28 : 0.2;
      curClause.pauseAfterSec = Math.min(3.0, Math.max(minPause, effectiveGapSec));
      segments.push(curClause);
      curClause = {
        text: w.text,
        startSec: w.startSec,
        endSec: w.endSec,
        wordCount: 1,
        islandIdx: w.islandIdx,
        pauseAfterSec: 0,
      };
    } else {
      curClause.text = `${curClause.text} ${w.text}`.trim();
      curClause.endSec = Math.max(curClause.endSec, w.endSec);
      curClause.wordCount += 1;
    }
  }
  if (curClause) segments.push(curClause);

  segments = cleanAndDedupeSegments(segments);

  const transcript = segments.map((s) => s.text).join(' ').trim();
  if (!transcript) {
    throw new Error('No speech detected in the recording. Please speak clearly and try again.');
  }

  postStatus('Analyzing per-sentence emotion, tone, volume, rate & pauses...');
  const overallProsody = analyzeSpeechProsody(src16k, SR_16K, transcript);

  // Extract per-sentence prosody & context emotion
  const sentenceProfiles = segments.map((seg) => ({
    ...analyzeSentenceDelivery(src16k, SR_16K, seg.text, seg.startSec, seg.endSec),
    pauseAfterSec: seg.pauseAfterSec || 0,
  }));

  const renderedParts = [];
  let outSr = cfg.useKokoro ? 24000 : SR_16K;
  let totalLen = 0;

  if (cfg.useKokoro && kokoro) {
    const chosenVoice = voiceId || cfg.defaultVoice || 'af_heart';

    // Preserve exact leading pause before the speaker starts
    if (matchProsody && sentenceProfiles.length > 0 && sentenceProfiles[0].startSec > 0.08) {
      const leadSamples = Math.floor(sentenceProfiles[0].startSec * outSr);
      renderedParts.push(new Float32Array(leadSamples));
      totalLen += leadSamples;
    }

    for (let i = 0; i < sentenceProfiles.length; i++) {
      const sp = sentenceProfiles[i];
      postStatus(
        `Synthesizing ${i + 1}/${sentenceProfiles.length} (${kokoroDeviceUsed.toUpperCase()} • ${sp.emotion})...`,
      );
      const speed = matchProsody ? sp.kokoroSpeed : 1.0;
      const generated = await kokoro.generate(sp.text, {
        voice: chosenVoice,
        speed,
      });
      outSr = generated.sampling_rate || 24000;
      let seg = new Float32Array(generated.audio);

      // Only apply DSP pitch-shift if the user explicitly moved the Pitch Shift slider,
      // keeping Kokoro-82M's neural voice completely natural without COLA artifacts.
      if (extraPitchShift && extraPitchShift !== 0) {
        seg = applyPitchShift(seg, extraPitchShift);
      }
      if (matchProsody && sp.ttsVolume < 0.99) {
        for (let j = 0; j < seg.length; j++) seg[j] *= sp.ttsVolume;
      }

      renderedParts.push(seg);
      totalLen += seg.length;

      if (i < sentenceProfiles.length - 1) {
        // Use the exact waveform-verified pause measured between this clause and the next
        const pauseSec = matchProsody ? Math.max(0.14, sp.pauseAfterSec || 0.2) : 0.2;
        const silSamples = Math.floor(pauseSec * outSr);
        renderedParts.push(new Float32Array(silSamples));
        totalLen += silSamples;
      }
    }

    // Preserve exact trailing silence at the end of the original clip
    if (matchProsody && sentenceProfiles.length > 0) {
      const lastEnd = sentenceProfiles[sentenceProfiles.length - 1].endSec;
      const trailSec = Math.max(0, totalSrcSec - lastEnd);
      if (trailSec > 0.05) {
        const trailSamples = Math.floor(trailSec * outSr);
        renderedParts.push(new Float32Array(trailSamples));
        totalLen += trailSamples;
      }
    }
  } else {
    const { pipeline } = await getTransformers();
    let ttsPipe = ttsPipelineCache.get(cfg.ttsModel);
    if (!ttsPipe) {
      postStatus(`Loading TTS voice (${cfg.ttsModel.split('/')[1]})...`);
      ttsPipe = await pipeline('text-to-speech', cfg.ttsModel, { dtype: 'q8', device: 'wasm' });
      ttsPipelineCache.set(cfg.ttsModel, ttsPipe);
    }
    for (let i = 0; i < sentenceProfiles.length; i++) {
      const sp = sentenceProfiles[i];
      postStatus(`Synthesizing sentence ${i + 1}/${sentenceProfiles.length}...`);
      const out = await ttsPipe(sp.text);
      outSr = out.sampling_rate || SR_16K;
      let seg = new Float32Array(out.audio);
      const totalPitch = (matchProsody ? sp.pitchSemitones : 0) + (extraPitchShift || 0);
      if (totalPitch !== 0) seg = applyPitchShift(seg, totalPitch);
      if (matchProsody && sp.ttsVolume < 0.99) {
        for (let j = 0; j < seg.length; j++) seg[j] *= sp.ttsVolume;
      }
      renderedParts.push(seg);
      totalLen += seg.length;
      if (i < sentenceProfiles.length - 1) {
        const silSamples = Math.floor(0.24 * outSr);
        renderedParts.push(new Float32Array(silSamples));
        totalLen += silSamples;
      }
    }
  }

  const combined = new Float32Array(totalLen);
  let offset = 0;
  for (const part of renderedParts) {
    combined.set(part, offset);
    offset += part.length;
  }

  return {
    samples: combined,
    sampleRate: outSr,
    prosody: { ...overallProsody, sentences: sentenceProfiles },
    transcript,
  };
}

function postStatus(text) {
  self.postMessage({ type: 'status', text });
}

async function fetchModelBytesWithCache(filename) {
  const hfUrl = HF_MODEL_URLS[filename];
  const targetUrl = isLocalHost ? `/models/${filename}` : hfUrl;

  // Check browser Cache API first so models never re-download across refreshes
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      const cached = await cache.match(targetUrl);
      if (cached && cached.ok) {
        return new Uint8Array(await cached.arrayBuffer());
      }
    } catch {}
  }

  let resp;
  try {
    resp = await fetch(targetUrl);
    if (!resp.ok && isLocalHost && hfUrl) {
      resp = await fetch(hfUrl);
    }
  } catch {
    if (isLocalHost && hfUrl) {
      resp = await fetch(hfUrl);
    } else {
      throw new Error(`Failed to download ${filename}`);
    }
  }
  if (!resp || !resp.ok) {
    throw new Error(`Failed to fetch ${filename} (HTTP ${resp?.status || 'network'})`);
  }

  const total = Number(resp.headers.get('content-length') || 0);
  let bytes;
  if (resp.body && total > 0) {
    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    let lastPct = -1;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      const pct = Math.min(100, Math.round((received / total) * 100));
      if (pct !== lastPct && pct % 10 === 0) {
        lastPct = pct;
        postStatus(`Downloading ${filename} (${pct}%)...`);
      }
    }
    bytes = new Uint8Array(received);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.length;
    }
  } else {
    bytes = new Uint8Array(await resp.arrayBuffer());
  }

  // Persist in Cache API for instant loads next time
  if (typeof caches !== 'undefined') {
    try {
      const cache = await caches.open(MODEL_CACHE_NAME);
      await cache.put(
        targetUrl,
        new Response(bytes, { headers: { 'Content-Type': 'application/octet-stream' } }),
      );
    } catch {}
  }

  return bytes;
}

async function loadSession(filename) {
  if (sessionCache.has(filename)) return sessionCache.get(filename);
  const bytes = await fetchModelBytesWithCache(filename);
  const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  const sess = await ort.InferenceSession.create(bytes, opts);
  sessionCache.set(filename, sess);
  return sess;
}

// Cap reference audio to max 8s so kNN/CPC/FACodec stay fast without losing timbre quality
function capReferenceLength(samples, sr, maxSeconds = 8) {
  const maxLen = sr * maxSeconds;
  return samples.length > maxLen ? samples.subarray(0, maxLen) : samples;
}

async function runOpenVoiceV2(src22k, ref22k, refKey, strength) {
  postStatus('Loading OpenVoice v2 (cached after first load)...');
  const [refEnc, conv] = await Promise.all([
    loadSession('tone_ref_encoder_q8.onnx'),
    loadSession('tone_converter_q8.onnx'),
  ]);

  postStatus('Extracting tone-color embeddings...');
  const srcSpecObj = computeLinearSpec(src22k);
  const srcOut = await refEnc.run({
    spec: new ort.Tensor('float32', srcSpecObj.transposed, [1, srcSpecObj.frames, SPEC_CHANNELS]),
  });
  const srcTone = new Float32Array(srcOut[Object.keys(srcOut)[0]].data);

  const cacheKey = `openvoice:${refKey}`;
  let rawTgtTone = refKey !== 'custom' ? refFeatureCache.get(cacheKey) : null;
  if (!rawTgtTone) {
    const refSpecObj = computeLinearSpec(capReferenceLength(ref22k, OV2_SR, 8));
    const refOut = await refEnc.run({
      spec: new ort.Tensor('float32', refSpecObj.transposed, [1, refSpecObj.frames, SPEC_CHANNELS]),
    });
    rawTgtTone = new Float32Array(refOut[Object.keys(refOut)[0]].data);
    if (refKey !== 'custom') refFeatureCache.set(cacheKey, rawTgtTone);
  }

  const blendedTgt = new Float32Array(rawTgtTone.length);
  for (let i = 0; i < rawTgtTone.length; i++) {
    blendedTgt[i] = srcTone[i] * (1 - strength) + rawTgtTone[i] * strength;
  }

  postStatus('Synthesizing with OpenVoice v2 (22.05 kHz)...');
  const res = await conv.run({
    spec: new ort.Tensor('float32', srcSpecObj.data, [1, SPEC_CHANNELS, srcSpecObj.frames]),
    spec_lengths: new ort.Tensor('int64', BigInt64Array.from([BigInt(srcSpecObj.frames)]), [1]),
    src_g: new ort.Tensor('float32', srcTone, [1, 256, 1]),
    tgt_g: new ort.Tensor('float32', blendedTgt, [1, 256, 1]),
  });
  return { samples: new Float32Array(res[Object.keys(res)[0]].data), sampleRate: OV2_SR };
}

async function runFacodec(src16k, ref16k, refKey, strength) {
  postStatus('Loading FACodec (cached after first load)...');
  const [encSess, timbreSess, quantSess, decSess] = await Promise.all([
    loadSession('facodec_encoder_q8.onnx'),
    loadSession('facodec_timbre_q8.onnx'),
    loadSession('facodec_quantize_q8.onnx'),
    loadSession('facodec_decoder_q8.onnx'),
  ]);

  postStatus('Encoding source speech...');
  const srcEncOut = await encSess.run({
    wav: new ort.Tensor('float32', src16k, [1, 1, src16k.length]),
  });
  const srcFeatsTensor = srcEncOut[Object.keys(srcEncOut)[0]];
  const tEnc = srcFeatsTensor.dims[2];

  postStatus('Extracting prosody & disentangled VQ tokens...');
  const melObj = computeFacodecProsodyMel(src16k);
  const alignedMel = new Float32Array(20 * tEnc);
  const padVal = Math.log(1e-5);
  for (let m = 0; m < 20; m++) {
    const srcRow = m * melObj.frames;
    const dstRow = m * tEnc;
    for (let t = 0; t < tEnc; t++) {
      alignedMel[dstRow + t] = t < melObj.frames ? melObj.data[srcRow + t] : padVal;
    }
  }

  const quantOut = await quantSess.run({
    enc_feats: srcFeatsTensor,
    mel_20: new ort.Tensor('float32', alignedMel, [1, 20, tEnc]),
  });
  const vqIdsTensor = quantOut[Object.keys(quantOut)[0]];

  postStatus('Swapping timbre embedding...');
  const cacheKey = `facodec:${refKey}`;
  let refSpkData = refKey !== 'custom' ? refFeatureCache.get(cacheKey) : null;
  if (!refSpkData) {
    const refCap = capReferenceLength(ref16k, SR_16K, 8);
    const refEncOut = await encSess.run({
      wav: new ort.Tensor('float32', refCap, [1, 1, refCap.length]),
    });
    const refFeatsTensor = refEncOut[Object.keys(refEncOut)[0]];
    const refTimbreOut = await timbreSess.run({ enc_feats: refFeatsTensor });
    refSpkData = new Float32Array(refTimbreOut[Object.keys(refTimbreOut)[0]].data);
    if (refKey !== 'custom') refFeatureCache.set(cacheKey, refSpkData);
  }

  let spkData = refSpkData;
  if (strength < 0.999) {
    const srcTimbreOut = await timbreSess.run({ enc_feats: srcFeatsTensor });
    const srcEmb = srcTimbreOut[Object.keys(srcTimbreOut)[0]].data;
    spkData = new Float32Array(refSpkData.length);
    for (let i = 0; i < refSpkData.length; i++) {
      spkData[i] = srcEmb[i] * (1 - strength) + refSpkData[i] * strength;
    }
  }

  postStatus('Decoding new waveform with FACodec (16 kHz)...');
  const decOut = await decSess.run({
    vq_ids: vqIdsTensor,
    spk_embs: new ort.Tensor('float32', spkData, [1, spkData.length]),
  });
  return { samples: new Float32Array(decOut[Object.keys(decOut)[0]].data), sampleRate: SR_16K };
}

async function runKnnVc(src16k, ref16k, refKey, strength) {
  postStatus('Loading kNN-VC (cached after first load)...');
  const [wavlmSess, hifiganSess] = await Promise.all([
    loadSession('wavlm_layer6_q8.onnx'),
    loadSession('hifigan_knnvc_q8.onnx'),
  ]);

  postStatus('Extracting WavLM features from your voice...');
  const srcOut = await wavlmSess.run({
    input_values: new ort.Tensor('float32', src16k, [1, src16k.length]),
  });
  const srcTensor = srcOut[Object.keys(srcOut)[0]];
  const tSrc = srcTensor.dims[1];
  const dim = srcTensor.dims[2];

  const cacheKey = `knnvc:${refKey}`;
  let cachedRef = refKey !== 'custom' ? refFeatureCache.get(cacheKey) : null;
  if (!cachedRef) {
    postStatus('Extracting WavLM features from target voice (cached once)...');
    const refCap = capReferenceLength(ref16k, SR_16K, 8);
    const refOut = await wavlmSess.run({
      input_values: new ort.Tensor('float32', refCap, [1, refCap.length]),
    });
    const refTensor = refOut[Object.keys(refOut)[0]];
    cachedRef = { data: new Float32Array(refTensor.data), frames: refTensor.dims[1] };
    if (refKey !== 'custom') refFeatureCache.set(cacheKey, cachedRef);
  }

  postStatus(`Matching ${tSrc} acoustic frames to target speaker...`);
  const matched = knnMatchFeatures(srcTensor.data, tSrc, cachedRef.data, cachedRef.frames, dim, 4);

  if (strength < 0.999) {
    for (let t = 0; t < tSrc; t++) {
      for (let d = 0; d < dim; d++) {
        const sVal = srcTensor.data[t * dim + d];
        const idx = d * tSrc + t;
        matched[idx] = sVal * (1 - strength) + matched[idx] * strength;
      }
    }
  }

  postStatus('Synthesizing waveform with HiFi-GAN (16 kHz)...');
  const vocOut = await hifiganSess.run({
    features: new ort.Tensor('float32', matched, [1, dim, tSrc]),
  });
  return { samples: new Float32Array(vocOut[Object.keys(vocOut)[0]].data), sampleRate: SR_16K };
}

async function runTriAAN(src16k, ref16k, refKey) {
  postStatus('Loading TriAAN-VC (cached after first load)...');
  const [cpcSess, triaanSess, pwgSess] = await Promise.all([
    loadSession('cpc_encoder_q8.onnx'),
    loadSession('triaan_vc_q8.onnx'),
    loadSession('pwg_vocoder_q8.onnx'),
  ]);
  if (!triaanMelStats) {
    const resp = await fetch('/data/mel_stats.json');
    triaanMelStats = await resp.json();
  }

  const srcNorm = peakNormalize(src16k);
  postStatus('Extracting CPC acoustic features & pitch (log-F0)...');
  const srcCpcOut = await cpcSess.run({
    audio: new ort.Tensor('float32', srcNorm, [1, 1, srcNorm.length]),
  });
  const srcRaw = srcCpcOut[Object.keys(srcCpcOut)[0]];
  const tS = srcRaw.dims[1];
  const cDim = srcRaw.dims[2];

  const srcCpcT = new Float32Array(cDim * tS);
  for (let t = 0; t < tS; t++) {
    for (let c = 0; c < cDim; c++) srcCpcT[c * tS + t] = srcRaw.data[t * cDim + c];
  }

  const cacheKey = `triaan:${refKey}`;
  let cachedRef = refKey !== 'custom' ? refFeatureCache.get(cacheKey) : null;
  if (!cachedRef) {
    const refNorm = peakNormalize(capReferenceLength(ref16k, SR_16K, 8));
    const refCpcOut = await cpcSess.run({
      audio: new ort.Tensor('float32', refNorm, [1, 1, refNorm.length]),
    });
    const refRaw = refCpcOut[Object.keys(refCpcOut)[0]];
    const tT = refRaw.dims[1];
    const refCpcT = new Float32Array(cDim * tT);
    for (let t = 0; t < tT; t++) {
      for (let c = 0; c < cDim; c++) refCpcT[c * tT + t] = refRaw.data[t * cDim + c];
    }
    cachedRef = { data: refCpcT, frames: tT };
    if (refKey !== 'custom') refFeatureCache.set(cacheKey, cachedRef);
  }

  const rawLf0 = extractLogF0(srcNorm, SR_16K, 160);
  const alignedLf0 = new Float32Array(tS);
  for (let i = 0; i < Math.min(tS, rawLf0.length); i++) alignedLf0[i] = rawLf0[i];

  postStatus('Running TriAAN-VC attention conversion...');
  const melOut = await triaanSess.run({
    src_cpc: new ort.Tensor('float32', srcCpcT, [1, cDim, tS]),
    src_lf0: new ort.Tensor('float32', alignedLf0, [1, tS]),
    trg_cpc: new ort.Tensor('float32', cachedRef.data, [1, cDim, cachedRef.frames]),
  });

  const melTensor = melOut[Object.keys(melOut)[0]];
  const nMels = melTensor.dims[1];
  const tMel = melTensor.dims[2];
  const denormMel = new Float32Array(nMels * tMel);
  for (let m = 0; m < nMels; m++) {
    const mean = triaanMelStats.mean[m];
    const std = triaanMelStats.std[m] + 1e-8;
    const row = m * tMel;
    for (let t = 0; t < tMel; t++) {
      denormMel[row + t] = melTensor.data[row + t] * std + mean;
    }
  }

  postStatus('Vocoding with ParallelWaveGAN (16 kHz)...');
  const tAudio = Math.max(160, (tMel - 4) * 160);
  const noise = new Float32Array(tAudio);
  for (let i = 0; i < tAudio; i += 2) {
    const u1 = Math.max(1e-7, Math.random());
    const u2 = Math.random();
    const r = Math.sqrt(-2 * Math.log(u1));
    noise[i] = r * Math.cos(2 * Math.PI * u2);
    if (i + 1 < tAudio) noise[i + 1] = r * Math.sin(2 * Math.PI * u2);
  }

  const wavOut = await pwgSess.run({
    noise: new ort.Tensor('float32', noise, [1, 1, tAudio]),
    mel: new ort.Tensor('float32', denormMel, [1, nMels, tMel]),
  });
  return { samples: new Float32Array(wavOut[Object.keys(wavOut)[0]].data), sampleRate: SR_16K };
}

self.onmessage = async (event) => {
  const {
    type,
    id,
    modelId,
    srcSamples,
    refSamples,
    refKey,
    strength,
    pitchShift,
    noiseGate,
    sttLang,
    sttVoice,
    matchProsody,
  } = event.data;

  // Background pre-warm so Whisper + Kokoro are already hot in GPU/RAM before Convert is clicked
  if (type === 'warmup') {
    if (modelId === 'stt_tts') {
      self.postMessage({
        type: 'warmup_status',
        busy: true,
        text: 'Pre-loading Whisper + Kokoro in background (one-time download, cached locally)...',
      });
      Promise.all([getWhisper(true), getKokoro(true)])
        .then(() => {
          self.postMessage({
            type: 'warmup_status',
            busy: false,
            text: `Ready (${whisperDeviceUsed.toUpperCase()} / ${kokoroDeviceUsed.toUpperCase()}) — record or upload audio and click Convert.`,
          });
        })
        .catch(() => {
          self.postMessage({ type: 'warmup_status', busy: false, text: 'Ready. Click Convert to start.' });
        });
    }
    return;
  }

  try {
    const sr = modelId === 'openvoice' ? OV2_SR : SR_16K;
    let working = conditionSpeechAudio(new Float32Array(srcSamples), sr);

    if (modelId === 'stt_tts') {
      const result = await runSttTtsPipeline(
        working,
        sttLang || 'en-US',
        sttVoice || '',
        Boolean(matchProsody),
        pitchShift,
      );
      const cleanOut = peakNormalize(result.samples, 0.9, 6);
      self.postMessage(
        {
          type: 'done',
          id,
          samples: cleanOut.buffer,
          sampleRate: result.sampleRate,
          prosody: result.prosody,
          transcript: result.transcript,
          backend: `${whisperDeviceUsed.toUpperCase()} / ${kokoroDeviceUsed.toUpperCase()}`,
        },
        [cleanOut.buffer],
      );
      return;
    }

    const ref = conditionSpeechAudio(new Float32Array(refSamples), sr);

    if (noiseGate) {
      postStatus('Stripping background noise...');
      working = applyNoiseGate(working);
    }
    if (pitchShift && pitchShift !== 0) {
      postStatus('Applying pitch shift...');
      working = applyPitchShift(working, pitchShift);
    }

    let result;
    if (modelId === 'openvoice') {
      result = await runOpenVoiceV2(working, ref, refKey, strength);
    } else if (modelId === 'facodec') {
      result = await runFacodec(working, ref, refKey, strength);
    } else if (modelId === 'triaan') {
      result = await runTriAAN(working, ref, refKey);
    } else {
      result = await runKnnVc(working, ref, refKey, strength);
    }

    const cleanOut = peakNormalize(result.samples, 0.9, 6);
    self.postMessage(
      { type: 'done', id, samples: cleanOut.buffer, sampleRate: result.sampleRate },
      [cleanOut.buffer],
    );
  } catch (err) {
    self.postMessage({ type: 'error', id, message: err?.message || String(err) });
  }
};
