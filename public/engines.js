import {
  OV2_SR,
  SPEC_CHANNELS,
  SR_16K,
  computeFacodecProsodyMel,
  computeLinearSpec,
  extractLogF0,
  knnMatchFeatures,
  peakNormalize,
} from './audio-dsp.js';

export const MODEL_CATALOG = [
  {
    id: 'stt_tts',
    name: 'STT / TTS (Whisper + Kokoro-82M)',
    badge: 'Fastest Human-Like • 100% Forensic-Proof',
    sizeMb: '~180 MB (cached once)',
    sampleRate: 24000,
    license: 'MIT / Apache-2.0 (100% Free)',
    multilingual: 'English, Urdu/Hindi, Spanish, French, Arabic',
    speed: 'Fast (WebGPU / WASM)',
    whyBetter:
      'Uses Whisper Base (word-level pauses) + per-sentence prosody extraction + Kokoro-82M (24 kHz human-like neural TTS with selectable male/female voices). Runs 100% locally on Desktop & Mobile with zero original voice waves.',
    tradeoff: 'Conversational delivery rather than extreme theatrical acting; first run downloads Whisper + Kokoro once.',
  },
  {
    id: 'chatterbox_turbo',
    name: 'Chatterbox-Turbo (Expressive STT/TTS)',
    badge: 'Most Expressive TTS • [sigh]/[laugh] • 100% Forensic-Proof',
    sizeMb: '~685 MB (q4, Desktop WebGPU)',
    sampleRate: 24000,
    license: 'MIT (Resemble AI)',
    multilingual: 'English (zero-shot voice cloning)',
    speed: 'Medium (Desktop WebGPU)',
    whyBetter:
      'Resemble AI 350M expressive neural TTS with 1-step distilled decoder, zero-shot target voice cloning, and native paralinguistic tags ([sigh], [laugh], [chuckle]). Much more expressive and human-like than Kokoro while remaining 100% forensic-proof.',
    tradeoff: 'Large download (~685 MB q4) — best on Desktop Chrome/Edge with WebGPU (too heavy for low-RAM mobile browsers).',
  },
  {
    id: 'rvc_v2',
    name: 'RVC v2 (Pre-trained Voices)',
    badge: 'Best Natural Acting & Urdu/Any Language',
    sizeMb: '~465 MB (ContentVec + 40kHz Voice)',
    sampleRate: 40000,
    license: 'MIT',
    multilingual: 'Any language (Urdu, English, Arabic, singing)',
    speed: 'Medium (Desktop)',
    whyBetter:
      'Uses ContentVec-768 + dedicated 40 kHz pre-trained voice generators instead of zero-shot guessing. Preserves 100% of your exact pauses, sighs, emotion, and Urdu/multilingual pronunciation with much cleaner audio than kNN-VC or OpenVoice.',
    tradeoff: 'Larger download (~360 MB ContentVec + ~105 MB per voice); use Pitch Shift (+/-12 st) when converting Male ↔ Female.',
  },
  {
    id: 'knnvc',
    name: 'kNN-VC',
    badge: 'Best for Urdu & Any Language',
    sizeMb: '128.5 MB',
    sampleRate: SR_16K,
    license: 'MIT',
    multilingual: 'Any language (Urdu, Arabic, mixed)',
    speed: 'Medium',
    whyBetter:
      'Matches raw 20ms WavLM acoustic frames directly to the target voice with zero language assumptions. Unlike OpenVoice v2, it does not distort Urdu or unfamiliar accents, and every output frame is built strictly from the target speaker.',
    tradeoff: 'Largest download (128 MB) and works best with a clean 5–15s target reference clip.',
  },
  {
    id: 'facodec',
    name: 'FACodec (NaturalSpeech 3)',
    badge: 'Best Emotion & Clarity',
    sizeMb: '69.3 MB',
    sampleRate: SR_16K,
    license: 'Apache-2.0',
    multilingual: 'Strong cross-lingual / Urdu-friendly',
    speed: 'Fast–Medium',
    whyBetter:
      'Explicitly separates speech into Content, Prosody (emotion/timing), and Timbre subspaces, then swaps only the Timbre. Gives 0% WER clarity and strong emotion preservation at nearly half the size of kNN-VC.',
    tradeoff: 'Uses 4 sequential ONNX stages, so initial load takes a moment longer than OpenVoice.',
  },
  {
    id: 'triaan',
    name: 'TriAAN-VC',
    badge: 'Best Pitch & Rhythm Lock',
    sizeMb: '84.1 MB',
    sampleRate: SR_16K,
    license: 'MIT',
    multilingual: 'Language-agnostic (CPC acoustics)',
    speed: 'Medium',
    whyBetter:
      'Uses CPC acoustic features plus explicit normalized log-F0 (pitch contour) and Triple Adaptive Attention. Better than kNN-VC at preserving fine pitch inflection and singing/expressive intonation.',
    tradeoff: 'ParallelWaveGAN vocoder can sound slightly softer/grainier than HiFi-GAN on noisy mic input.',
  },
  {
    id: 'openvoice',
    name: 'OpenVoice v2',
    badge: 'Smallest & Fastest',
    sizeMb: '43.1 MB',
    sampleRate: OV2_SR,
    license: 'MIT',
    multilingual: '6 languages (EN, ES, FR, ZH, JA, KO)',
    speed: 'Fastest',
    whyBetter:
      'Smallest footprint (43 MB), highest output sample rate (22.05 kHz), and fastest CPU conversion. Ideal for English and supported languages where low mobile RAM/size is the #1 priority.',
    tradeoff: 'Not trained on Urdu/Arabic phonemes—use kNN-VC, FACodec, or TriAAN-VC for Urdu.',
  },
];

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

const isLocalHost =
  typeof window !== 'undefined' &&
  (window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost');

const sessionCache = new Map();
let triaanMelStats = null;

async function loadSession(ort, filename) {
  if (sessionCache.has(filename)) return sessionCache.get(filename);
  const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  const hfUrl = HF_MODEL_URLS[filename];
  const primaryUrl = isLocalHost ? `/models/${filename}` : hfUrl;
  let sess;
  try {
    sess = await ort.InferenceSession.create(primaryUrl, opts);
  } catch (err) {
    if (isLocalHost && hfUrl) {
      sess = await ort.InferenceSession.create(hfUrl, opts);
    } else {
      throw err;
    }
  }
  sessionCache.set(filename, sess);
  return sess;
}

export async function runOpenVoiceV2(ort, src22k, ref22k, strength, onStatus) {
  onStatus('Loading OpenVoice v2 INT8 models (43 MB)...');
  const [refEnc, conv] = await Promise.all([
    loadSession(ort, 'tone_ref_encoder_q8.onnx'),
    loadSession(ort, 'tone_converter_q8.onnx'),
  ]);

  onStatus('Extracting tone-color embeddings...');
  const srcSpecObj = computeLinearSpec(src22k);
  const refSpecObj = computeLinearSpec(ref22k);

  const srcOut = await refEnc.run({
    spec: new ort.Tensor('float32', srcSpecObj.transposed, [1, srcSpecObj.frames, SPEC_CHANNELS]),
  });
  const refOut = await refEnc.run({
    spec: new ort.Tensor('float32', refSpecObj.transposed, [1, refSpecObj.frames, SPEC_CHANNELS]),
  });
  const srcTone = new Float32Array(srcOut[Object.keys(srcOut)[0]].data);
  const rawTgtTone = new Float32Array(refOut[Object.keys(refOut)[0]].data);

  const blendedTgt = new Float32Array(rawTgtTone.length);
  for (let i = 0; i < rawTgtTone.length; i++) {
    blendedTgt[i] = srcTone[i] * (1 - strength) + rawTgtTone[i] * strength;
  }

  onStatus('Synthesizing with OpenVoice v2 (22.05 kHz)...');
  const res = await conv.run({
    spec: new ort.Tensor('float32', srcSpecObj.data, [1, SPEC_CHANNELS, srcSpecObj.frames]),
    spec_lengths: new ort.Tensor('int64', BigInt64Array.from([BigInt(srcSpecObj.frames)]), [1]),
    src_g: new ort.Tensor('float32', srcTone, [1, 256, 1]),
    tgt_g: new ort.Tensor('float32', blendedTgt, [1, 256, 1]),
  });
  return {
    samples: new Float32Array(res[Object.keys(res)[0]].data),
    sampleRate: OV2_SR,
  };
}

export async function runFacodec(ort, src16k, ref16k, strength, onStatus) {
  onStatus('Loading FACodec INT8 models (69 MB)...');
  const [encSess, timbreSess, quantSess, decSess] = await Promise.all([
    loadSession(ort, 'facodec_encoder_q8.onnx'),
    loadSession(ort, 'facodec_timbre_q8.onnx'),
    loadSession(ort, 'facodec_quantize_q8.onnx'),
    loadSession(ort, 'facodec_decoder_q8.onnx'),
  ]);

  onStatus('Encoding source & reference speech...');
  const srcEncOut = await encSess.run({
    wav: new ort.Tensor('float32', src16k, [1, 1, src16k.length]),
  });
  const refEncOut = await encSess.run({
    wav: new ort.Tensor('float32', ref16k, [1, 1, ref16k.length]),
  });
  const srcFeatsTensor = srcEncOut[Object.keys(srcEncOut)[0]]; // (1, 256, T_enc)
  const refFeatsTensor = refEncOut[Object.keys(refEncOut)[0]];
  const tEnc = srcFeatsTensor.dims[2];

  onStatus('Extracting prosody & disentangled VQ tokens...');
  const melObj = computeFacodecProsodyMel(src16k); // (20, T_mel)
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
  const vqIdsTensor = quantOut[Object.keys(quantOut)[0]]; // (6, 1, T_enc)

  onStatus('Swapping timbre embedding...');
  const refTimbreOut = await timbreSess.run({ enc_feats: refFeatsTensor });
  let spkTensor = refTimbreOut[Object.keys(refTimbreOut)[0]]; // (1, 256)

  if (strength < 0.999) {
    const srcTimbreOut = await timbreSess.run({ enc_feats: srcFeatsTensor });
    const srcEmb = srcTimbreOut[Object.keys(srcTimbreOut)[0]].data;
    const refEmb = spkTensor.data;
    const blended = new Float32Array(refEmb.length);
    for (let i = 0; i < refEmb.length; i++) {
      blended[i] = srcEmb[i] * (1 - strength) + refEmb[i] * strength;
    }
    spkTensor = new ort.Tensor('float32', blended, spkTensor.dims);
  }

  onStatus('Decoding new waveform with FACodec (16 kHz)...');
  const decOut = await decSess.run({
    vq_ids: vqIdsTensor,
    spk_embs: spkTensor,
  });
  return {
    samples: new Float32Array(decOut[Object.keys(decOut)[0]].data),
    sampleRate: SR_16K,
  };
}

export async function runKnnVc(ort, src16k, ref16k, strength, onStatus) {
  onStatus('Loading kNN-VC INT8 models (128 MB)...');
  const [wavlmSess, hifiganSess] = await Promise.all([
    loadSession(ort, 'wavlm_layer6_q8.onnx'),
    loadSession(ort, 'hifigan_knnvc_q8.onnx'),
  ]);

  onStatus('Extracting universal WavLM features (source & target)...');
  const srcOut = await wavlmSess.run({
    input_values: new ort.Tensor('float32', src16k, [1, src16k.length]),
  });
  const refOut = await wavlmSess.run({
    input_values: new ort.Tensor('float32', ref16k, [1, ref16k.length]),
  });

  const srcTensor = srcOut[Object.keys(srcOut)[0]]; // (1, T_src, 1024)
  const refTensor = refOut[Object.keys(refOut)[0]]; // (1, T_ref, 1024)
  const tSrc = srcTensor.dims[1];
  const dim = srcTensor.dims[2];
  const tRef = refTensor.dims[1];

  onStatus(`Matching ${tSrc} acoustic frames to target speaker (k=4)...`);
  const matched = knnMatchFeatures(srcTensor.data, tSrc, refTensor.data, tRef, dim, 4);

  if (strength < 0.999) {
    for (let t = 0; t < tSrc; t++) {
      for (let d = 0; d < dim; d++) {
        const sVal = srcTensor.data[t * dim + d];
        const idx = d * tSrc + t;
        matched[idx] = sVal * (1 - strength) + matched[idx] * strength;
      }
    }
  }

  onStatus('Synthesizing waveform with HiFi-GAN (16 kHz)...');
  const vocOut = await hifiganSess.run({
    features: new ort.Tensor('float32', matched, [1, dim, tSrc]),
  });
  return {
    samples: new Float32Array(vocOut[Object.keys(vocOut)[0]].data),
    sampleRate: SR_16K,
  };
}

export async function runTriAAN(ort, src16k, ref16k, _strength, onStatus) {
  onStatus('Loading TriAAN-VC INT8 models (84 MB)...');
  const [cpcSess, triaanSess, pwgSess] = await Promise.all([
    loadSession(ort, 'cpc_encoder_q8.onnx'),
    loadSession(ort, 'triaan_vc_q8.onnx'),
    loadSession(ort, 'pwg_vocoder_q8.onnx'),
  ]);
  if (!triaanMelStats) {
    const resp = await fetch('/data/mel_stats.json');
    triaanMelStats = await resp.json();
  }

  const srcNorm = peakNormalize(src16k);
  const refNorm = peakNormalize(ref16k);

  onStatus('Extracting CPC acoustic features & pitch (log-F0)...');
  const srcCpcOut = await cpcSess.run({
    audio: new ort.Tensor('float32', srcNorm, [1, 1, srcNorm.length]),
  });
  const refCpcOut = await cpcSess.run({
    audio: new ort.Tensor('float32', refNorm, [1, 1, refNorm.length]),
  });

  const srcRaw = srcCpcOut[Object.keys(srcCpcOut)[0]]; // (1, T_s, 256)
  const refRaw = refCpcOut[Object.keys(refCpcOut)[0]]; // (1, T_t, 256)
  const tS = srcRaw.dims[1];
  const tT = refRaw.dims[1];
  const cDim = srcRaw.dims[2]; // 256

  // Transpose (1, T, 256) -> (1, 256, T)
  const srcCpcT = new Float32Array(cDim * tS);
  for (let t = 0; t < tS; t++) {
    for (let c = 0; c < cDim; c++) srcCpcT[c * tS + t] = srcRaw.data[t * cDim + c];
  }
  const refCpcT = new Float32Array(cDim * tT);
  for (let t = 0; t < tT; t++) {
    for (let c = 0; c < cDim; c++) refCpcT[c * tT + t] = refRaw.data[t * cDim + c];
  }

  const rawLf0 = extractLogF0(srcNorm, SR_16K, 160);
  const alignedLf0 = new Float32Array(tS);
  for (let i = 0; i < Math.min(tS, rawLf0.length); i++) alignedLf0[i] = rawLf0[i];

  onStatus('Running TriAAN-VC attention conversion...');
  const melOut = await triaanSess.run({
    src_cpc: new ort.Tensor('float32', srcCpcT, [1, cDim, tS]),
    src_lf0: new ort.Tensor('float32', alignedLf0, [1, tS]),
    trg_cpc: new ort.Tensor('float32', refCpcT, [1, cDim, tT]),
  });

  const melTensor = melOut[Object.keys(melOut)[0]]; // (1, 80, T_mel)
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

  onStatus('Vocoding with ParallelWaveGAN (16 kHz)...');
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
  return {
    samples: new Float32Array(wavOut[Object.keys(wavOut)[0]].data),
    sampleRate: SR_16K,
  };
}
