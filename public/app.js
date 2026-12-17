import {
  OV2_SR,
  SR_16K,
  decodeAndResample,
  encodeCleanWav,
} from './audio-dsp.js';
import { MODEL_CATALOG } from './engines.js';

let selectedModelId = 'rvc_v2';
let sourceRawBuffer = null;
let customRefRawBuffer = null;
const presetRefBufferCache = new Map();

let mediaRecorder = null;
let recordedChunks = [];
let recordTimer = null;
let recordStartMs = 0;

let worker = null;
let jobCounter = 0;
let activeJobResolve = null;
let activeJobReject = null;

const $ = (id) => document.getElementById(id);

function setStatus(text, isBusy = false) {
  $('statusText').textContent = text;
  $('statusSpinner').classList.toggle('hidden', !isBusy);
}

function getWorker() {
  if (worker) return worker;
  worker = new Worker('./vc-worker.js', { type: 'module' });
  worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === 'status') {
      setStatus(msg.text, true);
    } else if (msg.type === 'warmup_status') {
      // Only update status bar if a conversion isn't actively running
      if (!activeJobResolve) setStatus(msg.text, Boolean(msg.busy));
    } else if (msg.type === 'done' && activeJobResolve) {
      const resolve = activeJobResolve;
      activeJobResolve = null;
      activeJobReject = null;
      resolve({
        samples: new Float32Array(msg.samples),
        sampleRate: msg.sampleRate,
        prosody: msg.prosody || null,
        transcript: msg.transcript || null,
        backend: msg.backend || null,
      });
    } else if (msg.type === 'error' && activeJobReject) {
      const reject = activeJobReject;
      activeJobResolve = null;
      activeJobReject = null;
      reject(new Error(msg.message || 'Worker error'));
    }
  };
  worker.onerror = (err) => {
    if (activeJobReject) {
      const reject = activeJobReject;
      activeJobResolve = null;
      activeJobReject = null;
      reject(new Error(err?.message || 'Worker crashed'));
    }
  };
  return worker;
}

function runWorkerConversion(payload, transferList) {
  const w = getWorker();
  const id = ++jobCounter;
  return new Promise((resolve, reject) => {
    activeJobResolve = resolve;
    activeJobReject = reject;
    w.postMessage({ id, ...payload }, transferList);
  });
}

function getSelectedModel() {
  return MODEL_CATALOG.find((m) => m.id === selectedModelId) || MODEL_CATALOG[0];
}

function syncModePanels() {
  const isKokoro = selectedModelId === 'stt_tts';
  const isChatterbox = selectedModelId === 'chatterbox_turbo';
  const isRvc = selectedModelId === 'rvc_v2';
  const isSttLike = isKokoro || isChatterbox;

  $('neuralOptionsWrap').classList.toggle('hidden', isSttLike || isRvc);
  $('rvcOptionsWrap').classList.toggle('hidden', !isRvc);
  $('sttTtsOptionsWrap').classList.toggle('hidden', !isSttLike);
  $('kokoroVoiceWrap').classList.toggle('hidden', !isKokoro);
  $('chatterboxVoiceWrap').classList.toggle('hidden', !isChatterbox);
  if (!isSttLike) {
    $('sttProsodySummary').classList.add('hidden');
  }
}

function renderModelSelector() {
  const grid = $('modelCards');
  grid.innerHTML = '';
  for (const m of MODEL_CATALOG) {
    const active = m.id === selectedModelId;
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `model-card ${active ? 'model-card-active' : ''}`;
    btn.innerHTML = `
      <div class="model-card-top">
        <span class="model-name">${m.name}</span>
        <span class="model-pill">${m.sizeMb}</span>
      </div>
      <div class="model-badge">${m.badge}</div>
      <div class="model-meta">${m.multilingual} • ${m.license}</div>
    `;
    btn.addEventListener('click', () => {
      selectedModelId = m.id;
      renderModelSelector();
      renderSelectedModelDetail();
      syncModePanels();
      if (m.id === 'rvc_v2') {
        getWorker().postMessage({ type: 'warmup', modelId: 'rvc_v2', rvcVoice: $('rvcVoiceSelect').value });
      } else if (m.id === 'stt_tts') {
        getWorker().postMessage({ type: 'warmup', modelId: 'stt_tts' });
      }
    });
    grid.appendChild(btn);
  }
}

function renderSelectedModelDetail() {
  const m = getSelectedModel();
  $('selectedModelName').textContent = `${m.name} — ${m.badge}`;
  $('selectedModelWhy').textContent = m.whyBetter;
  $('selectedModelTradeoff').textContent = m.tradeoff;
  $('selectedModelSpecs').textContent = `Size: ${m.sizeMb} • Sample Rate: ${m.sampleRate / 1000} kHz • Speed: ${m.speed} • License: ${m.license}`;
}

function renderComparisonTable() {
  const tbody = $('comparisonBody');
  tbody.innerHTML = MODEL_CATALOG.map(
    (m) => `
      <tr>
        <td><strong>${m.name}</strong><div class="tbl-sub">${m.badge}</div></td>
        <td>${m.multilingual}</td>
        <td class="mono">${m.sizeMb}</td>
        <td>${m.speed}</td>
        <td>${m.whyBetter}</td>
      </tr>
    `,
  ).join('');
}

const KOKORO_VOICES_BY_LANG = {
  'en-US': [
    { id: 'af_heart', label: 'Heart (Female, US)' },
    { id: 'af_bella', label: 'Bella (Female, US)' },
    { id: 'af_nova', label: 'Nova (Female, US)' },
    { id: 'af_sarah', label: 'Sarah (Female, US)' },
    { id: 'am_adam', label: 'Adam (Male, US)' },
    { id: 'am_michael', label: 'Michael (Male, US)' },
    { id: 'am_onyx', label: 'Onyx (Male, US)' },
    { id: 'bf_emma', label: 'Emma (Female, UK)' },
    { id: 'bm_george', label: 'George (Male, UK)' },
  ],
  'ur-PK': [
    { id: 'hf_alpha', label: 'Alpha (Female, Urdu / Hindi)' },
    { id: 'hf_beta', label: 'Beta (Female, Urdu / Hindi)' },
    { id: 'hm_omega', label: 'Omega (Male, Urdu / Hindi)' },
    { id: 'hm_psi', label: 'Psi (Male, Urdu / Hindi)' },
  ],
  'es-ES': [
    { id: 'ef_dora', label: 'Dora (Female, Spanish)' },
    { id: 'em_alex', label: 'Alex (Male, Spanish)' },
  ],
  'fr-FR': [
    { id: 'ff_siwis', label: 'Siwis (Female, French)' },
  ],
  'ar-SA': [
    { id: 'mms_ara', label: 'Arabic Voice (MMS)' },
  ],
};

function populateKokoroVoices() {
  const lang = $('sttLang').value || 'en-US';
  const list = KOKORO_VOICES_BY_LANG[lang] || KOKORO_VOICES_BY_LANG['en-US'];
  $('sttVoiceSelect').innerHTML = list
    .map((v, i) => `<option value="${v.id}" ${i === 0 ? 'selected' : ''}>${v.label}</option>`)
    .join('');
}

function renderProsodyGrid(prosody) {
  const pauseDesc =
    prosody.pauses.length > 0
      ? prosody.pauses.map((p) => `${p.durationMs}ms`).slice(0, 4).join(', ')
      : 'Continuous flow';
  $('prosodyGrid').innerHTML = `
    <div class="prosody-pill">
      <div class="prosody-k">Emotion / Delivery</div>
      <div class="prosody-v">${prosody.emotion}</div>
      <div class="prosody-s">Matched automatically</div>
    </div>
    <div class="prosody-pill">
      <div class="prosody-k">Tone / Pitch</div>
      <div class="prosody-v">${prosody.toneLabel}</div>
      <div class="prosody-s">${prosody.medianPitchHz} Hz</div>
    </div>
    <div class="prosody-pill">
      <div class="prosody-k">Volume</div>
      <div class="prosody-v">${prosody.volumeLabel}</div>
      <div class="prosody-s">${prosody.volumeDb} dB</div>
    </div>
    <div class="prosody-pill">
      <div class="prosody-k">Speaking Rate</div>
      <div class="prosody-v">${prosody.wpm} WPM</div>
      <div class="prosody-s">${prosody.wordCount} words</div>
    </div>
    <div class="prosody-pill">
      <div class="prosody-k">Pauses</div>
      <div class="prosody-v">${prosody.pauses.length} pause${prosody.pauses.length === 1 ? '' : 's'}</div>
      <div class="prosody-s">${pauseDesc}</div>
    </div>
  `;
  const sentences = Array.isArray(prosody.sentences) ? prosody.sentences : [];
  $('sentenceProsodyList').innerHTML = sentences
    .map(
      (s, idx) => `
        <div class="prosody-pill" style="padding:8px 12px;">
          <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:11px;">
            <strong style="color:#6ee7b7;">Sentence ${idx + 1} • ${s.emotion}</strong>
            <span class="mono" style="font-size:11px;">speed ${s.kokoroSpeed}x • ${s.toneLabel} • ${s.volumeDb} dB</span>
          </div>
          <div style="font-size:12px;color:#cbd5e1;margin-top:4px;">"${s.text}"</div>
        </div>
      `,
    )
    .join('');
  $('sttProsodySummary').classList.remove('hidden');
}

async function setSourceFromBuffer(arrayBuffer, label) {
  sourceRawBuffer = arrayBuffer.slice(0);
  const previewSamples = await decodeAndResample(sourceRawBuffer, OV2_SR);
  const wavBlob = encodeCleanWav(previewSamples, OV2_SR);
  const url = URL.createObjectURL(wavBlob);
  const player = $('originalAudio');
  if (player.dataset.blobUrl) URL.revokeObjectURL(player.dataset.blobUrl);
  player.src = url;
  player.dataset.blobUrl = url;
  $('sourceInfo').textContent = `${label} (${(previewSamples.length / OV2_SR).toFixed(1)}s)`;
  $('convertBtn').disabled = false;
}

async function getReferenceBuffer(choice) {
  if (choice === 'custom') {
    if (!customRefRawBuffer) {
      throw new Error('Please upload a custom reference voice clip first.');
    }
    return customRefRawBuffer;
  }
  if (presetRefBufferCache.has(choice)) {
    return presetRefBufferCache.get(choice);
  }
  const url = choice === 'sonia' ? '/voices/reference_sonia.wav' : '/voices/reference_aria.wav';
  const resp = await fetch(url);
  const buf = await resp.arrayBuffer();
  presetRefBufferCache.set(choice, buf);
  return buf;
}

// --- Recording ---
$('recordBtn').addEventListener('click', async () => {
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    mediaRecorder.stop();
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        channelCount: 1,
      },
    });
    recordedChunks = [];
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) recordedChunks.push(e.data);
    };
    mediaRecorder.onstop = async () => {
      clearInterval(recordTimer);
      stream.getTracks().forEach((t) => t.stop());
      $('recordBtn').textContent = 'Record Mic';
      $('recordBtn').classList.remove('btn-rose');
      $('recordBtn').classList.add('btn-indigo');
      $('recordTimer').textContent = '';

      setStatus('Decoding recording...', true);
      const blob = new Blob(recordedChunks, { type: mediaRecorder.mimeType || 'audio/webm' });
      const buf = await blob.arrayBuffer();
      await setSourceFromBuffer(buf, 'Mic recording');
      setStatus('Ready to convert.', false);
    };
    mediaRecorder.start();
    recordStartMs = Date.now();
    $('recordBtn').textContent = 'Stop Recording';
    $('recordBtn').classList.remove('btn-indigo');
    $('recordBtn').classList.add('btn-rose');
    recordTimer = setInterval(() => {
      const sec = Math.floor((Date.now() - recordStartMs) / 1000);
      $('recordTimer').textContent = `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(sec % 60).padStart(2, '0')}`;
    }, 250);
  } catch (err) {
    setStatus(`Mic error: ${err.message}`, false);
  }
});

// --- Upload Source ---
$('sourceFile').addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  try {
    setStatus('Decoding audio file...', true);
    const buf = await file.arrayBuffer();
    await setSourceFromBuffer(buf, file.name);
    setStatus('Ready to convert.', false);
  } catch (err) {
    setStatus(`Failed to decode file: ${err.message}`, false);
  }
});

// --- Sample Clip ---
$('sampleBtn').addEventListener('click', async () => {
  try {
    setStatus('Loading sample clip...', true);
    const resp = await fetch('/voices/source.wav');
    const buf = await resp.arrayBuffer();
    await setSourceFromBuffer(buf, 'Sample clip (source.wav)');
    setStatus('Ready to convert.', false);
  } catch (err) {
    setStatus(`Failed to load sample: ${err.message}`, false);
  }
});

// --- Custom Reference Voice ---
$('targetVoice').addEventListener('change', () => {
  $('customRefWrap').classList.toggle('hidden', $('targetVoice').value !== 'custom');
});

$('customRefFile').addEventListener('change', async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  try {
    setStatus('Decoding reference voice...', true);
    customRefRawBuffer = await file.arrayBuffer();
    const preview = await decodeAndResample(customRefRawBuffer, SR_16K);
    $('customRefInfo').textContent = `Loaded: ${file.name} (${(preview.length / SR_16K).toFixed(1)}s)`;
    setStatus('Reference voice ready.', false);
  } catch (err) {
    setStatus(`Reference decode error: ${err.message}`, false);
  }
});

// --- Sliders ---
$('strengthRange').addEventListener('input', () => {
  $('strengthVal').textContent = `${$('strengthRange').value}%`;
});
$('pitchRange').addEventListener('input', () => {
  const v = Number($('pitchRange').value);
  $('pitchVal').textContent = v > 0 ? `+${v} st` : `${v} st`;
});
$('sttPitchRange').addEventListener('input', () => {
  const v = Number($('sttPitchRange').value);
  $('sttPitchVal').textContent = v > 0 ? `+${v} st` : `${v} st`;
});
$('rvcPitchRange').addEventListener('input', () => {
  const v = Number($('rvcPitchRange').value);
  $('rvcPitchVal').textContent = v > 0 ? `+${v} st` : `${v} st`;
});
$('rvcVoiceSelect').addEventListener('change', () => {
  if (selectedModelId === 'rvc_v2') {
    getWorker().postMessage({ type: 'warmup', modelId: 'rvc_v2', rvcVoice: $('rvcVoiceSelect').value });
  }
});
$('chatterboxTargetVoice').addEventListener('change', () => {
  if ($('chatterboxTargetVoice').value === 'custom') {
    $('customRefFile').click();
  }
});

$('sttLang').addEventListener('change', populateKokoroVoices);

// --- Unified One-Click Convert (all models run in Web Worker -> WAV output) ---
$('convertBtn').addEventListener('click', async () => {
  if (!sourceRawBuffer) return;
  $('convertBtn').disabled = true;
  const model = getSelectedModel();
  const t0 = performance.now();

  try {
    const targetSr = model.sampleRate;
    setStatus(`Preparing ${targetSr / 1000} kHz audio...`, true);

    let result;
    if (model.id === 'stt_tts') {
      const src16k = await decodeAndResample(sourceRawBuffer, SR_16K);
      result = await runWorkerConversion(
        {
          modelId: 'stt_tts',
          srcSamples: src16k.buffer,
          sttLang: $('sttLang').value,
          sttVoice: $('sttVoiceSelect').value,
          matchProsody: $('matchProsodyToggle').checked,
          pitchShift: Number($('sttPitchRange').value),
        },
        [src16k.buffer],
      );
      if (result.prosody) renderProsodyGrid(result.prosody);
    } else if (model.id === 'chatterbox_turbo') {
      const src16k = await decodeAndResample(sourceRawBuffer, SR_16K);
      const refChoice = $('chatterboxTargetVoice').value;
      const refBuf = await getReferenceBuffer(refChoice);
      const ref24k = await decodeAndResample(refBuf, 24000);
      result = await runWorkerConversion(
        {
          modelId: 'chatterbox_turbo',
          srcSamples: src16k.buffer,
          refSamples: ref24k.buffer,
          refKey: refChoice,
          sttLang: $('sttLang').value,
          matchProsody: $('matchProsodyToggle').checked,
          pitchShift: Number($('sttPitchRange').value),
        },
        [src16k.buffer, ref24k.buffer],
      );
      if (result.prosody) renderProsodyGrid(result.prosody);
    } else if (model.id === 'rvc_v2') {
      const src16k = await decodeAndResample(sourceRawBuffer, SR_16K);
      $('sttProsodySummary').classList.add('hidden');
      result = await runWorkerConversion(
        {
          modelId: 'rvc_v2',
          srcSamples: src16k.buffer,
          rvcVoice: $('rvcVoiceSelect').value,
          pitchShift: Number($('rvcPitchRange').value),
          noiseGate: $('rvcNoiseGateToggle').checked,
        },
        [src16k.buffer],
      );
    } else {
      const srcSamples = await decodeAndResample(sourceRawBuffer, targetSr);
      $('sttProsodySummary').classList.add('hidden');
      const refChoice = $('targetVoice').value;
      const refBuf = await getReferenceBuffer(refChoice);
      const refSamples = await decodeAndResample(refBuf, targetSr);
      result = await runWorkerConversion(
        {
          modelId: model.id,
          srcSamples: srcSamples.buffer,
          refSamples: refSamples.buffer,
          refKey: refChoice,
          strength: Number($('strengthRange').value) / 100,
          pitchShift: Number($('pitchRange').value),
          noiseGate: $('noiseGateToggle').checked,
        },
        [srcSamples.buffer, refSamples.buffer],
      );
    }

    const wavBlob = encodeCleanWav(result.samples, result.sampleRate);
    const url = URL.createObjectURL(wavBlob);

    const outPlayer = $('convertedAudio');
    if (outPlayer.dataset.blobUrl) URL.revokeObjectURL(outPlayer.dataset.blobUrl);
    outPlayer.src = url;
    outPlayer.dataset.blobUrl = url;

    const dl = $('downloadLink');
    dl.href = url;
    dl.download = `anonymized-${model.id}.wav`;
    dl.classList.remove('pointer-events-none', 'opacity-40');

    const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
    const backendTag = result.backend ? ` [${result.backend}]` : '';
    setStatus(`Done with ${model.name} in ${elapsed}s${backendTag} — 100% local in Web Worker.`, false);
  } catch (err) {
    console.error(err);
    setStatus(`Conversion failed: ${err.message}`, false);
  } finally {
    $('convertBtn').disabled = false;
  }
});

// Initialize UI & pre-warm active model quietly in the background
populateKokoroVoices();
renderModelSelector();
renderSelectedModelDetail();
renderComparisonTable();
syncModePanels();
getWorker().postMessage({
  type: 'warmup',
  modelId: selectedModelId,
  rvcVoice: $('rvcVoiceSelect').value,
});
