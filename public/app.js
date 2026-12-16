import {
  OV2_SR,
  SR_16K,
  applyNoiseGate,
  applyPitchShift,
  decodeAndResample,
  encodeCleanWav,
} from './audio-dsp.js';
import {
  MODEL_CATALOG,
  runFacodec,
  runKnnVc,
  runOpenVoiceV2,
  runTriAAN,
} from './engines.js';

const ort = window.ort;
ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 2);

let selectedModelId = 'knnvc';
let sourceRawBuffer = null;
let customRefRawBuffer = null;
const presetRefBufferCache = new Map();

let mediaRecorder = null;
let recordedChunks = [];
let recordTimer = null;
let recordStartMs = 0;

const $ = (id) => document.getElementById(id);

function setStatus(text, isBusy = false) {
  $('statusText').textContent = text;
  $('statusSpinner').classList.toggle('hidden', !isBusy);
}

function getSelectedModel() {
  return MODEL_CATALOG.find((m) => m.id === selectedModelId) || MODEL_CATALOG[0];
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
    });
    grid.appendChild(btn);
  }
}

function renderSelectedModelDetail() {
  const m = getSelectedModel();
  $('selectedModelName').textContent = `${m.name} — ${m.badge}`;
  $('selectedModelWhy').textContent = m.whyBetter;
  $('selectedModelTradeoff').textContent = m.tradeoff;
  $('selectedModelSpecs').textContent = `Size: ${m.sizeMb} (INT8) • Sample Rate: ${m.sampleRate / 1000} kHz • Speed: ${m.speed} • License: ${m.license}`;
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
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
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

// --- Convert ---
$('convertBtn').addEventListener('click', async () => {
  if (!sourceRawBuffer) return;
  $('convertBtn').disabled = true;
  const model = getSelectedModel();
  const t0 = performance.now();

  try {
    const targetSr = model.sampleRate;
    setStatus(`Preparing ${targetSr / 1000} kHz audio for ${model.name}...`, true);
    let srcSamples = await decodeAndResample(sourceRawBuffer, targetSr);
    const refBuf = await getReferenceBuffer($('targetVoice').value);
    const refSamples = await decodeAndResample(refBuf, targetSr);

    if ($('noiseGateToggle').checked) {
      setStatus('Stripping background noise...', true);
      srcSamples = applyNoiseGate(srcSamples);
    }

    const pitchShift = Number($('pitchRange').value);
    if (pitchShift !== 0) {
      setStatus('Applying pitch shift...', true);
      srcSamples = applyPitchShift(srcSamples, pitchShift);
    }

    const strength = Number($('strengthRange').value) / 100;
    const onStatus = (msg) => setStatus(msg, true);

    let result;
    if (model.id === 'openvoice') {
      result = await runOpenVoiceV2(ort, srcSamples, refSamples, strength, onStatus);
    } else if (model.id === 'facodec') {
      result = await runFacodec(ort, srcSamples, refSamples, strength, onStatus);
    } else if (model.id === 'triaan') {
      result = await runTriAAN(ort, srcSamples, refSamples, strength, onStatus);
    } else {
      result = await runKnnVc(ort, srcSamples, refSamples, strength, onStatus);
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
    setStatus(`Done with ${model.name} in ${elapsed}s — 100% local in browser.`, false);
  } catch (err) {
    console.error(err);
    setStatus(`Conversion failed: ${err.message}`, false);
  } finally {
    $('convertBtn').disabled = false;
  }
});

// Initialize UI
renderModelSelector();
renderSelectedModelDetail();
renderComparisonTable();
