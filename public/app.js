import {
  OV2_SR,
  SR_16K,
  analyzeSpeechProsody,
  decodeAndResample,
  encodeCleanWav,
} from './audio-dsp.js';
import { MODEL_CATALOG } from './engines.js';

let selectedModelId = 'stt_tts';
let sourceRawBuffer = null;
let customRefRawBuffer = null;
const presetRefBufferCache = new Map();

let mediaRecorder = null;
let recordedChunks = [];
let recordTimer = null;
let recordStartMs = 0;
let speechRecognition = null;
let lastSttPayload = null;
let ttsRunToken = 0;

let worker = null;
let jobCounter = 0;
let activeJobResolve = null;
let activeJobReject = null;

const $ = (id) => document.getElementById(id);

function setStatus(text, isBusy = false) {
  $('statusText').textContent = text;
  $('statusSpinner').classList.toggle('hidden', !isBusy);
}

function updateConvertButtonState() {
  if (selectedModelId === 'stt_tts') {
    const hasText = $('sttTranscript').value.trim().length > 0;
    $('convertBtn').disabled = !hasText;
  } else {
    $('convertBtn').disabled = !sourceRawBuffer;
  }
}

function getWorker() {
  if (worker) return worker;
  worker = new Worker('./vc-worker.js', { type: 'module' });
  worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === 'status') {
      setStatus(msg.text, true);
    } else if (msg.type === 'done' && activeJobResolve) {
      const resolve = activeJobResolve;
      activeJobResolve = null;
      activeJobReject = null;
      resolve({ samples: new Float32Array(msg.samples), sampleRate: msg.sampleRate });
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

function runWorkerConversion(payload) {
  const w = getWorker();
  const id = ++jobCounter;
  return new Promise((resolve, reject) => {
    activeJobResolve = resolve;
    activeJobReject = reject;
    w.postMessage({ id, ...payload }, [payload.srcSamples, payload.refSamples]);
  });
}

function getSelectedModel() {
  return MODEL_CATALOG.find((m) => m.id === selectedModelId) || MODEL_CATALOG[0];
}

function syncModePanels() {
  const isStt = selectedModelId === 'stt_tts';
  $('neuralOptionsWrap').classList.toggle('hidden', isStt);
  $('neuralOutputWrap').classList.toggle('hidden', isStt);
  $('sttTtsOptionsWrap').classList.toggle('hidden', !isStt);
  $('sttOutputWrap').classList.toggle('hidden', !isStt);
  $('convertBtn').textContent = isStt
    ? 'Analyze & Speak (STT → TTS)'
    : 'Convert Voice (100% Local)';
  updateConvertButtonState();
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

// --- TTS Voices ---
function populateTtsVoices() {
  const select = $('ttsVoiceSelect');
  if (!('speechSynthesis' in window)) {
    select.innerHTML = '<option value="">Browser TTS unavailable</option>';
    return;
  }
  const voices = window.speechSynthesis.getVoices() || [];
  const chosenLang = ($('sttLang').value || 'en-US').toLowerCase();
  const langPrefix = chosenLang.split('-')[0];

  const sorted = [...voices].sort((a, b) => {
    const aExact = a.lang.toLowerCase() === chosenLang ? 2 : a.lang.toLowerCase().startsWith(langPrefix) ? 1 : 0;
    const bExact = b.lang.toLowerCase() === chosenLang ? 2 : b.lang.toLowerCase().startsWith(langPrefix) ? 1 : 0;
    if (aExact !== bExact) return bExact - aExact;
    return a.name.localeCompare(b.name);
  });

  if (sorted.length === 0) {
    select.innerHTML = '<option value="">System Default Voice</option>';
    return;
  }
  select.innerHTML = sorted
    .map((v, i) => `<option value="${v.name}" ${i === 0 ? 'selected' : ''}>${v.name} (${v.lang})</option>`)
    .join('');
}

if ('speechSynthesis' in window) {
  populateTtsVoices();
  window.speechSynthesis.onvoiceschanged = populateTtsVoices;
}
$('sttLang').addEventListener('change', populateTtsVoices);
$('sttTranscript').addEventListener('input', updateConvertButtonState);

// --- Expressive Segment-by-Segment TTS Playback ---
function stopTtsPlayback() {
  ttsRunToken++;
  if ('speechSynthesis' in window) {
    window.speechSynthesis.cancel();
  }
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
      <div class="prosody-s">Auto-matched</div>
    </div>
    <div class="prosody-pill">
      <div class="prosody-k">Tone / Pitch</div>
      <div class="prosody-v">${prosody.toneLabel}</div>
      <div class="prosody-s">${prosody.medianPitchHz} Hz (TTS ${prosody.ttsPitch}x)</div>
    </div>
    <div class="prosody-pill">
      <div class="prosody-k">Volume</div>
      <div class="prosody-v">${prosody.volumeLabel}</div>
      <div class="prosody-s">${prosody.volumeDb} dB (TTS ${Math.round(prosody.ttsVolume * 100)}%)</div>
    </div>
    <div class="prosody-pill">
      <div class="prosody-k">Speaking Rate</div>
      <div class="prosody-v">${prosody.wpm} WPM</div>
      <div class="prosody-s">TTS rate ${prosody.ttsRate}x</div>
    </div>
    <div class="prosody-pill">
      <div class="prosody-k">Pauses Detected</div>
      <div class="prosody-v">${prosody.pauses.length} pause${prosody.pauses.length === 1 ? '' : 's'}</div>
      <div class="prosody-s">${pauseDesc}</div>
    </div>
  `;
}

async function speakWithProsody(transcript, prosody, matchProsody) {
  if (!('speechSynthesis' in window)) {
    throw new Error('SpeechSynthesis is not supported in this browser.');
  }
  stopTtsPlayback();
  const myToken = ++ttsRunToken;

  const voices = window.speechSynthesis.getVoices() || [];
  const chosenVoiceName = $('ttsVoiceSelect').value;
  const voice = voices.find((v) => v.name === chosenVoiceName) || null;
  const lang = $('sttLang').value || 'en-US';

  // Split into natural phrases by punctuation, or distribute across detected pauses
  let chunks = transcript
    .split(/(?<=[.!?،۔,;:])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);

  if (chunks.length === 1 && matchProsody && prosody.pauses.length > 0) {
    const words = transcript.trim().split(/\s+/);
    const parts = Math.min(prosody.pauses.length + 1, Math.max(1, Math.floor(words.length / 2)));
    if (parts > 1) {
      chunks = [];
      const per = Math.ceil(words.length / parts);
      for (let i = 0; i < words.length; i += per) {
        chunks.push(words.slice(i, i + per).join(' '));
      }
    }
  }

  for (let i = 0; i < chunks.length; i++) {
    if (myToken !== ttsRunToken) return;
    await new Promise((resolve) => {
      const utter = new SpeechSynthesisUtterance(chunks[i]);
      if (voice) utter.voice = voice;
      utter.lang = voice?.lang || lang;
      utter.rate = matchProsody ? prosody.ttsRate : 1.0;
      utter.pitch = matchProsody ? prosody.ttsPitch : 1.0;
      utter.volume = matchProsody ? prosody.ttsVolume : 1.0;
      utter.onend = resolve;
      utter.onerror = resolve;
      window.speechSynthesis.speak(utter);
    });
    if (myToken !== ttsRunToken) return;
    if (i < chunks.length - 1 && matchProsody) {
      const pauseMs = prosody.pauses[i]?.durationMs ?? 280;
      await new Promise((r) => setTimeout(r, Math.min(1200, pauseMs)));
    }
  }
}

$('replayTtsBtn').addEventListener('click', () => {
  if (!lastSttPayload) return;
  void speakWithProsody(lastSttPayload.transcript, lastSttPayload.prosody, lastSttPayload.matchProsody);
});
$('stopTtsBtn').addEventListener('click', stopTtsPlayback);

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
  updateConvertButtonState();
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

// --- Recording (with simultaneous live Web Speech STT) ---
$('recordBtn').addEventListener('click', async () => {
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    mediaRecorder.stop();
    if (speechRecognition) {
      try { speechRecognition.stop(); } catch {}
    }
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

    // Start live Web Speech API transcription in parallel (works in Chrome/Edge, supports Urdu & English)
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRec) {
      try {
        speechRecognition = new SpeechRec();
        speechRecognition.lang = $('sttLang').value || 'en-US';
        speechRecognition.continuous = true;
        speechRecognition.interimResults = true;
        let finalTranscript = '';
        $('sttTranscript').value = '';
        speechRecognition.onresult = (event) => {
          let interim = '';
          for (let i = event.resultIndex; i < event.results.length; i++) {
            const txt = event.results[i][0].transcript;
            if (event.results[i].isFinal) {
              finalTranscript += txt + ' ';
            } else {
              interim += txt;
            }
          }
          $('sttTranscript').value = (finalTranscript + interim).trim();
          updateConvertButtonState();
        };
        speechRecognition.onerror = () => {};
        speechRecognition.start();
      } catch {}
    }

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
    $('sttTranscript').value =
      'The quick brown fox jumps over the lazy dog. Voice conversion changes who is speaking, but not what is said. Listen closely and compare the engines.';
    updateConvertButtonState();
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
  const model = getSelectedModel();
  const t0 = performance.now();

  // --- Mode A: Prosody-Guided STT / TTS ---
  if (model.id === 'stt_tts') {
    const transcript = $('sttTranscript').value.trim();
    if (!transcript) {
      setStatus('Please record with mic or type a transcript first.', false);
      return;
    }
    $('convertBtn').disabled = true;
    try {
      setStatus('Extracting tone, volume, emotion, rate & pauses...', true);
      let prosody;
      if (sourceRawBuffer) {
        const src16k = await decodeAndResample(sourceRawBuffer, SR_16K);
        prosody = analyzeSpeechProsody(src16k, SR_16K, transcript);
      } else {
        prosody = {
          totalSec: 0,
          activeSec: 0,
          wordCount: transcript.split(/\s+/).length,
          wpm: 145,
          ttsRate: 1.0,
          volumeDb: -18,
          volumeLabel: 'Normal',
          ttsVolume: 0.9,
          medianPitchHz: 155,
          pitchSpreadHz: 25,
          toneLabel: 'Balanced',
          ttsPitch: 1.0,
          emotion: 'Neutral / Conversational',
          pauses: [],
        };
      }
      renderProsodyGrid(prosody);
      const matchProsody = $('matchProsodyToggle').checked;
      lastSttPayload = { transcript, prosody, matchProsody };
      $('replayTtsBtn').disabled = false;

      const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
      setStatus(`Analyzed in ${elapsed}s — speaking synthetic TTS with matched delivery...`, false);
      await speakWithProsody(transcript, prosody, matchProsody);
      setStatus(`Done in ${elapsed}s — 100% forensic-proof (zero original audio).`, false);
    } catch (err) {
      setStatus(`STT/TTS failed: ${err.message}`, false);
    } finally {
      updateConvertButtonState();
    }
    return;
  }

  // --- Mode B: Neural Voice Conversion (in Web Worker) ---
  if (!sourceRawBuffer) return;
  $('convertBtn').disabled = true;
  const refChoice = $('targetVoice').value;

  try {
    const targetSr = model.sampleRate;
    setStatus(`Resampling audio to ${targetSr / 1000} kHz...`, true);
    const srcSamples = await decodeAndResample(sourceRawBuffer, targetSr);
    const refBuf = await getReferenceBuffer(refChoice);
    const refSamples = await decodeAndResample(refBuf, targetSr);

    const result = await runWorkerConversion({
      modelId: model.id,
      srcSamples: srcSamples.buffer,
      refSamples: refSamples.buffer,
      refKey: refChoice,
      strength: Number($('strengthRange').value) / 100,
      pitchShift: Number($('pitchRange').value),
      noiseGate: $('noiseGateToggle').checked,
    });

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
    setStatus(`Done with ${model.name} in ${elapsed}s — 100% local in Web Worker.`, false);
  } catch (err) {
    console.error(err);
    setStatus(`Conversion failed: ${err.message}`, false);
  } finally {
    updateConvertButtonState();
  }
});

// Initialize UI
renderModelSelector();
renderSelectedModelDetail();
renderComparisonTable();
syncModePanels();
