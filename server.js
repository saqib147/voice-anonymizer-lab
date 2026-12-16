const express = require('express');
const path = require('path');

const app = express();
const PORT = process.env.PORT || 4321;

// Enable SharedArrayBuffer for multi-threaded onnxruntime-web WASM
app.use((req, res, next) => {
  res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
  res.setHeader('Cross-Origin-Embedder-Policy', 'credentialless');
  next();
});

app.use('/ort', express.static(path.join(__dirname, 'node_modules', 'onnxruntime-web', 'dist')));
app.use(express.static(path.join(__dirname, 'public')));

app.listen(PORT, '127.0.0.1', () => {
  console.log(`Voice Anonymizer Lab running at http://127.0.0.1:${PORT}`);
});
