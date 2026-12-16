const fs = require('fs');
const path = require('path');

const srcDir = path.join(__dirname, '..', 'node_modules', 'onnxruntime-web', 'dist');
const dstDir = path.join(__dirname, '..', 'public', 'ort');

fs.mkdirSync(dstDir, { recursive: true });

for (const file of fs.readdirSync(srcDir)) {
  if (
    file === 'ort.min.js' ||
    file === 'ort.min.mjs' ||
    file.endsWith('.wasm') ||
    (file.startsWith('ort-wasm') && (file.endsWith('.mjs') || file.endsWith('.js')))
  ) {
    fs.copyFileSync(path.join(srcDir, file), path.join(dstDir, file));
  }
}

console.log('Copied onnxruntime-web runtime assets to public/ort/');
