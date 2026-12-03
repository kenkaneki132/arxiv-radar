// Compact vector transport: each embedding is shipped as int8 (scaled to its largest component) in base64,
// 384 bytes per paper instead of ~4 KB of JSON floats. Decoding re-normalizes, so the scale needs no storing.
import { unit } from './rank.js';

export function encodeVec(v) {
  let max = 0;
  for (const x of v) max = Math.max(max, Math.abs(x));
  const k = max ? 127 / max : 0;
  let s = '';
  for (const x of v) s += String.fromCharCode(Math.round(x * k) & 255);
  return btoa(s);
}

export function decodeVec(b64) {
  const s = atob(b64);
  const v = new Float32Array(s.length);
  for (let i = 0; i < s.length; i++) {
    const b = s.charCodeAt(i);
    v[i] = b > 127 ? b - 256 : b;
  }
  return unit(v);
}
