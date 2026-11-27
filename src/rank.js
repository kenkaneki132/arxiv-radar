// arXiv Radar ranking core: personalization (Rocchio), diversification (MMR), topics (k-means + c-TF-IDF),
// and explanations. Pure functions over unit-normalized vectors; unit-tested in test/rank.test.js.

export const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
export const unit = (v) => { const n = Math.sqrt(dot(v, v)) || 1; return Float32Array.from(v, (x) => x / n); };
const mean = (vs, d) => { const m = new Float32Array(d); for (const v of vs) for (let i = 0; i < d; i++) m[i] += v[i] / vs.length; return m; };

/**
 * Rocchio relevance feedback: profile = α·mean(interests) + β·mean(liked) − γ·mean(disliked), normalized.
 * Interests are short phrases the user types; likes/dislikes are paper vectors from feedback.
 */
export function rocchio({ interests = [], liked = [], disliked = [] }, { alpha = 1, beta = 0.8, gamma = 0.4 } = {}) {
  const d = (interests[0] || liked[0] || disliked[0])?.length;
  if (!d) return null;
  const p = new Float32Array(d);
  const add = (vs, w) => { if (vs.length) { const m = mean(vs, d); for (let i = 0; i < d; i++) p[i] += w * m[i]; } };
  add(interests, alpha); add(liked, beta); add(disliked, -gamma);
  return unit(p);
}

/** Small recency bonus: papers lose `weight` linearly over `days` days. */
export const recency = (published, now, { days = 7, weight = 0.03 } = {}) =>
  weight * Math.max(0, 1 - (now - new Date(published).getTime()) / (days * 864e5));

/**
 * Maximal Marginal Relevance (Carbonell & Goldstein 1998): picks items that are relevant but not redundant.
 * score = λ·relevance − (1−λ)·max similarity to already selected items.
 */
export function mmr(cands, k, lambda = 0.75) {
  const pool = [...cands], out = [];
  while (out.length < k && pool.length) {
    let bi = 0, bs = -Infinity;
    pool.forEach((c, i) => {
      const red = out.length ? Math.max(...out.map((o) => dot(o.vec, c.vec))) : 0;
      const s = lambda * c.score - (1 - lambda) * red;
      if (s > bs) { bs = s; bi = i; }
    });
    out.push(pool.splice(bi, 1)[0]);
  }
  return out;
}

/** Ranks papers for a profile; excludes already-rated ids; optional MMR diversification. */
export function rankPapers(papers, vecs, profile, { now = Date.now(), exclude = new Set(), k = 30, diversify = true } = {}) {
  const scored = papers.map((p, i) => ({ paper: p, vec: vecs[i], rel: profile ? dot(profile, vecs[i]) : 0 }))
    .filter((x) => !exclude.has(x.paper.id))
    .map((x) => ({ ...x, score: x.rel + recency(x.paper.published, now) }))
    .sort((a, b) => b.score - a.score);
  return diversify ? mmr(scored.slice(0, Math.max(k * 4, 60)), k) : scored.slice(0, k);
}

/**
 * "Why this paper": the interest phrase or liked paper it is closest to. Short interest phrases embed
 * fuzzily (generic words like "LLM" dominate), so shared distinctive words add a small lexical bonus.
 */
export function explain(vec, { interests = [], interestVecs = [], liked = [], likedVecs = [], text = '' }) {
  let best = null;
  const paperTerms = new Set(terms(text).map((w) => w.replace(/s$/, '')));
  const overlap = (phrase) => terms(phrase).map((w) => w.replace(/s$/, '')).filter((w) => w !== 'llm' && paperTerms.has(w)).length;
  interestVecs.forEach((v, i) => { const s = dot(v, vec) + 0.06 * overlap(interests[i]); if (!best || s > best.s) best = { s, text: `matches your interest “${interests[i]}”` }; });
  likedVecs.forEach((v, i) => { const s = dot(v, vec); if (!best || s > best.s) best = { s, text: `similar to “${liked[i].title}” which you liked` }; });
  return best ? best.text : '';
}

// ── topics ───────────────────────────────────────────────────────────────────
const STOP = new Set(('a an the and or of to in on for with by from as is are was be we our this that these those it its at into via using use used based new towards toward approach method methods model models paper propose proposed show results result study task tasks data dataset datasets learning large language neural network networks performance framework frameworks across can also more than while both which such their than not however two one first further existing recent work ' +
  'they them he she his her who what how when where why there here been being has have had would could should will may might must ' +
  'does did about over under between within without through some many most other each every any all only just very still often even well').split(' '));
export const terms = (text) => (text.toLowerCase().match(/[a-z][a-z0-9-]{2,}/g) || []).filter((w) => !STOP.has(w));

export function kmeans(vecs, k, { iters = 20, seed = 3 } = {}) {
  let s = seed; const rand = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const n = vecs.length; k = Math.min(k, n);
  const C = [vecs[Math.floor(rand() * n)]];
  while (C.length < k) {
    const d = vecs.map((v) => Math.min(...C.map((c) => 1 - dot(v, c))));
    let r = rand() * d.reduce((a, b) => a + b, 0), i = 0;
    while (i < n - 1 && (r -= d[i]) > 0) i++;
    C.push(vecs[i]);
  }
  let assign = new Array(n).fill(-1);
  for (let it = 0; it < iters; it++) {
    const next = vecs.map((v) => C.reduce((b, c, j) => (dot(v, c) > dot(v, C[b]) ? j : b), 0));
    const done = next.every((a, i) => a === assign[i]);
    assign = next;
    for (let j = 0; j < k; j++) { const m = vecs.filter((_, i) => assign[i] === j); if (m.length) C[j] = unit(mean(m, vecs[0].length)); }
    if (done) break;
  }
  return assign;
}

/**
 * c-TF-IDF topic labels (as in BERTopic): treat each cluster as one document; weight a term by its
 * frequency in the cluster times log(1 + avg words per cluster / its total frequency).
 */
export function topicLabels(texts, assign, top = 3) {
  const k = Math.max(...assign) + 1;
  const tf = Array.from({ length: k }, () => new Map()), total = new Map();
  const words = Array.from({ length: k }, () => 0);
  texts.forEach((t, i) => {
    for (const w of terms(t)) { tf[assign[i]].set(w, (tf[assign[i]].get(w) || 0) + 1); total.set(w, (total.get(w) || 0) + 1); words[assign[i]]++; }
  });
  const avg = words.reduce((a, b) => a + b, 0) / k;
  return tf.map((m, c) => [...m.entries()]
    .map(([w, f]) => [w, (f / Math.max(1, words[c])) * Math.log(1 + avg / total.get(w))])
    .sort((a, b) => b[1] - a[1]).slice(0, top).map(([w]) => w));
}
