import { unit, dot, rocchio, rankPapers, explain, kmeans, topicLabels } from './rank.js';
import { toBibFile } from './bibtex.js';

const TRANSFORMERS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const MODEL = 'Xenova/all-MiniLM-L6-v2';
const DEFAULT_INTERESTS = ['multi-agent LLM systems and tool calling', 'retrieval-augmented generation and reranking', 'evaluating LLMs and agents', 'LLM safety, guardrails and prompt injection', 'efficient LLM inference and serving'];
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const tick = () => new Promise((r) => setTimeout(r, 0));

// ── persistent state (localStorage: small; vectors of rated papers are kept so feedback survives the feed window) ──
const LS = 'arxiv-radar:v1';
const load = () => { try { return JSON.parse(localStorage.getItem(LS)) || {}; } catch { return {}; } };
const state = Object.assign({ interests: DEFAULT_INTERESTS, liked: {}, disliked: {}, saved: {} }, load());
const persist = () => { try { localStorage.setItem(LS, JSON.stringify(state)); } catch { /* full/blocked */ } };

let papers = [], vecs = [], byId = new Map(), embedder, interestVecs = [];

async function getEmbedder() {
  if (embedder) return embedder;
  const { pipeline } = await import(TRANSFORMERS);
  const files = new Map();
  embedder = await pipeline('feature-extraction', MODEL, {
    progress_callback: (p) => {
      if (p.status !== 'progress' || !p.total) return;
      files.set(p.file, p);
      const d = [...files.values()].reduce((a, f) => a + f.loaded, 0), t = [...files.values()].reduce((a, f) => a + f.total, 0);
      status(`Downloading embedding model ${(d / 1048576).toFixed(0)} / ${(t / 1048576).toFixed(0)} MB (first time only)`, d / t);
    },
  });
  return embedder;
}
async function embed(texts) {
  const e = await getEmbedder();
  const out = await e(texts, { pooling: 'mean', normalize: true });
  const d = out.dims[1];
  return texts.map((_, i) => out.data.slice(i * d, (i + 1) * d));
}

// IndexedDB cache of paper vectors (keyed by id + version)
const dbp = new Promise((res, rej) => { const r = indexedDB.open('arxiv-radar', 1); r.onupgradeneeded = () => r.result.createObjectStore('vec'); r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error); });
const idb = async (mode, fn) => { const db = await dbp; return new Promise((res, rej) => { const t = db.transaction('vec', mode); const req = fn(t.objectStore('vec')); t.oncomplete = () => res(req?.result); t.onerror = () => rej(t.error); }); };

async function boot() {
  const feed = await (await fetch('data/papers.json', { cache: 'no-cache' })).json();
  papers = feed.papers;
  byId = new Map(papers.map((p) => [p.id, p]));
  $('#meta').textContent = `${papers.length} papers · ${feed.categories.join(', ')} · updated ${new Date(feed.generated).toLocaleString()}`;
  vecs = new Array(papers.length);
  const missing = [];
  for (let i = 0; i < papers.length; i++) {
    const v = await idb('readonly', (s) => s.get(`${papers[i].id}v${papers[i].version}`)).catch(() => undefined);
    if (v instanceof Float32Array) vecs[i] = v; else missing.push(i);
  }
  for (let b = 0; b < missing.length; b += 16) {
    const batch = missing.slice(b, b + 16);
    const vs = await embed(batch.map((i) => `${papers[i].title}. ${papers[i].summary.slice(0, 1200)}`));
    batch.forEach((i, j) => { vecs[i] = vs[j]; });
    await idb('readwrite', (s) => { batch.forEach((i, j) => s.put(vs[j], `${papers[i].id}v${papers[i].version}`)); return null; }).catch(() => {});
    status(`Embedding papers on-device… ${Math.min(missing.length, b + 16)} / ${missing.length}`, (b + 16) / missing.length);
    await tick();
  }
  $('#prog').hidden = true;
  $('#interests').value = state.interests.join('\n');
  await refresh();
}

async function refresh() {
  interestVecs = state.interests.length ? await embed(state.interests) : [];
  renderFeed(); renderSaved(); renderProfileInfo();
  if (!$('#tab-topics').hidden) renderTopics();
}

const vecsOf = (m) => Object.values(m).map((x) => Float32Array.from(x.vec));
function profile() {
  return rocchio({ interests: interestVecs, liked: vecsOf(state.liked), disliked: vecsOf(state.disliked) });
}

function card(p, { score, why } = {}) {
  const s = state.saved[p.id] ? 'on' : '', l = state.liked[p.id] ? 'on' : '', d = state.disliked[p.id] ? 'on' : '';
  const authors = p.authors.length > 3 ? `${p.authors.slice(0, 3).join(', ')} +${p.authors.length - 3}` : p.authors.join(', ');
  return `<li class="paper" data-id="${esc(p.id)}">
    <h3><a href="${esc(p.abs)}" target="_blank" rel="noopener">${esc(p.title)}</a></h3>
    <div class="meta"><span class="chip">${esc(p.primary)}</span>${esc(authors)} · ${new Date(p.published).toLocaleDateString()}</div>
    ${why ? `<div class="why">✦ ${esc(why)}</div>` : ''}
    <details><summary>Abstract</summary><p>${esc(p.summary)}</p></details>
    <div class="acts"><button data-act="like" class="${l}" title="More like this">👍</button><button data-act="dislike" class="${d}" title="Less like this">👎</button><button data-act="save" class="${s}">🔖 ${s ? 'Saved' : 'Save'}</button><a href="${esc(p.pdf)}" target="_blank" rel="noopener">PDF</a>${score != null ? `<span class="score">${score.toFixed(3)}</span>` : ''}</div>
  </li>`;
}

function renderFeed() {
  const prof = profile();
  const rated = new Set([...Object.keys(state.liked), ...Object.keys(state.disliked)]);
  const ranked = rankPapers(papers, vecs, prof, { exclude: rated, k: 30 });
  const ctx = { interests: state.interests, interestVecs, liked: Object.values(state.liked), likedVecs: vecsOf(state.liked) };
  $('#feed').innerHTML = ranked.map((r) => card(r.paper, { score: r.rel, why: explain(r.vec, { ...ctx, text: `${r.paper.title} ${r.paper.summary}` }) })).join('');
  const nl = Object.keys(state.liked).length, nd = Object.keys(state.disliked).length;
  $('#feedHint').textContent = `Top 30 of ${papers.length}, diversified with MMR. ${nl || nd ? `Tuned by ${nl} 👍 and ${nd} 👎.` : 'Rate a few papers with 👍 / 👎 to tune the feed.'}`;
  status(`Ranked ${papers.length} papers for you on-device.`);
}

let topicCache = null, activeTopic = null;
function renderTopics() {
  if (!topicCache) {
    const k = Math.min(10, Math.max(2, Math.round(Math.sqrt(papers.length / 3))));
    const assign = kmeans(vecs, k);
    const labels = topicLabels(papers.map((p) => `${p.title} ${p.summary}`), assign, 3);
    topicCache = { assign, labels, sizes: labels.map((_, c) => assign.filter((a) => a === c).length) };
  }
  const { labels, sizes } = topicCache, max = Math.max(...sizes);
  const order = labels.map((_, c) => c).sort((a, b) => sizes[b] - sizes[a]);
  $('#topics').innerHTML = order.map((c) => `<button class="topic ${activeTopic === c ? 'on' : ''}" data-topic="${c}"><b>${esc(labels[c].join(' · '))}</b><small>${sizes[c]} paper${sizes[c] === 1 ? '' : 's'}</small><div class="bar" style="width:${(sizes[c] / max) * 100}%"></div></button>`).join('');
  const prof = profile();
  $('#topicPapers').innerHTML = activeTopic == null ? '' : papers.map((p, i) => ({ p, i })).filter((x) => topicCache.assign[x.i] === activeTopic)
    .sort((a, b) => (prof ? dot(prof, vecs[b.i]) - dot(prof, vecs[a.i]) : 0)).map((x) => card(x.p)).join('');
}
$('#topics').addEventListener('click', (e) => { const b = e.target.closest('[data-topic]'); if (!b) return; activeTopic = +b.dataset.topic === activeTopic ? null : +b.dataset.topic; renderTopics(); });

function renderSaved() {
  const list = Object.values(state.saved).sort((a, b) => b.at - a.at);
  $('#nSaved').textContent = list.length;
  $('#saved').innerHTML = list.map((s) => card(byId.get(s.paper.id) || s.paper)).join('') || '<li class="hint">Save papers with 🔖 to build a reading list and export BibTeX.</li>';
}
function renderProfileInfo() {
  $('#feedbackInfo').textContent = `${Object.keys(state.liked).length} liked · ${Object.keys(state.disliked).length} disliked · ${Object.keys(state.saved).length} saved`;
}

// feedback
document.addEventListener('click', (e) => {
  const b = e.target.closest('.acts button[data-act]'); if (!b) return;
  const id = b.closest('.paper').dataset.id, p = byId.get(id) || state.saved[id]?.paper, i = papers.indexOf(byId.get(id));
  if (!p) return;
  const vec = i >= 0 ? Array.from(vecs[i]) : (state.liked[id] || state.disliked[id])?.vec;
  const act = b.dataset.act;
  if (act === 'save') { if (state.saved[id]) delete state.saved[id]; else state.saved[id] = { paper: p, at: Date.now() }; }
  if (act === 'like') { delete state.disliked[id]; if (state.liked[id]) delete state.liked[id]; else state.liked[id] = { title: p.title, vec }; }
  if (act === 'dislike') { delete state.liked[id]; if (state.disliked[id]) delete state.disliked[id]; else state.disliked[id] = { title: p.title, vec }; }
  persist();
  if (act === 'save') { renderSaved(); b.classList.toggle('on'); b.textContent = state.saved[id] ? '🔖 Saved' : '🔖 Save'; renderProfileInfo(); return; }
  renderFeed(); renderProfileInfo();
});

// search
$('#searchForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = $('#q').value.trim(); if (!q) return;
  const [qv] = await embed([q]);
  const hits = papers.map((p, i) => ({ p, s: dot(qv, vecs[i]) })).sort((a, b) => b.s - a.s).slice(0, 20);
  $('#results').innerHTML = hits.map((h) => card(h.p, { score: h.s })).join('');
});

// export
const bib = () => toBibFile(Object.values(state.saved).map((s) => s.paper));
$('#bib').addEventListener('click', () => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([bib()], { type: 'application/x-bibtex' })); a.download = 'arxiv-radar.bib'; a.click(); });
$('#copyBib').addEventListener('click', async () => { await navigator.clipboard.writeText(bib()); $('#copyBib').textContent = 'Copied ✓'; setTimeout(() => ($('#copyBib').textContent = 'Copy BibTeX'), 1500); });

// profile
$('#saveInterests').addEventListener('click', async () => { state.interests = $('#interests').value.split('\n').map((s) => s.trim()).filter(Boolean); persist(); await refresh(); document.querySelector('[data-tab=feed]').click(); });
$('#resetFeedback').addEventListener('click', async () => { if (!confirm('Clear all likes and dislikes?')) return; state.liked = {}; state.disliked = {}; persist(); await refresh(); });

// tabs
document.querySelector('.tabs').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-tab]'); if (!b) return;
  document.querySelectorAll('.tabs button').forEach((x) => x.classList.toggle('on', x === b));
  for (const t of ['feed', 'topics', 'search', 'saved', 'profile']) $(`#tab-${t}`).hidden = t !== b.dataset.tab;
  if (b.dataset.tab === 'topics') renderTopics();
});

function status(t, frac) { $('#status').textContent = t; if (frac != null) { $('#prog').hidden = false; $('#prog').value = Math.min(1, frac); $('#prog').max = 1; } }
boot().catch((err) => status('⚠ ' + err.message));
window.__radar = { state, get papers() { return papers; } };
