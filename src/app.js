import { dot, rocchio, rankStream, explain, kmeans, topicLabels } from './rank.js';
import { toBibFile } from './bibtex.js';
import { decodeVec } from './vectors.js';
import { DEFAULT_INTERESTS, MODEL, MODEL_DTYPE, paperText } from './defaults.js';

const TRANSFORMERS = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';
const PAGE = 10;                       // papers per page; more load as you scroll
const SEARCH_LIMIT = 50;
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const tick = () => new Promise((r) => setTimeout(r, 0));
const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

// ── persistent state (localStorage; vectors of rated papers are kept so feedback survives the feed window) ──
const LS = 'arxiv-radar:v1';
const load = () => { try { return JSON.parse(localStorage.getItem(LS)) || {}; } catch { return {}; } };
const state = Object.assign({ interests: DEFAULT_INTERESTS, liked: {}, disliked: {}, saved: {}, interestCache: null }, load());
const persist = () => { try { localStorage.setItem(LS, JSON.stringify(state)); } catch { /* full/blocked */ } };

let papers = [], vecs = [], byId = new Map(), indexOf = new Map(), embedder, interestVecs = [], shippedDefaults = null;

// ── the embedding model is only needed for search and for interests the daily job hasn't embedded ──
async function getEmbedder() {
  if (embedder) return embedder;
  const { pipeline } = await import(TRANSFORMERS);
  const files = new Map();
  embedder = await pipeline('feature-extraction', MODEL, {
    dtype: MODEL_DTYPE,
    progress_callback: (p) => {
      if (p.status !== 'progress' || !p.total) return;
      files.set(p.file, p);
      const d = [...files.values()].reduce((a, f) => a + f.loaded, 0), t = [...files.values()].reduce((a, f) => a + f.total, 0);
      status(`Downloading the embedding model ${(d / 1048576).toFixed(0)} / ${(t / 1048576).toFixed(0)} MB (first time only)`, d / t);
    },
  });
  $('#prog').hidden = true;
  return embedder;
}
async function embed(texts) {
  const e = await getEmbedder();
  const out = await e(texts, { pooling: 'mean', normalize: true });
  const d = out.dims[1];
  return texts.map((_, i) => out.data.slice(i * d, (i + 1) * d));
}

function cachedInterestVecs(texts) {
  if (!texts.length) return [];
  if (shippedDefaults && same(texts, shippedDefaults.interests)) return shippedDefaults.vecs;
  const c = state.interestCache;
  if (c && same(texts, c.texts)) return c.vecs.map((v) => Float32Array.from(v));
  return null;
}
async function embedInterests() {
  status('Reading your interests (loads the embedding model once)…');
  interestVecs = await embed(state.interests);
  state.interestCache = { texts: [...state.interests], vecs: interestVecs.map((v) => Array.from(v, (x) => +x.toFixed(5))) };
  persist();
}

async function boot() {
  const t0 = performance.now();
  const feed = await (await fetch('data/papers.json', { cache: 'no-cache' })).json();
  papers = feed.papers;
  byId = new Map(papers.map((p) => [p.id, p]));
  indexOf = new Map(papers.map((p, i) => [p.id, i]));
  vecs = papers.map((p) => (p.vec ? decodeVec(p.vec) : null));
  const d = feed.defaults;
  if (d?.interests?.length && d.vecs?.length === d.interests.length) shippedDefaults = { interests: d.interests, vecs: d.vecs.map(decodeVec) };
  $('#meta').textContent = `${papers.length} papers · ${feed.categories.join(', ')} · updated ${new Date(feed.generated).toLocaleDateString()}`;
  $('#interests').value = state.interests.join('\n');

  const cached = cachedInterestVecs(state.interests);
  interestVecs = cached || [];
  renderAll();
  status(`Ranked ${vecs.filter(Boolean).length} papers for you in ${((performance.now() - t0) / 1000).toFixed(1)} s, on your device.`);

  // Background work only when the shipped data can't cover it.
  if (!cached) { await embedInterests(); renderAll(); status('Feed tuned to your interests.'); }
  const missing = vecs.flatMap((v, i) => (v ? [] : [i]));
  if (missing.length) {
    for (let b = 0; b < missing.length; b += 16) {
      const batch = missing.slice(b, b + 16);
      (await embed(batch.map((i) => paperText(papers[i])))).forEach((v, j) => { vecs[batch[j]] = v; });
      status(`Reading ${missing.length} newest papers… ${Math.min(missing.length, b + 16)} / ${missing.length}`, (b + 16) / missing.length);
      await tick();
    }
    $('#prog').hidden = true;
    topicCache = null;
    renderFeed({ keep: true });
    status(`Ranked ${papers.length} papers for you, on your device.`);
  }
}

function renderAll() {
  renderFeed({ keep: true }); renderSaved(); renderProfileInfo();
  if (!$('#tab-topics').hidden) renderTopics();
}

const vecsOf = (m) => Object.values(m).filter((x) => x.vec).map((x) => Float32Array.from(x.vec));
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
    <div class="acts"><button data-act="like" class="${l}" title="More like this" aria-pressed="${!!l}">👍</button><button data-act="dislike" class="${d}" title="Less like this" aria-pressed="${!!d}">👎</button><button data-act="save" class="${s}">🔖 ${s ? 'Saved' : 'Save'}</button><a href="${esc(p.pdf)}" target="_blank" rel="noopener">PDF</a>${score != null ? `<span class="score">${score.toFixed(3)}</span>` : ''}</div>
  </li>`;
}

/**
 * A list that shows one page and appends the next when its "Show more" row scrolls into view (or is clicked).
 * `source(n)` returns the next n cards' HTML.
 */
class Pager {
  constructor(list, more, onChange) {
    this.list = $(list); this.more = $(more); this.onChange = onChange;
    this.more.querySelector('button').addEventListener('click', () => this.next());
    // scrolling near the end loads the next page, but only for the tab that's on screen
    new IntersectionObserver((es) => { if (es.some((e) => e.isIntersecting) && !this.list.closest('section').hidden) this.next(); }, { rootMargin: '0px 0px 500px 0px' }).observe(this.more);
  }
  reset(source, total, { show = PAGE } = {}) {
    this.source = source; this.total = total; this.shown = 0;
    this.list.innerHTML = '';
    this.next(Math.max(PAGE, Math.ceil(show / PAGE) * PAGE));
  }
  next(n = PAGE) {
    if (!this.source || this.shown >= this.total) return;
    const html = this.source(Math.min(n, this.total - this.shown));
    this.list.insertAdjacentHTML('beforeend', html.join(''));
    this.shown += html.length;
    if (!html.length) this.total = this.shown;
    const left = this.total - this.shown;
    this.more.hidden = left <= 0;
    this.more.querySelector('button').textContent = `Show ${Math.min(PAGE, left)} more`;
    this.onChange?.(this);
  }
  clear() { this.source = null; this.total = 0; this.shown = 0; this.list.innerHTML = ''; this.more.hidden = true; }
}

const feedPager = new Pager('#feed', '#feedMore', (pg) => {
  const nl = Object.keys(state.liked).length, nd = Object.keys(state.disliked).length;
  $('#feedHint').textContent = `Showing ${pg.shown} of ${pg.total}, best matches first and diversified so you don't see near-duplicates. `
    + (nl || nd ? `Tuned by ${nl} 👍 and ${nd} 👎.` : 'Rate a few papers with 👍 / 👎 to tune the feed.');
});
const topicPager = new Pager('#topicPapers', '#topicMore');
const searchPager = new Pager('#results', '#searchMore');

function renderFeed({ keep = false } = {}) {
  const shown = keep ? feedPager.shown : 0;
  const rated = new Set([...Object.keys(state.liked), ...Object.keys(state.disliked)]);
  const { stream, total } = rankStream(papers, vecs, profile(), { exclude: rated });
  const ctx = { interests: state.interests, interestVecs, liked: Object.values(state.liked).filter((x) => x.vec), likedVecs: vecsOf(state.liked) };
  feedPager.reset((n) => stream.next(n).map((r) => card(r.paper, { score: r.rel, why: explain(r.vec, { ...ctx, text: `${r.paper.title} ${r.paper.summary}` }) })), total, { show: shown });
}

let topicCache = null, activeTopic = null;
function renderTopics() {
  if (!topicCache) {
    const idx = vecs.flatMap((v, i) => (v ? [i] : []));
    const k = Math.min(10, Math.max(2, Math.round(Math.sqrt(idx.length / 3))));
    const sub = kmeans(idx.map((i) => vecs[i]), k);
    const assign = new Array(papers.length).fill(-1);
    idx.forEach((i, j) => { assign[i] = sub[j]; });
    const labels = topicLabels(idx.map((i) => `${papers[i].title} ${papers[i].summary}`), sub, 3);
    topicCache = { assign, labels, sizes: labels.map((_, c) => sub.filter((a) => a === c).length) };
  }
  const { labels, sizes } = topicCache, max = Math.max(...sizes);
  const order = labels.map((_, c) => c).sort((a, b) => sizes[b] - sizes[a]);
  $('#topics').innerHTML = order.map((c) => `<button class="topic ${activeTopic === c ? 'on' : ''}" data-topic="${c}" aria-pressed="${activeTopic === c}"><b>${esc(labels[c].join(' · '))}</b><small>${sizes[c]} paper${sizes[c] === 1 ? '' : 's'}</small><div class="bar" style="width:${(sizes[c] / max) * 100}%"></div></button>`).join('');
  if (activeTopic == null) { topicPager.clear(); return; }
  const prof = profile();
  const list = papers.map((p, i) => i).filter((i) => topicCache.assign[i] === activeTopic)
    .sort((a, b) => (prof ? dot(prof, vecs[b]) - dot(prof, vecs[a]) : 0));
  let at = 0;
  topicPager.reset((n) => list.slice(at, (at += n)).map((i) => card(papers[i])), list.length);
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
  const id = b.closest('.paper').dataset.id, p = byId.get(id) || state.saved[id]?.paper, i = indexOf.get(id) ?? -1;
  if (!p) return;
  const act = b.dataset.act;
  const vec = i >= 0 && vecs[i] ? Array.from(vecs[i]) : (state.liked[id] || state.disliked[id])?.vec;
  if (act !== 'save' && !vec) { status('This paper is still being read; try again in a moment.'); return; }
  if (act === 'save') { if (state.saved[id]) delete state.saved[id]; else state.saved[id] = { paper: p, at: Date.now() }; }
  if (act === 'like') { delete state.disliked[id]; if (state.liked[id]) delete state.liked[id]; else state.liked[id] = { title: p.title, vec }; }
  if (act === 'dislike') { delete state.liked[id]; if (state.disliked[id]) delete state.disliked[id]; else state.disliked[id] = { title: p.title, vec }; }
  persist();
  if (act === 'save') { renderSaved(); b.classList.toggle('on'); b.textContent = state.saved[id] ? '🔖 Saved' : '🔖 Save'; renderProfileInfo(); return; }
  renderFeed({ keep: true }); renderProfileInfo();
});

// search (the only feature that always needs the model)
$('#searchForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = $('#q').value.trim(); if (!q) return;
  const btn = $('#searchForm button'); btn.disabled = true;
  try {
    if (!embedder) status('Loading the search model (about 23 MB, first time only)…');
    const [qv] = await embed([q]);
    const hits = papers.map((p, i) => ({ p, s: vecs[i] ? dot(qv, vecs[i]) : -1 })).sort((a, b) => b.s - a.s).slice(0, SEARCH_LIMIT);
    let at = 0;
    searchPager.reset((n) => hits.slice(at, (at += n)).map((h) => card(h.p, { score: h.s })), hits.length);
    status(`Top ${hits.length} matches for “${q}”.`);
  } catch (err) { status('⚠ ' + err.message); } finally { btn.disabled = false; }
});

// export
const bib = () => toBibFile(Object.values(state.saved).map((s) => s.paper));
$('#bib').addEventListener('click', () => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([bib()], { type: 'application/x-bibtex' })); a.download = 'arxiv-radar.bib'; a.click(); });
$('#copyBib').addEventListener('click', async () => { await navigator.clipboard.writeText(bib()); $('#copyBib').textContent = 'Copied ✓'; setTimeout(() => ($('#copyBib').textContent = 'Copy BibTeX'), 1500); });

// profile
$('#saveInterests').addEventListener('click', async () => {
  state.interests = $('#interests').value.split('\n').map((s) => s.trim()).filter(Boolean); persist();
  const cached = cachedInterestVecs(state.interests);
  if (cached) interestVecs = cached; else await embedInterests();
  document.querySelector('[data-tab=feed]').click();
  renderFeed(); renderProfileInfo(); topicCache && renderTopics();
  status('Feed updated for your interests.');
});
$('#resetFeedback').addEventListener('click', () => { if (!confirm('Clear all likes and dislikes?')) return; state.liked = {}; state.disliked = {}; persist(); renderFeed(); renderProfileInfo(); });

// tabs
document.querySelector('.tabs').addEventListener('click', (e) => {
  const b = e.target.closest('button[data-tab]'); if (!b) return;
  document.querySelectorAll('.tabs button').forEach((x) => { x.classList.toggle('on', x === b); x.setAttribute('aria-selected', x === b); });
  for (const t of ['feed', 'topics', 'search', 'saved', 'profile']) $(`#tab-${t}`).hidden = t !== b.dataset.tab;
  if (b.dataset.tab === 'topics') renderTopics();
  if (b.dataset.tab === 'search') $('#q').focus();
});

function status(t, frac) { $('#status').textContent = t; if (frac != null) { $('#prog').hidden = false; $('#prog').value = Math.min(1, frac); $('#prog').max = 1; } }
boot().catch((err) => status('⚠ ' + err.message));
window.__radar = { state, get papers() { return papers; }, get shown() { return feedPager.shown; } };
