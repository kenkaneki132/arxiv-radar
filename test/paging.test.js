import { test } from 'node:test';
import assert from 'node:assert/strict';
import { dot, unit, mmr, mmrStream, rankStream, rankPapers, rocchio } from '../src/rank.js';
import { encodeVec, decodeVec } from '../src/vectors.js';
import { papersToEmbed, defaultsStale, serialize } from '../scripts/embed.mjs';
import { MODEL_TAG, DEFAULT_INTERESTS } from '../src/defaults.js';

// deterministic pseudo-random unit vectors
let seed = 7;
const rnd = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1;
const randUnit = (d = 384) => unit(Float32Array.from({ length: d }, rnd));

test('int8 transport keeps vectors and their similarities', () => {
  const vs = Array.from({ length: 20 }, () => randUnit());
  for (const v of vs) {
    const back = decodeVec(encodeVec(v));
    assert.equal(back.length, 384);
    assert.ok(dot(back, v) > 0.999, `cosine ${dot(back, v)}`);
    assert.ok(Math.abs(dot(back, back) - 1) < 1e-5);
  }
  // pairwise similarities barely move, so rankings built on them hold
  const a = decodeVec(encodeVec(vs[0])), b = decodeVec(encodeVec(vs[1]));
  assert.ok(Math.abs(dot(a, b) - dot(vs[0], vs[1])) < 0.01);
  assert.equal(encodeVec(vs[0]).length, 512);                     // 384 bytes in base64
});

test('mmrStream pages give exactly the order of picking everything at once', () => {
  const cands = Array.from({ length: 60 }, (_, i) => ({ id: i, vec: randUnit(32), score: 1 - i / 100 + rnd() * 0.05 }));
  const all = mmr(cands, 60).map((c) => c.id);
  const s = mmrStream(cands);
  const paged = [...s.next(10), ...s.next(10), ...s.next(25), ...s.next(100)].map((c) => c.id);
  assert.deepEqual(paged, all);
  assert.equal(s.remaining, 0);
  assert.deepEqual(s.next(5), []);
  assert.equal(new Set(paged).size, 60);                          // no repeats across pages
});

test('rankStream ranks the whole feed lazily and skips papers without vectors', () => {
  const now = Date.parse('2026-11-26T00:00:00Z');
  const papers = Array.from({ length: 40 }, (_, i) => ({ id: String(i), published: '2026-11-25T00:00:00Z' }));
  const vecs = papers.map(() => randUnit(16));
  vecs[3] = null;                                                 // not embedded yet
  const profile = rocchio({ interests: [vecs[0]] });
  const { stream, total } = rankStream(papers, vecs, profile, { now, exclude: new Set(['5']) });
  assert.equal(total, 38);
  const first = stream.next(10);
  assert.equal(first[0].paper.id, '0');                           // the interest itself ranks first
  const rest = stream.next(100);
  const ids = [...first, ...rest].map((r) => r.paper.id);
  assert.equal(ids.length, 38);
  assert.ok(!ids.includes('3') && !ids.includes('5'));
  // the first page is exactly what the old fixed-size ranking returned
  const old = rankPapers(papers, vecs, profile, { now, exclude: new Set(['5']), k: 10 });
  assert.deepEqual(first.map((r) => r.paper.id), old.map((r) => r.paper.id));
});

test('embed script only embeds what is new, and everything when the model changes', () => {
  const feed = { embedding: { model: MODEL_TAG }, papers: [{ id: 'a', vec: 'x' }, { id: 'b' }, { id: 'c', vec: 'y' }] };
  assert.deepEqual(papersToEmbed(feed), [1]);
  assert.deepEqual(papersToEmbed({ ...feed, embedding: { model: 'other@fp32' } }), [0, 1, 2]);
  assert.deepEqual(papersToEmbed({ papers: feed.papers }), [0, 1, 2]);           // never embedded before
  const ok = { embedding: { model: MODEL_TAG }, defaults: { interests: [...DEFAULT_INTERESTS], vecs: DEFAULT_INTERESTS.map(() => 'v') } };
  assert.equal(defaultsStale(ok), false);
  assert.equal(defaultsStale({ ...ok, defaults: { ...ok.defaults, interests: ['changed', ...DEFAULT_INTERESTS.slice(1)] } }), true);
  assert.equal(defaultsStale({ embedding: ok.embedding }), true);
});

test('serialized feed parses back, counts papers and keeps one paper per line', () => {
  const feed = { generated: 'now', categories: ['cs.CL'], days: 14, embedding: { model: MODEL_TAG }, count: 0, papers: [{ id: 'a', title: 'A "quoted" title' }, { id: 'b' }] };
  const text = serialize(feed);
  const back = JSON.parse(text);
  assert.equal(back.count, 2);
  assert.deepEqual(back.papers, feed.papers);
  assert.deepEqual(back.embedding, feed.embedding);
  assert.equal(text.split('\n').filter((l) => l.startsWith('{"id"')).length, 2);
});
