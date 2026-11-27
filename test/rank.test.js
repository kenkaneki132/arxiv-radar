import { test } from 'node:test';
import assert from 'node:assert/strict';
import { dot, unit, rocchio, recency, mmr, rankPapers, explain, terms, kmeans, topicLabels } from '../src/rank.js';

const e = (...xs) => unit(Float32Array.from(xs));
const AGENTS = e(1, 0, 0, 0), RAG = e(0, 1, 0, 0), VISION = e(0, 0, 1, 0), ROBOT = e(0, 0, 0, 1);

test('rocchio blends interests, likes and dislikes', () => {
  const p = rocchio({ interests: [AGENTS], liked: [RAG], disliked: [VISION] });
  assert.ok(dot(p, AGENTS) > dot(p, RAG));          // α > β
  assert.ok(dot(p, RAG) > 0);
  assert.ok(dot(p, VISION) < 0);                     // pushed away from disliked
  assert.ok(Math.abs(dot(p, p) - 1) < 1e-6);
  assert.equal(rocchio({}), null);
});

test('recency bonus decays to zero', () => {
  const now = Date.parse('2026-11-26T00:00:00Z');
  assert.ok(recency('2026-11-26T00:00:00Z', now) > recency('2026-11-22T00:00:00Z', now));
  assert.equal(recency('2026-11-01T00:00:00Z', now), 0);
});

test('mmr avoids redundant picks', () => {
  const near = e(1, 0.05, 0, 0);
  const cands = [{ id: 'a', vec: AGENTS, score: 0.9 }, { id: 'a2', vec: near, score: 0.89 }, { id: 'r', vec: RAG, score: 0.7 }];
  assert.deepEqual(mmr(cands, 2, 0.5).map((c) => c.id), ['a', 'r']);
  assert.deepEqual(mmr(cands, 2, 1).map((c) => c.id), ['a', 'a2']);      // λ=1 → pure relevance
});

const papers = [
  { id: '1', title: 'Supervisor agents', published: '2026-11-25T00:00:00Z' },
  { id: '2', title: 'Hybrid retrieval', published: '2026-11-25T00:00:00Z' },
  { id: '3', title: 'Image segmentation', published: '2026-11-25T00:00:00Z' },
  { id: '4', title: 'Robot grasping', published: '2026-11-25T00:00:00Z' },
];
const vecs = [AGENTS, RAG, VISION, ROBOT];

test('rankPapers orders by profile and excludes rated papers', () => {
  const profile = rocchio({ interests: [AGENTS, RAG] });
  const r = rankPapers(papers, vecs, profile, { now: Date.parse('2026-11-26T00:00:00Z'), diversify: false, k: 4 });
  assert.deepEqual(r.slice(0, 2).map((x) => x.paper.id).sort(), ['1', '2']);
  const r2 = rankPapers(papers, vecs, profile, { exclude: new Set(['1']), diversify: false, k: 4 });
  assert.ok(!r2.some((x) => x.paper.id === '1'));
});

test('explain names the closest interest or liked paper', () => {
  assert.match(explain(RAG, { interests: ['agents', 'retrieval'], interestVecs: [AGENTS, RAG] }), /retrieval/);
  assert.match(explain(VISION, { interests: ['agents'], interestVecs: [AGENTS], liked: [{ title: 'Seg paper' }], likedVecs: [VISION] }), /Seg paper/);
  assert.equal(explain(RAG, {}), '');
});

test('terms drop stop words and short tokens', () => {
  assert.deepEqual(terms('We propose a novel retrieval-augmented model for LLM agents'), ['novel', 'retrieval-augmented', 'llm', 'agents']);
});

test('kmeans + c-TF-IDF produce distinct, meaningful topic labels', () => {
  const texts = [
    'multi-agent planning with tool calling agents', 'agents coordinate tool calling and planning', 'llm agents planning tools',
    'dense retrieval reranking benchmark', 'retrieval augmented generation reranking', 'hybrid retrieval with reranking',
  ];
  const v = [e(1, 0.1, 0, 0), e(0.9, 0.1, 0, 0), e(1, 0, 0.1, 0), e(0, 1, 0, 0.1), e(0.1, 1, 0, 0), e(0, 0.9, 0.1, 0)];
  const assign = kmeans(v, 2);
  assert.equal(new Set(assign.slice(0, 3)).size, 1);
  assert.equal(new Set(assign.slice(3)).size, 1);
  assert.notEqual(assign[0], assign[3]);
  const labels = topicLabels(texts, assign, 2);
  const agentTopic = labels[assign[0]], ragTopic = labels[assign[3]];
  assert.ok(agentTopic.some((w) => ['agents', 'planning', 'tool', 'calling'].includes(w)), JSON.stringify(agentTopic));
  assert.ok(ragTopic.includes('reranking') || ragTopic.includes('retrieval'), JSON.stringify(ragTopic));
});

test('explain prefers the interest whose distinctive words appear in the paper', () => {
  // embeddings nearly tied: the lexical overlap decides
  const v = e(1, 1, 0, 0);
  const ctx = { interests: ['efficient LLM inference and serving', 'LLM safety, guardrails and prompt injection'], interestVecs: [e(1, 0.98, 0, 0), e(0.98, 1, 0, 0)] };
  assert.match(explain(v, { ...ctx, text: 'A training-free defense against indirect prompt injection attacks on LLM agents' }), /prompt injection/);
  assert.match(explain(v, { ...ctx, text: 'Speculative decoding for efficient inference and serving' }), /inference and serving/);
});
