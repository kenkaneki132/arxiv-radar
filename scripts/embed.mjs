#!/usr/bin/env node
// Embeds feed papers (and the default interests) with the same model and quantization as the browser,
// so visitors never compute paper embeddings themselves: the site can rank the feed the moment the JSON
// arrives. Runs after scripts/fetch_arxiv.py in the daily workflow. Only papers without a vector are
// embedded; fetch_arxiv.py keeps vectors of unchanged paper versions.
//
//   node scripts/embed.mjs [data/papers.json]
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, join } from 'node:path';
import { DEFAULT_INTERESTS, MODEL, MODEL_DTYPE, MODEL_TAG, paperText } from '../src/defaults.js';
import { encodeVec } from '../src/vectors.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');

/** Indexes of papers that need a vector: all of them if the model changed, else those without one. */
export function papersToEmbed(feed, tag = MODEL_TAG) {
  const stale = feed.embedding?.model !== tag;
  return feed.papers.flatMap((p, i) => (stale || !p.vec ? [i] : []));
}

/** True when the shipped default-interest vectors are missing or were built for another list or model. */
export function defaultsStale(feed, tag = MODEL_TAG, interests = DEFAULT_INTERESTS) {
  const d = feed.defaults;
  return feed.embedding?.model !== tag || !d || d.vecs?.length !== interests.length
    || interests.some((t, i) => d.interests?.[i] !== t);
}

/** One paper per line keeps the daily git diff readable. */
export function serialize(feed) {
  const { papers, ...rest } = feed;
  const head = JSON.stringify({ ...rest, count: papers.length });
  return `${head.slice(0, -1)},"papers":[\n${papers.map((p) => JSON.stringify(p)).join(',\n')}\n]}\n`;
}

async function main(file = join(ROOT, 'data', 'papers.json')) {
  const feed = JSON.parse(readFileSync(file, 'utf8'));
  const todo = papersToEmbed(feed);
  const redoDefaults = defaultsStale(feed);
  if (!todo.length && !redoDefaults) {
    writeFileSync(file, serialize(feed));                              // same one-paper-per-line layout every day
    console.log(`all ${feed.papers.length} papers already embedded`);
    return;
  }

  const { pipeline, env } = await import('@huggingface/transformers');
  env.cacheDir = join(ROOT, '.cache', 'transformers');                 // cached between workflow runs
  const extractor = await pipeline('feature-extraction', MODEL, { dtype: MODEL_DTYPE });
  const embed = async (texts) => {
    const out = await extractor(texts, { pooling: 'mean', normalize: true });
    const d = out.dims[1];
    return texts.map((_, i) => out.data.slice(i * d, (i + 1) * d));
  };

  const t0 = Date.now();
  for (let b = 0; b < todo.length; b += 32) {
    const batch = todo.slice(b, b + 32);
    const vecs = await embed(batch.map((i) => paperText(feed.papers[i])));
    batch.forEach((i, j) => { feed.papers[i].vec = encodeVec(vecs[j]); });
    if ((b / 32) % 5 === 0) console.log(`embedded ${Math.min(b + 32, todo.length)} / ${todo.length}`);
  }
  feed.defaults = { interests: DEFAULT_INTERESTS, vecs: (await embed(DEFAULT_INTERESTS)).map(encodeVec) };
  feed.embedding = { model: MODEL_TAG, dim: 384, encoding: 'int8-base64' };
  writeFileSync(file, serialize(feed));
  console.log(`embedded ${todo.length} papers in ${((Date.now() - t0) / 1000).toFixed(1)}s; feed has ${feed.papers.length}`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main(process.argv[2]).catch((e) => { console.error(e); process.exit(1); });
}
