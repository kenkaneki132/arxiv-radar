// Shared by the browser app and scripts/embed.mjs, so paper vectors built in the daily job match the
// vectors the browser computes for search queries and custom interests.
export const MODEL = 'Xenova/all-MiniLM-L6-v2';
export const MODEL_DTYPE = 'q8';
export const MODEL_TAG = `${MODEL}@${MODEL_DTYPE}`;

export const DEFAULT_INTERESTS = [
  'multi-agent LLM systems and tool calling',
  'retrieval-augmented generation and reranking',
  'evaluating LLMs and agents',
  'LLM safety, guardrails and prompt injection',
  'efficient LLM inference and serving',
];

/** The text a paper is embedded from (title + start of the abstract). */
export const paperText = (p) => `${p.title}. ${String(p.summary || '').slice(0, 1200)}`;
