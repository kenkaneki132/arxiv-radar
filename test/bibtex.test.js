import { test } from 'node:test';
import assert from 'node:assert/strict';
import { citeKey, toBibtex, toBibFile } from '../src/bibtex.js';

const P = { id: '2611.01234', title: 'The Supervisor Agent: 50% Fewer Errors & {More}', authors: ['Zoë Müller', 'Bo Sample'], published: '2026-11-24T18:30:00Z', primary: 'cs.MA', abs: 'https://arxiv.org/abs/2611.01234' };

test('citeKey uses ascii last name, year and first meaningful word', () => {
  assert.equal(citeKey(P), 'muller2026supervisor');
  assert.equal(citeKey({ title: 'On Things', published: '2025-01-01' }), 'anon2025things');
});

test('toBibtex escapes TeX specials and lists authors with "and"', () => {
  const b = toBibtex(P);
  assert.match(b, /^@misc\{muller2026supervisor,/);
  assert.ok(b.includes(String.raw`title         = {{The Supervisor Agent: 50\% Fewer Errors \& More}},`), b);
  assert.match(b, /author {8}= \{Zoë Müller and Bo Sample\},/);
  assert.match(b, /eprint {8}= \{2611\.01234\},/);
  assert.match(b, /primaryClass {2}= \{cs\.MA\},/);
});

test('toBibFile disambiguates duplicate keys', () => {
  const f = toBibFile([P, { ...P, id: '2611.09999' }]);
  assert.match(f, /@misc\{muller2026supervisor,/);
  assert.match(f, /@misc\{muller2026supervisorb,/);
});
