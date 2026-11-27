// BibTeX export for saved papers (arXiv @misc style, as recommended by arXiv).

const ascii = (s) => s.normalize('NFKD').replace(/[\u0300-\u036f]/g, '');
const escapeTex = (s) => s.replace(/([&%$#_])/g, '\\$1').replace(/[{}]/g, '');

/** Citation key like `oberoi2026shepherd`: first author's last name + year + first meaningful title word. */
export function citeKey(p) {
  const last = ascii((p.authors?.[0] || 'anon').split(/\s+/).pop()).toLowerCase().replace(/[^a-z]/g, '') || 'anon';
  const year = (p.published || '').slice(0, 4) || 'nd';
  const word = (ascii(p.title || '').toLowerCase().match(/[a-z]+/g) || []).find((w) => !['a', 'an', 'the', 'on', 'of', 'towards', 'toward'].includes(w)) || 'paper';
  return `${last}${year}${word}`;
}

export function toBibtex(p) {
  return [
    `@misc{${citeKey(p)},`,
    `  title         = {{${escapeTex(p.title)}}},`,
    `  author        = {${p.authors.map(escapeTex).join(' and ')}},`,
    `  year          = {${p.published.slice(0, 4)}},`,
    `  eprint        = {${p.id}},`,
    `  archivePrefix = {arXiv},`,
    `  primaryClass  = {${p.primary}},`,
    `  url           = {${p.abs}}`,
    '}',
  ].join('\n');
}

/** Many entries; duplicate keys get a/b/c suffixes so the .bib file compiles. */
export function toBibFile(papers) {
  const seen = new Map();
  return papers.map((p) => {
    const base = citeKey(p), n = seen.get(base) || 0;
    seen.set(base, n + 1);
    const entry = toBibtex(p);
    return n ? entry.replace(`@misc{${base},`, `@misc{${base}${String.fromCharCode(97 + n)},`) : entry;
  }).join('\n\n') + '\n';
}
