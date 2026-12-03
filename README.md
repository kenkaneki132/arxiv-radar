# 📡 arXiv Radar: a personalized daily paper feed

Hundreds of ML papers appear on arXiv every day. arXiv Radar reads them for you and ranks them against **your research interests and your feedback**: 👍 and 👎 retune the feed instantly. It groups the day's papers into **topics**, offers **semantic search**, and exports saved papers to **BibTeX**.

**Live:** https://kenkaneki132.github.io/arxiv-radar/

> **Inspiration:** "Spotify-style" hybrid recommenders, personalized content rankers and BERTopic-style topic modeling are classic advanced ML projects. arXiv Radar combines them in one tool I use for my own research on multi-agent LLM systems and RAG.

## Architecture

```
GitHub Action (daily cron)
   scripts/fetch_arxiv.py ──► rolling 14-day window (stdlib only · paging · 3 s politeness delay ·
                              exponential backoff honouring Retry-After on 429/5xx)
   scripts/embed.mjs     ──► all-MiniLM-L6-v2 (q8, the same model the browser runs) embeds only papers
                              that are new or got a new version; vectors ship as int8 base64 in the JSON
                                          │
                     static site (GitHub Pages) loads data/papers.json
                                          │
   profile = Rocchio(α·interests + β·liked − γ·disliked) ─► cosine + recency ─► MMR, streamed 10 at a time
   topics  = spherical k-means on embeddings ─► c-TF-IDF labels (as in BERTopic)
   the model itself loads in the browser only for search or interests you edit
```

The browser can't call the arXiv API directly because it doesn't send CORS headers, so the fetch is a scheduled **data pipeline** that publishes a static file. The ranking is fully client-side, so likes and interests never leave your device.

| Component | Technique |
|---|---|
| Personalization | **Rocchio relevance feedback** over sentence embeddings; ratings store their vectors so feedback survives papers aging out of the window |
| Diversity | **Maximal Marginal Relevance** (λ = 0.75), so the first page isn't ten variants of one idea. MMR runs as a stream: each page picks the next 10 with O(n) work, in exactly the order a one-shot ranking would give |
| Loading | papers are embedded once a day in CI, not on every visitor's device. A first visit used to take **~130 s** (23 MB model download, then 1,000 abstracts embedded in the browser) before any paper appeared; now the ranked feed appears in **~0.3 s** once the JSON (~1.1 MB compressed) arrives. 10 papers show first and the next 10 load as you scroll |
| Freshness | small linear recency bonus |
| Explanations | each card says *why*: the closest interest phrase or liked paper |
| Topics | k-means (k ≈ √(n/3)) with k-means++ seeding, labeled by **class-based TF-IDF** |
| Export | arXiv-style `@misc` BibTeX with ASCII cite keys, TeX escaping and duplicate-key suffixes |

## Tests

```bash
python -m pytest -q tests      # 9 tests: Atom parsing, dedupe/versioning, window pruning, query encoding,
                               #          429 backoff + Retry-After, no retry on 404, generic User-Agent, end-to-end write,
                               #          vectors kept for unchanged papers, embedding metadata carried forward
npm test                       # 16 tests: Rocchio, recency, MMR, ranking + exclusion, explanations, topics, BibTeX,
                               #          paged MMR = one-shot MMR, int8 vector round-trip, what the embed step re-embeds
```

Pipeline tests use a hand-written Atom fixture and a fake HTTP opener, so CI never hits the network. The backoff logic earned its keep on the first real run: arXiv answered `429 Rate exceeded` twice, and the fetcher waited 3 s and 6 s, then retrieved 200 papers.

## Run it on a new machine

**Requirements:** a recent Chrome or Edge (the browsers it was tested in), any static web server, and **Node.js 20+** for the tests. There is no `npm install`, no API key and no build step: the app is plain HTML and JavaScript, and it loads [transformers.js](https://github.com/huggingface/transformers.js) 3.8.1 from the jsDelivr CDN.

```bash
git clone https://github.com/kenkaneki132/arxiv-radar.git
cd arxiv-radar
npx serve .                 # or: python -m http.server 8080
# open the address it prints
npm test                    # 16 tests (node:test), no install needed
```

The feed itself is `data/papers.json`, which already carries every paper's embedding, so the page ranks the feed without any model. Semantic search, and interests you edit, download a small embedding model (about 23 MB) on first use. Edit your interests in the **Interests** tab; everything you rate or save is stored in `localStorage` in your browser.

### Refresh the paper feed (optional)

`scripts/fetch_arxiv.py` uses only the Python 3.10+ standard library; `scripts/embed.mjs` needs Node.js 20+:

```bash
python scripts/fetch_arxiv.py --max 300 --days 14   # rewrites data/papers.json, keeping vectors of unchanged papers
npm install && npm run embed                         # embeds the new papers (one-time ~23 MB model download)
pip install pytest && python -m pytest -q tests     # 9 tests for the fetcher (no network needed)
```

On GitHub, `.github/workflows/update-feed.yml` does both every morning at 06:30 UTC and commits the new feed, which redeploys the site.

**Deploy:** push to GitHub and set *Settings → Pages → Source: GitHub Actions*. `.github/workflows/pages.yml` runs the tests on every push and pull request and publishes the folder when they pass.

## License

MIT. Thank you to arXiv for use of its open access interoperability.
