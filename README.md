# 📡 arXiv Radar: a personalized daily paper feed

Hundreds of ML papers appear on arXiv every day. arXiv Radar reads them for you and ranks them against **your research interests and your feedback**: 👍 and 👎 retune the feed instantly. It groups the day's papers into **topics**, offers **semantic search**, and exports saved papers to **BibTeX**.

**Live:** https://kenkaneki132.github.io/arxiv-radar/

> **Inspiration:** "Spotify-style" hybrid recommenders, personalized content rankers and BERTopic-style topic modeling are classic advanced ML projects. arXiv Radar combines them in one tool I use for my own research on multi-agent LLM systems and RAG.

## Architecture

```
GitHub Action (daily cron) ── scripts/fetch_arxiv.py ──► data/papers.json (rolling 14-day window)
        stdlib only · paging · 3 s politeness delay · exponential backoff honouring Retry-After on 429/5xx
                                          │
                     static site (GitHub Pages) loads the JSON
                                          │
        all-MiniLM-L6-v2 embeddings computed in the browser, cached in IndexedDB (id + version)
                                          │
   profile = Rocchio(α·interests + β·liked − γ·disliked) ─► cosine + recency ─► MMR diversification
   topics  = spherical k-means on embeddings ─► c-TF-IDF labels (as in BERTopic)
```

The browser can't call the arXiv API directly because it doesn't send CORS headers, so the fetch is a scheduled **data pipeline** that publishes a static file. The ranking is fully client-side, so likes and interests never leave your device.

| Component | Technique |
|---|---|
| Personalization | **Rocchio relevance feedback** over sentence embeddings; ratings store their vectors so feedback survives papers aging out of the window |
| Diversity | **Maximal Marginal Relevance** (λ = 0.75), so the top 30 isn't ten variants of one idea |
| Freshness | small linear recency bonus |
| Explanations | each card says *why*: the closest interest phrase or liked paper |
| Topics | k-means (k ≈ √(n/3)) with k-means++ seeding, labeled by **class-based TF-IDF** |
| Export | arXiv-style `@misc` BibTeX with ASCII cite keys, TeX escaping and duplicate-key suffixes |

## Tests

```bash
python -m pytest -q tests      # 7 tests: Atom parsing, dedupe/versioning, window pruning, query encoding,
                               #          429 backoff + Retry-After, no retry on 404, generic User-Agent, end-to-end write
npm test                       # 11 tests: Rocchio, recency, MMR, ranking + exclusion, explanations, topics, BibTeX
```

Pipeline tests use a hand-written Atom fixture and a fake HTTP opener, so CI never hits the network. The backoff logic earned its keep on the first real run: arXiv answered `429 Rate exceeded` twice, and the fetcher waited 3 s and 6 s, then retrieved 200 papers.

## Run it on a new machine

**Requirements:** a recent Chrome or Edge (the browsers it was tested in), any static web server, and **Node.js 20+** for the tests. There is no `npm install`, no API key and no build step: the app is plain HTML and JavaScript, and it loads [transformers.js](https://github.com/huggingface/transformers.js) 3.8.1 from the jsDelivr CDN.

```bash
git clone https://github.com/kenkaneki132/arxiv-radar.git
cd arxiv-radar
npx serve .                 # or: python -m http.server 8080
# open the address it prints
npm test                    # 11 tests (node:test), zero dependencies
```

The feed itself is `data/papers.json`, so the page works without any model. Semantic search downloads a small embedding model on first use. Edit your interests in the **Interests** tab; everything you rate or save is stored in `localStorage` in your browser.

### Refresh the paper feed (optional)

`scripts/fetch_arxiv.py` uses only the Python 3.10+ standard library:

```bash
python scripts/fetch_arxiv.py --max 300 --days 14   # rewrites data/papers.json
pip install pytest && python -m pytest -q tests     # 7 tests for the fetcher (no network needed)
```

On GitHub, `.github/workflows/update-feed.yml` does this every morning at 06:30 UTC and commits the new feed, which redeploys the site.

**Deploy:** push to GitHub and set *Settings → Pages → Source: GitHub Actions*. `.github/workflows/pages.yml` runs the tests on every push and pull request and publishes the folder when they pass.

## License

MIT. Thank you to arXiv for use of its open access interoperability.
