"""
Fetch recent arXiv papers for a set of categories and maintain a rolling JSON feed.

    python scripts/fetch_arxiv.py --max 300 --days 14

Runs daily in GitHub Actions (.github/workflows/update-feed.yml); the static site reads data/papers.json.
Standard library only. Polite to the API: one request per page, 3 s between pages, exponential backoff
on 429/5xx that honours Retry-After.
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

API = "https://export.arxiv.org/api/query"
CATEGORIES = ["cs.CL", "cs.AI", "cs.LG", "cs.IR", "cs.MA"]
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
OUT = Path(__file__).resolve().parents[1] / "data" / "papers.json"
USER_AGENT = "arxiv-radar/1.0 (personal paper recommender)"


def build_query(categories, start=0, max_results=100):
    q = " OR ".join(f"cat:{c}" for c in categories)
    return API + "?" + urllib.parse.urlencode({
        "search_query": q, "sortBy": "submittedDate", "sortOrder": "descending",
        "start": start, "max_results": max_results,
    })


def _text(el, path):
    found = el.find(path, NS)
    return re.sub(r"\s+", " ", found.text).strip() if found is not None and found.text else ""


def parse_atom(xml_text):
    """Parses an arXiv Atom response into plain dicts."""
    root = ET.fromstring(xml_text)
    papers = []
    for e in root.findall("a:entry", NS):
        url = _text(e, "a:id")                                   # e.g. http://arxiv.org/abs/2611.01234v2
        m = re.search(r"abs/(.+?)(v(\d+))?$", url)
        if not m:
            continue
        pid, version = m.group(1), int(m.group(3) or 1)
        cats = [c.get("term") for c in e.findall("a:category", NS) if c.get("term")]
        primary = e.find("arxiv:primary_category", NS)
        papers.append({
            "id": pid,
            "version": version,
            "title": _text(e, "a:title"),
            "summary": _text(e, "a:summary"),
            "authors": [_text(a, "a:name") for a in e.findall("a:author", NS)],
            "categories": cats,
            "primary": primary.get("term") if primary is not None else (cats[0] if cats else ""),
            "published": _text(e, "a:published"),
            "updated": _text(e, "a:updated"),
            "abs": f"https://arxiv.org/abs/{pid}",
            "pdf": f"https://arxiv.org/pdf/{pid}",
        })
    return papers


def merge(existing, new, days=14, now=None):
    """Dedupes by id (keeping the newest version and any embedding of an unchanged version), drops papers
    older than `days`, sorts newest first."""
    now = now or datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    by_id = {p["id"]: p for p in existing}
    for p in new:
        old = by_id.get(p["id"])
        if old is None or p["version"] > old["version"]:
            by_id[p["id"]] = p
        elif p["version"] == old["version"]:
            # same paper version: take fresh metadata but keep its embedding (scripts/embed.mjs only embeds new ones)
            by_id[p["id"]] = {**p, **({"vec": old["vec"]} if "vec" in old else {})}
    keep = [p for p in by_id.values() if _parse_time(p["published"]) >= cutoff]
    return sorted(keep, key=lambda p: (p["published"], p["id"]), reverse=True)


def _parse_time(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def fetch(url, opener=urllib.request.urlopen, retries=5, base_delay=3.0, sleep=time.sleep):
    """GET with exponential backoff on 429 and 5xx; honours Retry-After when present."""
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with opener(req, timeout=60) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
            retry_after = e.headers.get("Retry-After") if e.headers else None
            delay = float(retry_after) if retry_after and retry_after.isdigit() else base_delay * (2 ** attempt)
            print(f"HTTP {e.code}; retrying in {delay:.0f}s", file=sys.stderr)
            sleep(delay)
        except urllib.error.URLError:
            if attempt == retries:
                raise
            sleep(base_delay * (2 ** attempt))
    raise RuntimeError("unreachable")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=300)
    ap.add_argument("--page", type=int, default=100)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)

    out = Path(args.out)
    previous = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    existing = previous.get("papers", [])
    fetched = []
    for start in range(0, args.max, args.page):
        page = parse_atom(fetch(build_query(CATEGORIES, start, args.page)))
        fetched += page
        if len(page) < args.page:
            break
        time.sleep(3)                                            # arXiv API etiquette
    papers = merge(existing, fetched, days=args.days)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "categories": CATEGORIES, "days": args.days,
        **{k: previous[k] for k in ("embedding", "defaults") if k in previous},   # written by scripts/embed.mjs
        "count": len(papers), "papers": papers,
    }, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"fetched {len(fetched)}, feed now has {len(papers)} papers -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
