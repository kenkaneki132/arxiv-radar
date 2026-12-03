"""Pipeline tests: no network (fixtures + fake opener). Run: python -m pytest -q tests"""

import io
import json
import sys
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fetch_arxiv as fa  # noqa: E402

XML = (Path(__file__).parent / "fixture_atom.xml").read_text(encoding="utf-8")
NOW = datetime(2026, 11, 26, tzinfo=timezone.utc)


def test_parse_atom_extracts_clean_fields():
    p = fa.parse_atom(XML)
    assert [x["id"] for x in p] == ["2611.01234", "2611.05678", "2610.99999"]
    first = p[0]
    assert first["version"] == 2
    assert first["title"] == "Supervisor Agents with Validated Memory"          # whitespace collapsed
    assert first["summary"].startswith("We study multi-agent LLM systems")
    assert first["authors"] == ["Ada Example", "Bo Sample"]
    assert first["primary"] == "cs.MA" and first["categories"] == ["cs.MA", "cs.CL"]
    assert first["abs"] == "https://arxiv.org/abs/2611.01234"
    assert p[2]["primary"] == "cs.LG"                                            # falls back to first category


def test_merge_dedupes_keeps_newest_version_and_prunes_window():
    papers = fa.parse_atom(XML)
    old_v1 = dict(papers[0], version=1, title="Old title")
    merged = fa.merge([old_v1], papers, days=14, now=NOW)
    assert [p["id"] for p in merged] == ["2611.01234", "2611.05678"]           # 2610.99999 is too old
    assert merged[0]["title"] == "Supervisor Agents with Validated Memory"
    # an older version arriving later must not overwrite a newer one
    again = fa.merge(merged, [old_v1], days=14, now=NOW)
    assert again[0]["version"] == 2


def test_build_query_encodes_categories_and_paging():
    url = fa.build_query(["cs.CL", "cs.MA"], start=100, max_results=50)
    assert "search_query=cat%3Acs.CL+OR+cat%3Acs.MA" in url
    assert "start=100" in url and "max_results=50" in url and "sortBy=submittedDate" in url


class FakeResp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): self.close()


def _http_error(code, retry_after=None):
    headers = {"Retry-After": retry_after} if retry_after else {}
    return urllib.error.HTTPError("u", code, "err", headers, None)


def test_fetch_retries_429_with_backoff_and_retry_after():
    calls, sleeps = [], []
    responses = [_http_error(429, "7"), _http_error(503), FakeResp(b"ok")]

    def opener(req, timeout):
        calls.append(req.full_url)
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    assert fa.fetch("http://x", opener=opener, base_delay=3, sleep=sleeps.append) == "ok"
    assert len(calls) == 3
    assert sleeps == [7.0, 6.0]          # Retry-After honoured, then 3 * 2**1


def test_fetch_gives_up_and_does_not_retry_client_errors():
    def always_429(req, timeout): raise _http_error(429)
    with pytest.raises(urllib.error.HTTPError):
        fa.fetch("http://x", opener=always_429, retries=2, sleep=lambda s: None)

    calls = []
    def not_found(req, timeout):
        calls.append(1); raise _http_error(404)
    with pytest.raises(urllib.error.HTTPError):
        fa.fetch("http://x", opener=not_found, sleep=lambda s: None)
    assert len(calls) == 1


def test_fetch_sends_a_generic_user_agent():
    seen = {}
    def opener(req, timeout):
        seen["ua"] = req.get_header("User-agent"); return FakeResp(b"ok")
    fa.fetch("http://x", opener=opener)
    assert seen["ua"].startswith("arxiv-radar/")
    assert "@" not in seen["ua"]                                                 # no personal contact info


def test_main_writes_feed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(fa, "fetch", lambda url: XML)
    monkeypatch.setattr(fa.time, "sleep", lambda s: None)
    original_merge = fa.merge
    monkeypatch.setattr(fa, "merge", lambda e, n, days: original_merge(e, n, days=days, now=NOW))   # pin "now"
    out = tmp_path / "papers.json"
    assert fa.main(["--max", "100", "--page", "100", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["count"] == len(data["papers"]) == 2
    assert data["categories"] == fa.CATEGORIES


def test_merge_keeps_embedding_of_unchanged_version_and_drops_it_on_new_version():
    papers = fa.parse_atom(XML)
    stored = [dict(p, vec="AAEC") for p in papers]
    again = fa.merge(stored, papers, days=14, now=NOW)
    assert all(p.get("vec") == "AAEC" for p in again)                          # re-fetched, same version
    newer = [dict(papers[0], version=papers[0]["version"] + 1)]
    bumped = fa.merge(stored, newer, days=14, now=NOW)
    assert "vec" not in next(p for p in bumped if p["id"] == papers[0]["id"])  # new version gets re-embedded


def test_main_carries_embedding_metadata_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(fa, "fetch", lambda url: XML)
    monkeypatch.setattr(fa.time, "sleep", lambda s: None)
    original_merge = fa.merge
    monkeypatch.setattr(fa, "merge", lambda e, n, days: original_merge(e, n, days=days, now=NOW))
    out = tmp_path / "papers.json"
    prev = {"embedding": {"model": "m@q8"}, "defaults": {"interests": ["x"], "vecs": ["AA=="]},
            "papers": [dict(p, vec="AAEC") for p in fa.parse_atom(XML)]}
    out.write_text(json.dumps(prev), encoding="utf-8")
    assert fa.main(["--max", "100", "--page", "100", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["embedding"] == {"model": "m@q8"} and data["defaults"]["interests"] == ["x"]
    assert all(p["vec"] == "AAEC" for p in data["papers"])
