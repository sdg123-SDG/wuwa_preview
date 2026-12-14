"""Validate rendered Markdown, all internal paths and every linked original frame through the loopback project service."""

from reportbase3 import *
from html.parser import HTMLParser
from urllib.parse import quote
from http.client import HTTPConnection
from concurrent.futures import ThreadPoolExecutor
import docs_api, argparse


class Index(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.tables = 0
        self.rows = []
        self.inrow = False

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.append(dict(attrs)["href"])
        if tag == "table":
            self.tables += 1
            self.rows.append([])
        if tag == "tr":
            self.rows[-1].append(0)
        if tag in ("th", "td"):
            self.rows[-1][-1] += 1


def fetch(url):
    assert url.startswith("/frame/") or url.startswith("/docs")
    conn = HTTPConnection("127.0.0.1", 8791, timeout=20.0)
    try:
        conn.request("GET", quote(url, safe="/."), headers={"Connection": "close"})
        resp = conn.getresponse()
        assert resp.status == 200, (url, resp.status)
        body = resp.read()
        assert len(body) > 50
        return body
    finally:
        conn.close()


def frame_file(url):
    match = re.fullmatch(r"/frame/(3\.[0-8])/(\d+)\.jpg", url)
    assert match, url
    v, s = match.groups()
    p = DATA / "frames" / v / f"t_{int(s):06d}.jpg"
    assert p.is_file() and p.stat().st_size > 50
    return p


def frame_verify(url):
    p = frame_file(url)
    body = fetch(url)
    digest = hashlib.sha256(body).hexdigest()
    assert body[:2] == b"\xff\xd8" and digest == sha(p), (url, len(body), p.stat().st_size)
    return url, digest


def check(live=False):
    all_frames = set()
    stats = {}
    pages = {"/docs/" + page(k) for k in NAMES}
    if live:
        idx = Index()
        idx.feed(fetch("/docs").decode())
        assert pages <= set(idx.links)
    for key in NAMES:
        path = D / page(key)
        text = path.read_text()
        assert text.startswith("# ") and text.count("\x60\x60\x60") % 2 == 0
        assert not any(
            s in text for s in ("\ufffd", "NaN", "nan|", "None", "{f(", "__PAYLOAD__", "undefined")
        )
        rendered = docs_api.md_to_html(text)
        url = "/docs/" + page(key)
        if live:
            assert sha(path) == sha(PROJECT / "docs" / page(key))
            served = fetch(url).decode("utf-8")
            assert rendered in served, (key, len(rendered), len(served))
        menu = Index()
        menu.feed(rendered)
        assert all(len(t) >= 2 and len(set(t)) == 1 and min(t) > 1 for t in menu.rows), key
        assert (pages - {url}) <= set(menu.links)
        table_count = sum(1 for s in text.splitlines() if s.startswith("| --- |"))
        assert table_count == menu.tables
        frames = [l for l in menu.links if l.startswith("/frame/")]
        assert all(l in pages or l in frames or l.startswith("https://") for l in menu.links)
        assert len(frames) == text.count("](/frame/")
        if key == "review":
            assert len(frames) == 339 + 76
        if key == "gallery":
            expected = {
                m["frame"]
                for v in VERS
                for r in read(ROOT / f"ordered/v{v}/chapters.json")
                for m in r["images"]
            }
            assert (
                len(frames) == len(set(frames)) == 1521
                and set(frames) == expected
                and menu.tables == 9
            )
        if key == "main":
            assert all(
                x in rendered for x in ("1,014", "0.5654", "0.3493", "0.3706", "0.3440", "0.2809")
            )
        all_frames.update(frames)
        stats[key] = dict(
            tables=menu.tables,
            links=len(menu.links),
            frames=len(frames),
            different=len(set(frames)),
            sha=sha(path),
        )
    result = dict(
        pages=len(stats),
        endpoints=stats,
        distinct=len(all_frames),
        links=sum(x["frames"] for x in stats.values()),
        mode="service" if live else "render",
    )
    if live:
        with ThreadPoolExecutor(4) as pool:
            digests = dict(pool.map(frame_verify, sorted(all_frames)))
        assert len(digests) == len(all_frames)
        dump(ROOT / "verification/frame_service_sha.json", digests, True)
    else:
        for url in all_frames:
            frame_file(url)
    dump(ROOT / "verification" / ("service.json" if live else "render.json"), result, True)
    print(
        result["mode"],
        result["pages"],
        "pages",
        result["links"],
        "links",
        result["distinct"],
        "distinct project frames",
    )


if __name__ == "__main__":
    check("--live" in sys.argv)
