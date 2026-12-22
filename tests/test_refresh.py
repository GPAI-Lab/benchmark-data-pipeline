"""The refresh never replaces a good SEAL page by one the build could not read."""
import json
from pathlib import Path

import pytest

from benchmark_data import refresh
from benchmark_data.sources.seal import SEAL_SPEC, SEAL_TABLE, seal_entries

GOOD = (b'<script>self.__next_f.push([1, "{\\"entries\\": '
        b'[{\\"model\\": \\"m\\", \\"score\\": 50}]}"])</script>')
EMPTY = b"<html><body>Temporarily unavailable</body></html>"


class _Response:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.data


@pytest.mark.parametrize("served, kept", [(EMPTY, True), (GOOD, False)])
def test_a_page_without_entries_keeps_the_old_one(tmp_path, monkeypatch, served, kept):
    monkeypatch.setattr(refresh, "SEAL_SPEC", {"board": "Board"})
    monkeypatch.setattr(refresh.urllib.request, "urlopen", lambda request: _Response(served))
    (tmp_path / "seal").mkdir()
    page = tmp_path / "seal/board.html"
    page.write_bytes(b"previous page")
    key = "0_input/feed/seal/board.html"
    (tmp_path / "provenance.json").write_text(json.dumps({key: {"sha256": "previous"}}))
    r = refresh.Refresher(tmp_path)
    r.seal()
    assert page.read_bytes() == (b"previous page" if kept else GOOD)
    assert (r.provenance[key]["sha256"] == "previous") == kept


def test_every_page_in_place_would_pass_the_check():
    """Otherwise the refresh would silently freeze that board."""
    pages = {p.stem: p for p in Path(refresh.config.FEED_DIR, "seal").glob("*.html")}
    if not pages:
        pytest.skip("SEAL pages absent (fresh clone)")
    assert [slug for slug in SEAL_SPEC if slug in pages
            and not seal_entries(pages[slug].read_text(), SEAL_TABLE.get(slug))] == []
