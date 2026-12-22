"""The full build reproduces the blessed copy byte for byte, and itself twice in a row."""

import filecmp

import pytest

from benchmark_data import config
from benchmark_data.build import build

pytestmark = pytest.mark.skipif(
    not list((config.FEED_DIR / "seal").glob("*.html")),
    reason="SEAL pages absent (fresh clone): run `python -m benchmark_data refresh`",
)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("build")
    build(out_dir=out, views_dir=out / "views")
    return out


def test_build_matches_expected(built):
    for f in config.TABLE_FILES:
        assert filecmp.cmp(built / f, config.EXPECTED_DIR / f, shallow=False), f"{f} != expected"
    for f in config.VIEW_FILES:
        assert filecmp.cmp(built / "views" / f, config.EXPECTED_VIEWS_DIR / f, shallow=False), f


def test_build_is_deterministic(built, tmp_path):
    build(out_dir=tmp_path, views_dir=tmp_path / "views")
    for f in config.TABLE_FILES:
        assert filecmp.cmp(built / f, tmp_path / f, shallow=False), f"{f} not deterministic"
    for f in config.VIEW_FILES:
        assert filecmp.cmp(built / "views" / f, tmp_path / "views" / f, shallow=False), f
