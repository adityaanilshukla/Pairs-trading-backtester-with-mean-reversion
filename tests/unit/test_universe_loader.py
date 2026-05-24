from datetime import date
from pathlib import Path

import pytest

from pairs.data.universe import resolve_universe


def test_resolve_universe_from_name(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs" / "universes"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "tiny.yml").write_text(
        "name: tiny\ntickers: [AAA, BBB]\ndate_range:\n  start: 2022-01-01\n  end: 2023-01-01\n"
    )
    cfg = resolve_universe("tiny", config_dir=cfg_dir)
    assert cfg.name == "tiny"
    assert cfg.tickers == ("AAA", "BBB")
    assert cfg.date_range.start == date(2022, 1, 1)


def test_resolve_universe_from_explicit_path(tmp_path: Path) -> None:
    path = tmp_path / "adhoc.yml"
    path.write_text(
        "name: adhoc\ntickers: [X, Y]\ndate_range:\n  start: 2023-01-01\n  end: 2024-01-01\n"
    )
    cfg = resolve_universe(str(path))
    assert cfg.name == "adhoc"


def test_resolve_universe_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_universe("does_not_exist", config_dir=tmp_path)
