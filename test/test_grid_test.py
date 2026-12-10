import pandas as pd

import grid_test


def test_load_fetches_once_then_reads_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(grid_test, "CACHE", tmp_path)
    calls = []

    def fetch():
        calls.append(1)
        return pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.date_range("2020-01-01", periods=2, tz="America/New_York"))

    first = grid_test.load("X_5y", fetch)
    second = grid_test.load("X_5y", fetch)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second)  # the timezone-aware index survives the round trip


def test_load_refuses_to_cache_an_empty_download(tmp_path, monkeypatch):
    monkeypatch.setattr(grid_test, "CACHE", tmp_path)
    try:
        grid_test.load("X_5y", pd.DataFrame)
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    assert not (tmp_path / "X_5y.pkl").exists()
