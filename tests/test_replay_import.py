import pandas as pd
import pytest

from quantscope.data.replay_import import import_raw_replay_csv


def test_raw_replay_import_keeps_unadjusted_prices_and_action_columns():
    source = ("Date,Open,High,Low,Close,Volume,Dividends,Stock Splits\n"
              "2024-01-02,100,102,99,101,1000,0,0\n"
              "2024-01-03,50,52,49,51,2000,0,2\n").encode()
    result = import_raw_replay_csv(source, "TEST.NS")
    assert result.Close.tolist() == [101, 51]
    assert result["Stock Splits"].tolist() == [0, 2]
    assert isinstance(result.index, pd.DatetimeIndex)


@pytest.mark.parametrize("source", [
    b"Date,Open,High,Low,Close,Volume\ninvalid,1,1,1,1,1\n",
    b"Date,Open,High,Low,Close,Volume\n2024-01-01,2,1,1,1,1\n",
    b"Date,Open,High,Low,Close,Volume\n2024-01-01,1,1,1,1,-1\n",
])
def test_raw_replay_import_rejects_bad_dates_bars_and_volume(source):
    with pytest.raises(ValueError):
        import_raw_replay_csv(source, "TEST.NS")


def test_raw_replay_import_rejects_oversized_upload():
    with pytest.raises(ValueError, match="10 MiB"):
        import_raw_replay_csv(b"x" * (10 * 1024 * 1024 + 1), "TEST.NS")


def test_raw_replay_import_rejects_nonfinite_corporate_actions():
    source = b"Date,Open,High,Low,Close,Volume,Dividends\n2024-01-02,1,1,1,1,1,inf\n"
    with pytest.raises(ValueError, match="action values"):
        import_raw_replay_csv(source, "TEST.NS")
