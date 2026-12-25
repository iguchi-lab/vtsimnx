from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vtsimnx.utils.jsonable import to_jsonable


def test_to_jsonable_handles_pandas_numpy_and_specials():
    s = pd.Series([1.0, np.nan, np.inf, -np.inf, 2.0])
    df = pd.DataFrame({"a": [1, 2], "b": [np.int64(3), np.float64(4.0)]})
    obj = {
        "series": s,
        "df": df,
        "dt": datetime(2026, 1, 2, 3, 4, 5),
        "path": Path("x/y/z.txt"),
        "arr": np.array([1, 2, 3]),
        "scalar_i": np.int64(7),
        "scalar_f": np.float64(8.5),
    }

    out = to_jsonable(obj)

    assert isinstance(out, dict)
    assert out["series"] == [1.0, None, None, None, 2.0]
    assert out["df"] == {"a": [1, 2], "b": [3, 4.0]}
    assert out["dt"] == "2026-01-02T03:04:05"
    assert out["path"] == str(Path("x/y/z.txt"))
    assert out["arr"] == [1, 2, 3]
    assert out["scalar_i"] == 7
    assert out["scalar_f"] == 8.5


def test_to_jsonable_rejects_scalar_nan_and_inf_with_path():
    with pytest.raises(ValueError, match=r"NaN.*\$\.x"):
        to_jsonable({"x": float("nan")})

    with pytest.raises(ValueError, match=r"Inf.*\$\.nested\.y"):
        to_jsonable({"nested": {"y": float("inf")}})

    with pytest.raises(ValueError, match=r"NaN.*\$"):
        to_jsonable(np.float64(np.nan))

    # 配列・Series 内は欠損として None に落とす（従来どおり）
    assert to_jsonable({"y": [1.0, float("inf"), 2.0]}) == {"y": [1.0, None, 2.0]}
    assert to_jsonable({"series": pd.Series([1.0, np.nan, 2.0])}) == {
        "series": [1.0, None, 2.0]
    }


def test_missing_datetime_in_payload():
    index = pd.DatetimeIndex(["2026-01-01", None], tz="UTC")
    expected = ["2026-01-01T00:00:00+00:00", None]
    assert to_jsonable(pd.NaT) is None
    assert to_jsonable({"index": index, "data": pd.DataFrame({"t": index})}) == {
        "index": expected,
        "data": {"t": expected},
    }


def test_to_jsonable_float_lists_match_elementwise_conversion():
    values = [0.1, -0.0, 1e300, 1e300, 5e-324]
    for source in (values, pd.Series(values), pd.Index(values), np.array(values)):
        out = to_jsonable({"a": source})["a"]
        assert out == values
        assert all(type(v) is float for v in out)
        assert str(out[1]) == "-0.0"
    # A finite list must be copied, not shared with the caller.
    assert to_jsonable(values) is not values
    # Lists that are not all finite floats keep their element types and gaps.
    assert to_jsonable([1.0, float("nan"), float("inf"), float("-inf")]) == [1.0, None, None, None]
    mixed = to_jsonable([1, 2.0, True, None])
    assert [type(v) for v in mixed] == [int, float, bool, type(None)]
    # The sum of these finite values overflows. They must still be kept as they are.
    assert to_jsonable([1.7e308, 1.7e308]) == [1.7e308, 1.7e308]
