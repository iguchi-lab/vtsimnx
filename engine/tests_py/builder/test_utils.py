import numpy as np
import pandas as pd
import pytest

import app.builder.utils as utils


# _expand_chain --------------------------------------------------------------
def test_expand_chain_basic():
    # 連鎖 "A->B->C" がセグメント ["A->B", "B->C"] に展開される
    assert utils._expand_chain("A->B->C") == ["A->B", "B->C"]


def test_expand_chain_trims_and_void_padding():
    # 前後のスペースは削除され、空要素は "void" でパディングされる
    assert utils._expand_chain("  A  ->  B  ") == ["A->B"]
    assert utils._expand_chain("->B->") == ["void->B", "B->void"]


def test_expand_chain_too_short_raises():
    # ノード1個以下はエラー
    with pytest.raises(ValueError):
        utils._expand_chain("A")


# _split_key_and_comment -----------------------------------------------------
def test_split_key_and_comment_basic():
    # "key||comment" を分割し、空白はトリムされる
    key, c = utils._split_key_and_comment(" AAA || BBB ")
    assert key == "AAA" and c == "BBB"


def test_split_key_and_comment_no_comment():
    # コメントが無ければ、キーのみを返す
    key, c = utils._split_key_and_comment("AAA")
    assert key == "AAA" and c == ""


# _split_compound_key --------------------------------------------------------
def test_split_compound_key_basic():
    # AND 条件の複合キー "A&&B&&C" を分割
    parts = utils._split_compound_key(" A && B && C ")
    assert parts == ["A", "B", "C"]


def test_split_compound_key_single():
    assert utils._split_compound_key("A") == ["A"]


# _normalize_timeseries_mapping / _append_with_comment ----------------------
def test_normalize_timeseries_mapping_pd_series_and_numpy_array():
    # pandas.Series / numpy.ndarray は list に正規化される
    d = {
        "s": pd.Series([1, 2, 3]),
        "a": np.array([4, 5]),
        "x": 10,
    }
    out = utils._normalize_timeseries_mapping(d)
    assert out["s"] == [1, 2, 3]
    assert out["a"] == [4, 5]
    assert out["x"] == 10


def test_append_with_comment_merges_and_normalizes():
    base = {"a": 1, "b": np.array([1, 2]), "c": pd.Series([3, 4])}
    # 上書き時に正規化が走ること
    out = utils._append_with_comment(base, b=pd.Series([9]), d="x")
    assert out["a"] == 1
    assert out["b"] == [9]
    assert out["c"] == [3, 4]
    assert out["d"] == "x"


# convert_numeric_values -----------------------------------------------------
def test_convert_numeric_values_array_and_bool_keys():
    # 文字列数値は数値化、数値配列は numpy.ndarray へ、bool_keys は True/False に
    data = {"arr": ["1", "2.5", "3e0"], "flag": "1"}
    out = utils.convert_numeric_values(data, bool_keys={"flag"})
    assert isinstance(out["arr"], np.ndarray)
    assert out["arr"].dtype.kind in ("i", "f")
    assert out["flag"] is True


def test_convert_numeric_values_nested_and_non_numeric_string():
    data = {
        "nested": ["1", "2", "x"],   # 数値と非数値が混在 → Python リストのまま
        "empty": [],
        "num_list": ["1", "2", "3"], # すべて数値 → numpy.ndarray
    }
    out = utils.convert_numeric_values(data)
    # 混在した場合でも、数値に変換可能な要素は数値化される（文字列のままにはならない）
    assert out["nested"] == [1, 2, "x"]
    assert out["empty"] == []
    assert isinstance(out["num_list"], np.ndarray)
    assert out["num_list"].tolist() == [1, 2, 3]


# convert_to_json_compatible -------------------------------------------------
def test_convert_to_json_compatible_basic():
    data = {"a": np.array([1, 2]), "b": np.float64(1.5), "c": np.bool_(True)}
    out = utils.convert_to_json_compatible(data)
    assert out == {"a": [1, 2], "b": 1.5, "c": True}


def test_convert_to_json_compatible_nested_list_and_scalars():
    data = {
        "list": [np.array([1, 2]), np.bool_(False), 3],
        "scalar_i": np.int64(10),
        "scalar_f": np.float32(2.5),
    }
    out = utils.convert_to_json_compatible(data)
    assert out["list"][0] == [1, 2]
    assert out["list"][1] is False
    assert out["scalar_i"] == 10
    assert out["scalar_f"] == 2.5


# ensure_timeseries ----------------------------------------------------------
def test_ensure_timeseries_from_list_and_array_and_scalar():
    assert utils.ensure_timeseries([1, 2, 3], length=3) == [1, 2, 3]
    assert utils.ensure_timeseries(np.array([4, 5]), length=2) == [4, 5]
    # スカラーは length 個に複製される
    assert utils.ensure_timeseries(7, length=3) == [7, 7, 7]


def test_ensure_timeseries_broadcasts_length_one():
    assert utils.ensure_timeseries([9], length=4) == [9, 9, 9, 9]
    assert utils.ensure_timeseries(np.array([2.5]), length=3) == [2.5, 2.5, 2.5]


def test_ensure_timeseries_0d_numpy_as_scalar():
    assert utils.ensure_timeseries(np.array(50.0), length=3) == [50.0, 50.0, 50.0]
    assert utils.ensure_timeseries(np.array(400), length=2) == [400, 400]


def test_ensure_timeseries_rejects_mismatched_length():
    with pytest.raises(ValueError, match="timeseries length mismatch"):
        utils.ensure_timeseries([1, 2], length=5)
    with pytest.raises(ValueError, match="timeseries length mismatch"):
        utils.ensure_timeseries([], length=3)
    with pytest.raises(ValueError, match="length must be positive"):
        utils.ensure_timeseries(1.0, length=0)


def test_normalize_optional_series_fill_and_mismatch():
    obj: dict = {}
    utils.normalize_optional_series(
        obj, "humidity_generation", length=3, default=0.0, fill_if_missing=True, element_type="number"
    )
    assert obj["humidity_generation"] == [0.0, 0.0, 0.0]

    obj2 = {"humidity_generation": [1.0, 2.0]}
    with pytest.raises(ValueError, match="timeseries length mismatch"):
        utils.normalize_optional_series(
            obj2, "humidity_generation", length=5, expand_scalars=True, element_type="number"
        )


def test_normalize_optional_series_rejects_non_numeric_and_non_bool_elements():
    bad_num = {"humidity_generation": ["invalid"]}
    with pytest.raises(ValueError, match="must be a number"):
        utils.normalize_optional_series(
            bad_num, "humidity_generation", length=1, element_type="number"
        )

    bad_str_num = {"x": ["0.01"]}
    with pytest.raises(ValueError, match="must be a number"):
        utils.normalize_optional_series(bad_str_num, "x", length=1, element_type="number")

    bad_enable = {"enable": [1]}
    with pytest.raises(ValueError, match="must be bool"):
        utils.normalize_optional_series(bad_enable, "enable", length=1, element_type="bool")




# Issue #202: builder 高速化（挙動不変の回帰テスト） ---------------------------
def _slow_coerce(seq, element_type):
    return [utils._coerce_series_element(x, element_type) for x in seq]


@pytest.mark.parametrize(
    "seq",
    [
        [1, 2, 3],
        [1.5, 2, np.float32(0.25), np.int64(4)],
        [np.float64(1.0), np.float64(2.0)],
        [10**30, 1.0],
        [],
    ],
)
def test_coerce_series_values_number_bulk_matches_elementwise(seq):
    fast = utils._coerce_series_values(seq, "number")
    slow = _slow_coerce(seq, "number")
    assert fast == slow
    assert all(type(x) is float for x in fast)


@pytest.mark.parametrize(
    "seq, msg",
    [
        ([1.0, True], "bool"),
        ([1.0, np.bool_(False)], "bool"),
        ([1.0, "2"], "str"),
        ([1.0, None], "NoneType"),
        ([1.0, float("nan")], "finite"),
        ([1.0, float("inf")], "finite"),
        ([1.0, np.float64("-inf")], "finite"),
        ([1.0, 10**400], "number"),
    ],
)
def test_coerce_series_values_number_error_cases_same_as_elementwise(seq, msg):
    # 一括変換でも不正値は要素ごと検査と同じ ValueError になる
    with pytest.raises((ValueError, OverflowError)) as slow_exc:
        _slow_coerce(seq, "number")
    with pytest.raises(type(slow_exc.value)) as fast_exc:
        utils._coerce_series_values(seq, "number")
    assert str(fast_exc.value) == str(slow_exc.value)


def test_coerce_series_values_bool_bulk_and_rejections():
    assert utils._coerce_series_values([True, np.bool_(False)], "bool") == [True, False]
    for bad in ([True, 1], [0, 1], ["True"]):
        with pytest.raises(ValueError):
            utils._coerce_series_values(bad, "bool")
    # element_type=None は素通し
    seq = [1, "a"]
    assert utils._coerce_series_values(seq, None) is seq


def test_convert_to_json_compatible_fast_path_returns_copy_and_equal():
    src = [1.0, 2, 3.5]
    out = utils.convert_to_json_compatible(src)
    assert out == src and out is not src
    # numpy スカラー混在は従来どおり Python 型へ変換される
    mixed = utils.convert_to_json_compatible([1.0, np.float64(2.0), np.int64(3), np.bool_(True)])
    assert mixed == [1.0, 2.0, 3, True]
    assert [type(x) for x in mixed] == [float, float, int, bool]
    nested = utils.convert_to_json_compatible({"a": (1, 2), "b": [np.array([1, 2]), {"c": [0.5]}]})
    assert nested == {"a": [1, 2], "b": [[1, 2], {"c": [0.5]}]}


def test_fast_deepcopy_matches_deepcopy_and_isolates():
    import copy

    shared = [1.0, 2.0, 3.0]
    src = {
        "a": shared,
        "b": shared,  # 共有参照は保持される
        "c": [{"x": [1, 2, {"y": "z"}]}, (1, [2])],
        "d": np.arange(3),
        "e": None,
    }
    out = utils.fast_deepcopy(src)
    ref = copy.deepcopy(src)
    assert out["c"] == ref["c"] and out["a"] == ref["a"]
    assert np.array_equal(out["d"], src["d"]) and out["d"] is not src["d"]
    assert out["a"] is out["b"] and out["a"] is not shared
    out["c"][0]["x"][2]["y"] = "changed"
    out["a"].append(9.9)
    assert src["c"][0]["x"][2]["y"] == "z" and shared == [1.0, 2.0, 3.0]


def test_validate_node_exists_accepts_list_or_key_set():
    from app.builder.validate_common import build_node_key_set, validate_node_exists

    nodes = [{"key": "A"}, {"key": "B"}, {"x": 1}, {"key": 3}]
    keys = build_node_key_set(nodes)
    assert keys == {"A", "B"}
    for cfg in (nodes[:2], keys):
        assert validate_node_exists("A", cfg, "ctx").is_valid
        res = validate_node_exists("Z", cfg, "ctx")
        assert not res.is_valid and res.errors == ["ctxのノード 'Z' が存在しません"]


def test_build_config_does_not_mutate_input():
    import copy

    from app.builder.builder import build_config_with_warnings

    raw = {
        "simulation": {"index": {"start": "2024-01-01", "end": "2024-01-01 02:00", "timestep": 3600, "length": 3}},
        "nodes": [{"key": "R", "t": [20, 21, 22]}, {"key": "O", "t": 5}],
        "thermal_branches": [{"key": "R->O", "conductance": 1.0}],
    }
    before = copy.deepcopy(raw)
    build_config_with_warnings(raw)
    assert raw == before
