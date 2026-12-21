from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causilo_db import core
from causilo_db.core import CausiloDBError, infer_task, predict_frame

from .fakes import FakeCausilo


def table(n=60, blank_from=40):
    return pd.DataFrame({
        "cement": np.arange(n, dtype=float) * 3 + 100,
        "grade": ["a" if i % 2 else "b" for i in range(n)],
        "strength": [None if i >= blank_from else 20.0 + i * 0.7 for i in range(n)],
        "churn": [None if i >= blank_from else int(i % 3 == 0) for i in range(n)],
    })


def test_task_is_inferred():
    assert infer_task(pd.Series([1.5, 2.25, 3.0])) == "reg"
    assert infer_task(pd.Series([0, 1, 1, 0])) == "clf"
    assert infer_task(pd.Series(["x", "y"])) == "clf"
    assert infer_task(pd.Series(range(100))) == "reg"


@pytest.mark.parametrize("env, explicit, expected", [
    (None, None, "https://api.causilo.com"),
    ("https://env.example", None, "https://env.example"),
    ("https://env.example", "https://explicit.example", "https://explicit.example"),
])
def test_endpoint_precedence(monkeypatch, env, explicit, expected):
    if env is not None:
        monkeypatch.setenv("CAUSILO_ENDPOINT", env)

    def make(endpoint, token):
        assert endpoint == expected
        return FakeCausilo()

    monkeypatch.setattr("causilo_client.Causilo", make)
    predict_frame(table(), "strength", api_key="csl_test", endpoint=explicit, exclude=["churn"])


def test_regression_fills_blanks_with_quantiles():
    fake = FakeCausilo()
    pred = predict_frame(table(), "strength", client=fake, exclude=["churn"])
    out = pred.frame
    assert pred.task == "reg" and pred.n_query == 20 and pred.n_context == 40
    assert list(out.columns) == ["row_number", "strength", "strength_p25", "strength_p50", "strength_p75"]
    assert out["row_number"].tolist() == list(range(40, 60))
    assert (out["strength_p25"] < out["strength_p75"]).all()
    assert fake.calls[0]["columns"] == ["cement", "grade"] and fake.calls[0]["target_in_context"]


def test_classification_returns_class_and_probabilities():
    pred = predict_frame(table(), "churn", client=FakeCausilo(), exclude=["strength"])
    out = pred.frame
    assert pred.task == "clf"
    assert set(out["churn"]) <= {0, 1}
    assert {"churn_probability", "churn_prob_0", "churn_prob_1"} <= set(out.columns)
    np.testing.assert_allclose(out["churn_prob_0"] + out["churn_prob_1"], 1.0)


def test_dates_go_as_numbers_and_empty_columns_are_dropped():
    df = table()
    df["when"] = pd.date_range("2026-01-01", periods=len(df), freq="D")
    df["empty"] = None
    fake = FakeCausilo()
    pred = predict_frame(df, "strength", client=fake, exclude=["churn"])
    assert "when" in pred.features and "empty" not in pred.features
    assert any("when" in n for n in pred.notes) and any("empty" in n for n in pred.notes)


def test_large_query_is_split_into_calls(monkeypatch):
    monkeypatch.setattr(core, "MAX_CELLS_PER_CALL", 3 * 50)
    fake = FakeCausilo()
    pred = predict_frame(table(n=200, blank_from=20), "strength", client=fake, exclude=["churn"])
    assert pred.calls == len(fake.calls) > 1
    assert len(pred.frame) == 180 and pred.frame["row_number"].tolist() == list(range(20, 200))


def test_refusals_say_why():
    with pytest.raises(CausiloDBError, match="no blank"):
        predict_frame(table(blank_from=60), "strength", client=FakeCausilo())
    with pytest.raises(CausiloDBError, match="No column"):
        predict_frame(table(), "nope", client=FakeCausilo())
    with pytest.raises(CausiloDBError, match="API key"):
        predict_frame(table(), "strength", api_key="", exclude=["churn"])


def test_decimal_and_date_columns_get_real_types():
    import datetime
    import decimal

    df = table()
    df["strength"] = [None if v is None or v != v else decimal.Decimal(str(round(v, 2))) for v in df["strength"]]
    df["cast_on"] = [datetime.date(2026, 1, 1) + datetime.timedelta(days=i) for i in range(len(df))]
    fake = FakeCausilo()
    pred = predict_frame(df, "strength", client=fake, exclude=["churn"])
    assert pred.task == "reg"
    assert "cast_on" in pred.features and any("seconds since" in n for n in pred.notes)


def test_target_named_in_features_is_not_sent_as_a_feature():
    fake = FakeCausilo()
    predict_frame(table(), "strength", features=["cement", "strength"], client=fake)
    assert fake.calls[0]["columns"] == ["cement"]


def test_class_columns_are_safe_names_without_case_clashes():
    from causilo_db.core import _class_columns

    names = _class_columns("trim", ["Lounge Plus", "a,b", "A", "a"])
    assert names == ["trim_prob_Lounge_Plus", "trim_prob_a_b", "trim_prob_A", "trim_prob_a_2"]


def test_ids_that_only_look_like_result_names_are_allowed():
    from causilo_db.core import check_id_column

    for ok in ["order_pk", "price_plan_id", "churn_period_id"]:
        check_id_column(ok, ok.split("_")[0])
    for bad in [("strength", "Strength"), ("strength_p50", "strength"), ("Row_Number", "y"), ("y_prob_a", "y")]:
        with pytest.raises(CausiloDBError):
            check_id_column(*bad)


def test_list_cells_are_sent_as_text():
    df = table()
    df["tags"] = [["a", "b"]] * len(df)
    client = FakeCausilo()
    predict_frame(df, "strength", client=client)
    assert "tags" in client.calls[0]["columns"]


def test_a_wide_table_is_not_answered_a_few_rows_per_call(monkeypatch):
    # 10,000 rows fit in a call; 12,000 filled and 20,000 blank rows.
    monkeypatch.setattr(core, "MAX_CELLS_PER_CALL", 141 * 10_000)
    rng = np.random.default_rng(1)
    n_cols, n = 140, 32_000
    df = pd.DataFrame(rng.normal(size=(n, n_cols)), columns=[f"x{i}" for i in range(n_cols)])
    df["y"] = rng.normal(size=n)
    df.loc[12_000:, "y"] = np.nan
    client = FakeCausilo()
    predict_frame(df, "y", client=client)
    assert len(client.calls) == 4 and client.calls[0]["n_context"] == 5_000


@pytest.mark.parametrize("task", [None, "clf"])
def test_a_target_with_more_classes_than_the_api_takes_is_refused_before_any_call(task):
    df = table(n=200)
    df["name"] = [f"n{i % 65}" for i in range(len(df))]
    df.loc[190:, "name"] = None
    client = FakeCausilo()
    with pytest.raises(CausiloDBError, match="65 distinct values; a classification takes at most 64"):
        predict_frame(df, "name", client=client, task=task)
    assert not client.calls
    df["name"] = df["name"].replace("n64", "n0")
    assert predict_frame(df, "name", client=client, task=task).task == "clf"


def test_a_narrow_table_stays_within_the_rows_of_a_call():
    # 5 columns: 7,000,000 cells would be 1,400,000 rows, over the API's 300,000.
    n, filled = 700_000, 60_000
    rng = np.random.default_rng(2)
    df = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    df["y"] = rng.normal(size=n)
    df.loc[filled:, "y"] = np.nan
    client = FakeCausilo()
    pred = predict_frame(df, "y", client=client)
    assert pred.calls == 3
    assert all(c["n_context"] == 50_000 and c["n_context"] + c["n_query"] <= 300_000 for c in client.calls)
    assert pred.frame["row_number"].tolist() == list(range(filled, n))


def test_a_later_call_failing_says_how_many_calls_were_charged(monkeypatch):
    monkeypatch.setattr(core, "MAX_CELLS_PER_CALL", 3 * 50)

    class ThirdFails(FakeCausilo):
        def predict_with_metadata(self, *a, **k):
            if len(self.calls) == 2:
                raise RuntimeError("connection reset")
            return super().predict_with_metadata(*a, **k)

    with pytest.raises(core.PartialPredictionError) as info:
        predict_frame(table(n=200, blank_from=20), "strength", client=ThirdFails(), exclude=["churn"])
    err = info.value
    assert isinstance(err, CausiloDBError) and isinstance(err.__cause__, RuntimeError)
    assert err.calls_completed == 2 and err.calls_planned > 2 and 0 < err.rows_completed < err.n_query == 180
    assert "Call 3 of" in str(err) and "2 calls before it completed and were charged" in str(err)


def test_a_first_call_failing_raises_the_original_error(monkeypatch):
    monkeypatch.setattr(core, "MAX_CELLS_PER_CALL", 3 * 50)

    class Fails(FakeCausilo):
        def predict_with_metadata(self, *a, **k):
            raise RuntimeError("connection reset")

    with pytest.raises(RuntimeError, match="connection reset"):
        predict_frame(table(n=200, blank_from=20), "strength", client=Fails(), exclude=["churn"])


def test_an_unusable_answer_counts_its_call_as_charged(monkeypatch):
    monkeypatch.setattr(core, "MAX_CELLS_PER_CALL", 3 * 50)

    class ThirdMisshapen(FakeCausilo):
        def predict_with_metadata(self, *a, **k):
            pred, meta = super().predict_with_metadata(*a, **k)
            if len(self.calls) == 3:
                return np.zeros(7), meta  # cannot be one row per query row
            return pred, meta

    with pytest.raises(core.PartialPredictionError) as info:
        predict_frame(table(n=200, blank_from=20), "strength", client=ThirdMisshapen(), exclude=["churn"])
    err = info.value
    assert err.calls_completed == 3 and isinstance(err.__cause__, ValueError)
    assert "Call 3 of" in str(err) and "3 calls up to and including it were charged" in str(err)


def test_an_unusable_first_answer_is_reported_as_charged(monkeypatch):
    monkeypatch.setattr(core, "MAX_CELLS_PER_CALL", 3 * 50)

    class Misshapen(FakeCausilo):
        def predict_with_metadata(self, *a, **k):
            _, meta = super().predict_with_metadata(*a, **k)
            return np.zeros(7), meta

    with pytest.raises(core.PartialPredictionError) as info:
        predict_frame(table(n=200, blank_from=20), "strength", client=Misshapen(), exclude=["churn"])
    err = info.value
    assert err.calls_completed == 1 and err.rows_completed > 0
    assert "Call 1 of" in str(err) and "1 call up to and including it was charged" in str(err)


def test_a_changed_class_order_counts_the_call_that_returned_it(monkeypatch):
    monkeypatch.setattr(core, "MAX_CELLS_PER_CALL", 3 * 50)

    class Reorders(FakeCausilo):
        def predict_with_metadata(self, *a, **k):
            pred, meta = super().predict_with_metadata(*a, **k)
            if len(self.calls) == 2:
                meta = {"classes": list(reversed(meta["classes"]))}
            return pred, meta

    df = table(n=200, blank_from=20)
    with pytest.raises(core.PartialPredictionError, match="class order changed") as info:
        predict_frame(df, "churn", client=Reorders(), exclude=["strength"], task="clf")
    assert info.value.calls_completed == 2


def test_a_long_target_name_keeps_its_predicted_class():
    name = "y" * 56
    df = pd.DataFrame({"x": [0.0, 5.0, 9.0], name: ["a", "b", None]})
    frame = predict_frame(df, name, client=FakeCausilo()).frame
    assert frame[name].iloc[0] in ("a", "b")
    assert len(set(frame.columns)) == 5


@pytest.mark.parametrize("values", [[100000.25, 100001.25, None], [1e-9, 5e-7, None]])
def test_fractions_are_not_whole_numbers(values):
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": values})
    assert predict_frame(df, "y", client=FakeCausilo()).task == "reg"


def test_more_features_than_the_api_takes_are_refused():
    df = pd.DataFrame(np.ones((3, 4096)), columns=[f"x{i}" for i in range(4096)])
    df["y"] = [1.5, 2.5, None]
    client = FakeCausilo()
    with pytest.raises(CausiloDBError, match="4,096 feature columns"):
        predict_frame(df, "y", client=client)
    assert not client.calls


def test_classes_are_counted_as_the_labels_sent():
    df = pd.DataFrame({"x": range(66), "y": pd.Series([True, *range(1, 65), None], dtype=object)})
    with pytest.raises(CausiloDBError, match="65 distinct values"):
        predict_frame(df, "y", client=FakeCausilo())


def test_an_answer_of_the_wrong_width_counts_as_charged():
    class Narrow(FakeCausilo):
        def predict_with_metadata(self, *a, **k):
            return np.array([[0.5, 1.0]]), {}

    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.5, 2.5, None]})
    with pytest.raises(core.PartialPredictionError) as info:
        predict_frame(df, "y", client=Narrow())
    assert info.value.calls_completed == 1


@pytest.mark.parametrize("schema, out_schema, out_table", [(None, "main", "t"), ("main", None, "t"), (None, None, "T")])
def test_the_source_table_is_never_replaced(tmp_path, schema, out_schema, out_table):
    import sqlalchemy as sa

    from causilo_db.sql import predict_table

    engine = sa.create_engine(f"sqlite:///{tmp_path / 'a.db'}")
    source = pd.DataFrame({"id": range(6), "x": range(6), "y": [1.5, 2.5, 3.1, 4.2, None, None]})
    source.to_sql("t", engine, index=False)
    client = FakeCausilo()
    with pytest.raises(CausiloDBError, match="table being read"):
        predict_table(engine, "t", "y", schema=schema, id_column="id", out_table=out_table, out_schema=out_schema,
                      if_exists="replace", client=client)
    assert not client.calls
    pd.testing.assert_frame_equal(pd.read_sql_table("t", engine), source)


def test_the_source_is_kept_under_a_translated_schema_and_a_result_can_be_replaced(tmp_path):
    import sqlalchemy as sa

    from causilo_db.sql import predict_table

    engine = sa.create_engine(f"sqlite:///{tmp_path / 'a.db'}", execution_options={"schema_translate_map": {"s": "main"}})
    source = pd.DataFrame({"id": range(6), "x": range(6), "y": [1.5, 2.5, 3.1, 4.2, None, None]})
    source.to_sql("t", engine, index=False)
    source.to_sql("other", engine, index=False)
    source.assign(y_p99=1.0).drop(columns="y").to_sql("stats", engine, index=False)
    for schema, out_schema, out_table in [("s", "main", "t"), ("main", "s", "t"), (None, None, "other"),
                                          (None, None, "stats")]:
        for how in ("replace", "append"):
            with pytest.raises(CausiloDBError, match="earlier prediction"):
                predict_table(engine, "t", "y", schema=schema, id_column="id", out_table=out_table,
                              out_schema=out_schema, if_exists=how, client=FakeCausilo())
    pd.testing.assert_frame_equal(pd.read_sql_table("t", engine), source)
    for how, rows in [("replace", 2), ("replace", 2), ("append", 4)]:
        predict_table(engine, "t", "y", id_column="id", out_table="p", if_exists=how, client=FakeCausilo())
        assert len(pd.read_sql_table("p", engine)) == rows


def test_class_columns_keep_clear_of_the_id():
    name = "y" * 56
    df = pd.DataFrame({"x": [0.0, 5.0, 9.0], f"{name}_3": [1, 2, 3], name: ["a", "b", None]})
    frame = predict_frame(df, name, exclude=[f"{name}_3"], client=FakeCausilo()).frame
    assert f"{name}_3" not in frame.columns and len(set(frame.columns)) == 5


@pytest.mark.parametrize("answer, classes", [([[1.0]], ["a"]), ([[]], [])])
def test_an_answer_missing_classes_counts_as_charged(answer, classes):
    class Short(FakeCausilo):
        def predict_with_metadata(self, *a, **k):
            return np.array(answer), {"classes": classes}

    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": ["a", "b", None]})
    with pytest.raises(core.PartialPredictionError):
        predict_frame(df, "y", client=Short())


def test_a_bare_name_that_may_be_a_temporary_source_is_refused():
    import sqlalchemy as sa

    from causilo_db.sql import predict_table

    engine = sa.create_engine("sqlite://", poolclass=sa.pool.StaticPool)
    with engine.begin() as con:
        con.execute(sa.text("CREATE TABLE main.t (y REAL, y_probability REAL)"))
        con.execute(sa.text("CREATE TEMP TABLE t (id INT, x REAL, y REAL)"))
        con.execute(sa.text("INSERT INTO temp.t VALUES (1, 1, 1.5), (2, 2, 2.5), (3, 3, NULL)"))
    for how in ("replace", "append"):
        with pytest.raises(CausiloDBError, match="may be the table being read"):
            predict_table(engine, "t", "y", schema="temp", id_column="id", out_table="t", if_exists=how,
                          client=FakeCausilo())
    assert len(pd.read_sql("SELECT * FROM temp.t", engine)) == 3


def test_a_source_with_result_like_columns_can_still_be_rerun():
    import sqlalchemy as sa

    from causilo_db.sql import predict_table

    engine = sa.create_engine("sqlite://", poolclass=sa.pool.StaticPool)
    df = pd.DataFrame({"id": range(6), "x": range(6), "y": [1.5, 2.5, 3.1, 4.2, None, None]})
    df.assign(y_p25=1.0, y_p50=2.0, y_p75=3.0).to_sql("t", engine, index=False)
    for _ in range(2):
        predict_table(engine, "t", "y", id_column="id", features=["x"], out_table="p", if_exists="replace",
                      client=FakeCausilo())
    assert len(pd.read_sql_table("p", engine)) == 2


def test_labels_that_compare_equal_stay_apart():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": pd.Series([True, 1, None], dtype=object)})
    assert predict_frame(df, "y", client=FakeCausilo()).calls == 1


def test_a_later_502_says_the_failed_call_was_charged_too(monkeypatch):
    monkeypatch.setattr(core, "MAX_CELLS_PER_CALL", 3 * 50)

    class Dropped(FakeCausilo):
        def predict_with_metadata(self, *a, **k):
            if self.calls:
                exc = RuntimeError("dropped")
                exc.status = 502
                raise exc
            return super().predict_with_metadata(*a, **k)

    with pytest.raises(core.PartialPredictionError, match="and so was the failed call"):
        predict_frame(table(n=200, blank_from=20), "strength", client=Dropped(), exclude=["churn"])


def test_only_a_whole_earlier_result_is_replaced():
    source = ["id", "x", "y"]
    reg, clf = ["id", "y", "y_p25", "y_p50", "y_p75"], ["ID", "Y", "Y_PROBABILITY", "Y_PROB_A", "Y_PROB_B"]
    check = core.check_earlier_result
    for cols in (reg, clf):
        check("p", cols, source, "y", id_column="id")
        check("p", [*cols, "made_at"], source, "y", id_column="id", replace=False)
        check("p", ["row_number", *cols[1:]], source, "y")
    long = "y" * 56
    check("p", ["id", long, f"{long}_probability", f"{long}_2", f"{long}_3"], ["id", "x", long], long, id_column="id")
    refused = [
        (["id", "y", "y_p99"], "id"), (["region", "y", "y_p25", "y_p50", "y_p75"], "id"), ([*reg, "made_at"], "id"),
        (source, "id"), (reg, None), ([*reg, "y_p90"], "id"), ([*reg, "row_number"], "id"), ([*reg, "y_prob_a"], "id"),
    ]
    for cols, key in refused:
        with pytest.raises(CausiloDBError, match="earlier prediction"):
            check("p", cols, source, "y", id_column=key)
    for cols in (["id", "y", "y_probability"], [*clf, "y_prob_by hand"], [*reg, "ID"]):
        with pytest.raises(CausiloDBError, match="earlier prediction"):
            check("p", cols, source, "y", id_column="id")


def test_the_source_is_always_refused_and_its_result_never():
    from itertools import combinations

    pool = ["id", "x", "row_number", "y_p25", "y_p50", "y_p75", "y_probability", "y_prob_a", "y_prob_b"]
    adds = (["y_p25", "y_p50", "y_p75"], ["y_probability", "y_prob_a", "y_prob_b"])
    check, n = core.check_earlier_result, 0

    def refuses(*a, **k):
        try:
            check(*a, **k)
        except CausiloDBError:
            return True
        return False

    for size in range(1, len(pool) + 1):
        for some in combinations(pool, size):
            source = [*some, "y"]
            for replace in (True, False):
                # With an id, or the row number, the result has only its own columns.
                for key in ("id", None):
                    assert refuses("t", source, source, "y", id_column=key, replace=replace)
                    if key is None or key in source:
                        for add in adds:
                            result = [key or "row_number", "y", *add]
                            assert refuses("p", result, source, "y", id_column=key, replace=replace) \
                                == (set(result) == set(source))
                            n += 1
                # Without an id, Spark's result carries the features along.
                carried = [c for c in some if not core.is_result_name(c, "y")] + ["y"]
                assert refuses("t", source, source, "y", replace=replace, carried=carried)
                for add in adds:
                    result = [*carried, *add]
                    assert refuses("p", result, source, "y", replace=replace, carried=carried) \
                        == (set(result) == set(source))
                    assert refuses("p", [*result, "lost"], source, "y", carried=carried)
                    n += 1
    assert n > 2000


@pytest.mark.parametrize("how", ["replace", "append"])
def test_a_temporary_table_with_a_dot_in_its_name_is_kept(how):
    import sqlalchemy as sa

    from causilo_db.sql import predict_table

    engine = sa.create_engine("sqlite://", poolclass=sa.pool.StaticPool)
    with engine.begin() as con:
        for name in ("sales.2025", "p"):
            con.execute(sa.text(f'CREATE TABLE main."{name}" (id INT, y REAL, y_p25 REAL, y_p50 REAL, y_p75 REAL)'))
            con.execute(sa.text(f'CREATE TEMP TABLE "{name}" (id INT, x REAL, y REAL)'))
            con.execute(sa.text(f'INSERT INTO temp."{name}" VALUES (1, 1, 1.5), (2, 2, 2.5), (3, 3, NULL)'))
    client = FakeCausilo()
    for out in ("sales.2025", "p"):
        with pytest.raises(CausiloDBError, match="may be the table being read|temporary table"):
            predict_table(engine, "sales.2025", "y", schema="temp", id_column="id", out_table=out, if_exists=how,
                          client=client)
        assert len(pd.read_sql(f'SELECT id, x FROM temp."{out}"', engine)) == 3
    assert not client.calls
