"""The Spark adapter on a local session. Skipped without pyspark or a Java runtime."""

from __future__ import annotations

import datetime as dt
import subprocess

import numpy as np
import pandas as pd
import pytest

from causilo_db import CausiloDBError

from .fakes import FakeCausilo
from .test_core import table

pyspark = pytest.importorskip("pyspark")


def _has_java() -> bool:
    # macOS ships a /usr/bin/java stub that only prints "Unable to locate a Java Runtime".
    try:
        return subprocess.run(["java", "-version"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


if not _has_java():
    pytest.skip("no Java runtime for Spark", allow_module_level=True)

import causilo_db.spark as cx  # noqa: E402


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from pyspark.sql import SparkSession

    warehouse = tmp_path_factory.mktemp("warehouse")

    s = (SparkSession.builder.master("local[1]").appName("causilo-db-tests")
         .config("spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "1")
         .config("spark.sql.warehouse.dir", str(warehouse)).getOrCreate())
    yield s
    s.stop()


def frame() -> pd.DataFrame:
    df = table()
    df.insert(0, "mix_id", [f"M{i:03d}" for i in range(len(df))])
    return df


def test_predicts_by_id(spark):
    sdf = spark.createDataFrame(frame())
    fake = FakeCausilo()
    out = cx.predict(sdf, "strength", id_column="mix_id", features=["cement", "grade"], client=fake).toPandas()
    assert list(out.columns)[:2] == ["mix_id", "strength"]
    assert len(out) == 20 and out["mix_id"].is_unique
    assert fake.calls[0]["columns"] == ["cement", "grade"]


def test_nan_counts_as_blank_and_rows_come_back_without_id(spark):
    df = frame()[["cement", "grade", "strength"]]
    df["strength"] = df["strength"].astype("float64")
    sdf = spark.createDataFrame(df)  # pandas NaN arrives as NaN, not null
    out = cx.predict(sdf, "strength", client=FakeCausilo()).toPandas()
    assert len(out) == int(df["strength"].isna().sum())
    assert {"cement", "grade", "strength", "strength_p25"} <= set(out.columns)
    # Each predicted row keeps its own features: the fake predicts twice the first column.
    assert np.allclose(out["strength"], out["cement"] * 2)


def test_context_is_sampled_inside_spark(spark, monkeypatch):
    monkeypatch.setattr(cx, "MAX_CONTEXT_ROWS", 30)
    fake = FakeCausilo()
    cx.predict(spark.createDataFrame(frame()), "strength", id_column="mix_id", client=fake)
    assert fake.calls[0]["n_context"] <= 30


def test_too_many_classes_are_refused_before_sampling_can_hide_them(spark, monkeypatch):
    monkeypatch.setattr(cx, "MAX_CONTEXT_ROWS", 80)
    text = [f"c{i % 64}" for i in range(398)] + ["rare", None]
    days = [dt.date(2026, 1, 1) + dt.timedelta(days=i % 64) for i in range(398)] + [dt.date(2027, 1, 1), None]
    fake = FakeCausilo()
    for name, values in [("y", text), ("a.b", text), ("day", days)]:
        sdf = spark.createDataFrame(pd.DataFrame({"x": range(400), name: values}))
        with pytest.raises(CausiloDBError, match="65 distinct values"):
            cx.predict(sdf, name, client=fake)
    assert not fake.calls


def test_predict_table_never_overwrites_the_source_under_another_name(spark):
    spark.createDataFrame(frame()).write.mode("overwrite").saveAsTable("src_mixes")
    fake = FakeCausilo()
    for mode in ("overwrite", "append"):
        with pytest.raises(CausiloDBError, match="may be the table being read"):
            cx.predict_table(spark, "src_mixes", "churn", id_column="mix_id", output_table="default.src_mixes",
                             mode=mode, client=fake)
    assert not fake.calls and spark.table("src_mixes").count() == len(frame())
    for _ in range(2):
        cx.predict_table(spark, "src_mixes", "churn", id_column="mix_id", output_table="src_pred",
                         mode="overwrite", client=fake)
    assert spark.table("src_pred").count() == 20


def test_a_numeric_target_is_judged_on_every_value(spark, monkeypatch):
    monkeypatch.setattr(cx, "MAX_CONTEXT_ROWS", 80)
    many = [float(i % 20) for i in range(398)] + [20.0, None]
    fraction = [float(i % 2) for i in range(398)] + [0.5, None]
    whole = [float(i % 2) for i in range(399)] + [None]
    for y, model in [(many, "causilo-reg"), (fraction, "causilo-reg"), (whole, "causilo-clf")]:
        fake = FakeCausilo()
        cx.predict(spark.createDataFrame(pd.DataFrame({"x": range(400), "y": y})), "y", client=fake)
        assert fake.calls[0]["model"] == model


def test_refuses_what_it_cannot_do(spark):
    sdf = spark.createDataFrame(frame())
    with pytest.raises(CausiloDBError, match="No column"):
        cx.predict(sdf, "nope", client=FakeCausilo())
    with pytest.raises(CausiloDBError, match="max_query_rows"):
        cx.predict(sdf, "strength", max_query_rows=5, client=FakeCausilo())


def test_predict_table_saves_the_result(spark):
    spark.createDataFrame(frame()).createOrReplaceTempView("mixes")
    cx.predict_table(spark, "mixes", "churn", id_column="mix_id", output_table="mixes_churn_pred",
                     client=FakeCausilo())
    assert spark.table("mixes_churn_pred").count() == 20


def test_predict_table_refuses_an_existing_table_before_predicting(spark):
    spark.createDataFrame(frame()).createOrReplaceTempView("mixes2")
    fake = FakeCausilo()
    cx.predict_table(spark, "mixes2", "churn", id_column="mix_id", output_table="mixes2_pred", client=fake)
    with pytest.raises(CausiloDBError, match="already exists"):
        cx.predict_table(spark, "mixes2", "churn", id_column="mix_id", output_table="mixes2_pred", client=fake)
    assert len(fake.calls) == 1


def test_predict_table_refuses_an_output_hidden_by_a_temporary_view(spark):
    df = frame()
    spark.createDataFrame(df).write.mode("overwrite").saveAsTable("src_hidden")
    spark.createDataFrame(pd.DataFrame({"keep": [1, 2]})).write.mode("overwrite").saveAsTable("hidden")
    spark.createDataFrame(pd.DataFrame({"mix_id": [1], "churn": ["a"], "churn_probability": [0.5]})
                          ).createOrReplaceTempView("hidden")
    fake = FakeCausilo()
    for mode, name in [("overwrite", "hidden"), ("append", "hidden"), ("overwrite", "HIDDEN ")]:
        with pytest.raises(CausiloDBError, match="temporary view"):
            cx.predict_table(spark, "src_hidden", "churn", id_column="mix_id", output_table=name, mode=mode,
                             client=fake)
    assert not fake.calls
    spark.catalog.dropTempView("hidden")
    assert spark.table("hidden").columns == ["keep"]


def test_a_result_without_an_id_can_be_overwritten(spark):
    spark.createDataFrame(frame()).write.mode("overwrite").saveAsTable("src_noid")
    for _ in range(2):
        cx.predict_table(spark, "src_noid", "churn", output_table="noid_pred", mode="overwrite", client=FakeCausilo())
    assert spark.table("noid_pred").count() == 20


def test_a_source_holding_an_older_prediction_is_not_overwritten(spark):
    df = frame().assign(churn_probability=0.5)
    spark.createDataFrame(df).write.mode("overwrite").saveAsTable("src_held")
    fake = FakeCausilo()
    for mode in ("overwrite", "append"):
        with pytest.raises(CausiloDBError, match="earlier prediction"):
            cx.predict_table(spark, "default.src_held", "churn", features=["cement"], mode=mode,
                             output_table="spark_catalog.default.src_held", client=fake)
    assert not fake.calls and spark.table("src_held").count() == len(df)


def test_carried_columns_keep_their_types_so_a_later_append_fits(spark):
    for name, low in (("small", 0), ("large", 1_000_000)):
        spark.sql(f"""SELECT id * 0.5D AS x, CAST((id + {low}) / 100 AS DECIMAL(12,2)) AS price, date_add(DATE'2025-01-01', CAST(id AS INT)) AS `a.day`,
            CASE WHEN id % 8 = 0 THEN NULL ELSE CAST(id AS INT) END AS n, CASE WHEN id % 4 = 0 THEN NULL ELSE id * 1.5D END AS y
            FROM range(80)""").write.mode("overwrite").saveAsTable(f"typed_{name}")
    for name in ("small", "large"):
        cx.predict_table(spark, f"typed_{name}", "y", output_table="typed_out", mode="append", client=FakeCausilo())
    out = spark.table("typed_out")
    assert out.dtypes[:4] == [("x", "double"), ("price", "decimal(12,2)"), ("a.day", "date"), ("n", "int")]
    got = spark.sql("SELECT count(*), count(n), max(price), sum(CAST(x * 2 AS INT) - n) FROM typed_out").first()
    assert (got[0], got[1], str(got[2]), got[3]) == (40, 20, "10000.76", 0)
    by_id = cx.predict(spark.table("typed_small"), "y", id_column="price", client=FakeCausilo())
    assert by_id.dtypes[0] == ("price", "decimal(12,2)")
