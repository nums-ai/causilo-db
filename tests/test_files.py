"""Tables to CSV files, and a file of predictions back to a table."""

import datetime as dt
from decimal import Decimal

import pandas as pd
import pytest
import sqlalchemy as sa

from causilo_db import CausiloDBError
from causilo_db.cli import main
from causilo_db.files import _id_text, pull_table, push_table


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    engine = sa.create_engine(f"sqlite:///{tmp_path}/shop.db")
    pd.DataFrame({
        "order_id": [11, 12, 13, 14, 15], "items": [1, None, 3, 4, 5], "city": ["Seoul", "a,b", None, 'q"', "NA"],
        "at": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04 10:30", "2025-01-05"], format="mixed"),
        "days": [3, 4, 5, None, None], "grade": ["01", "02", "01", " ", None],
    }).to_sql("orders", engine, index=False)
    return engine


def test_pull_splits_and_keeps_the_forms_alike(db):
    assert pull_table(db, "orders", "days", id_column="order_id", features=["items", "at", "city"])[:2] == (3, 2)
    assert open("history.csv").read().splitlines() == [
        "items,at,city,days", "1,2025-01-01 00:00:00,Seoul,3", ',2025-01-02 00:00:00,"a,b",4', "3,2025-01-03 00:00:00,,5"]
    assert open("new.csv").read().splitlines() == [
        "order_id,items,at,city", '14,4,2025-01-04 10:30:00,"q"""', "15,5,2025-01-05 00:00:00,NA"]


def test_blank_text_is_a_row_to_predict(db):
    assert pull_table(db, "orders", "grade", id_column="order_id")[:2] == (3, 2)


def test_pull_never_overwrites(db):
    open("new.csv", "w").write("mine")
    with pytest.raises(CausiloDBError, match="already exists"):
        pull_table(db, "orders", "days", id_column="order_id")
    assert open("new.csv").read() == "mine" and not pd.io.common.file_exists("history.csv")


@pytest.mark.parametrize("column", ["items", "none"])
def test_pull_needs_a_usable_id(db, column):
    with pytest.raises(CausiloDBError):
        pull_table(db, "orders", "days", id_column=column)


def test_push_matches_by_id_not_by_order(db):
    open("a.csv", "w").write("order_id,prediction\n15,2.5\n14,1.5\n")
    push_table(db, "a.csv", "orders", "days", id_column="order_id", out_table="out")
    assert pd.read_sql("SELECT * FROM out ORDER BY order_id", db).to_dict("list") == {"order_id": [14, 15], "days": [1.5, 2.5]}
    with pytest.raises(CausiloDBError, match="already exists"):
        push_table(db, "a.csv", "orders", "days", id_column="order_id", out_table="out")


def test_push_classes(db):
    # The predicted class need not be the likeliest one.
    open("a.csv", "w").write("order_id,prediction,probability_01,probability_02\n14,02,0.6,0.4\n15,01,0.9,0.1\n")
    out = push_table(db, "a.csv", "orders", "grade", id_column="order_id", out_table="out")
    assert list(out.columns) == ["order_id", "grade", "grade_probability", "grade_prob_01", "grade_prob_02"]
    assert list(out["grade"]) == ["02", "01"] and list(out["grade_probability"]) == [0.4, 0.9]


@pytest.mark.parametrize("text", [
    "prediction\n1\n", "order_id,prediction\n99,1\n", "order_id,prediction\n14,1\n14,2\n", "order_id,prediction\n14,\n",
    "order_id,prediction\n14,x\n", "order_id,days\n14,1\n", "order_id,prediction\n", "", "order_id,prediction,other\n14,1,2\n",
])
def test_push_refuses_other_files(db, text):
    open("a.csv", "w").write(text)
    with pytest.raises(CausiloDBError):
        push_table(db, "a.csv", "orders", "days", id_column="order_id", out_table="out")
    assert not sa.inspect(db).has_table("out")


def test_ids_have_one_form():
    assert {_id_text(v) for v in (7, 7.0, Decimal("7"), Decimal("7.00"))} == {"7"}
    assert _id_text("007") == "007" and _id_text(None) == "" and _id_text(dt.date(2025, 1, 2)) == "2025-01-02"


def test_command_line(db, capsys):
    url = str(db.url)
    assert main(["pull", url, "orders", "days", "--id", "order_id"]) == 0
    open("a.csv", "w").write("order_id,prediction\n14,1.5\n15,2.5\n")
    assert main(["push", url, "a.csv", "orders", "days", "--id", "order_id", "--out", "out"]) == 0
    assert "2 predictions written to out" in capsys.readouterr().err
    assert main(["pull", url, "orders", "days", "--id", "order_id"]) == 2
