"""Columns from related tables: what is added, and that nothing later than the prediction gets in."""

import datetime as dt
import os
import random

import pandas as pd
import pytest
import sqlalchemy as sa

from causilo_db import CausiloDBError, Related, predict_table
from causilo_db.cli import main
from causilo_db.files import pull_table
from causilo_db.related import add_related
from causilo_db.sql import read_table

from .fakes import FakeCausilo

DAY = dt.timedelta(days=1)
START = dt.datetime(2026, 1, 1, 9, 30)


@pytest.fixture(params=["sqlite", *[u for u in os.environ.get("CAUSILO_TEST_RELATED_URLS", "").split() if u]])
def engine(request, tmp_path):
    url = f"sqlite:///{tmp_path}/shop.db" if request.param == "sqlite" else request.param
    eng = sa.create_engine(url)
    yield eng
    meta = sa.MetaData()
    meta.reflect(eng)
    meta.drop_all(eng)
    eng.dispose()


def shop(engine, *, until=None, orders=40):
    """Customers, their orders and the lines of each; ``until`` leaves later rows out."""
    meta = sa.MetaData()
    text = sa.String(40)
    customers = sa.Table("customers", meta, sa.Column("id", sa.Integer, primary_key=True, autoincrement=False),
                         sa.Column("region", text), sa.Column("age", sa.Integer))
    order = sa.Table("orders", meta, sa.Column("order_id", sa.Integer, primary_key=True, autoincrement=False),
                     sa.Column("customer_id", sa.ForeignKey("customers.id")), sa.Column("ordered_at", sa.DateTime),
                     sa.Column("amount", sa.Numeric(10, 2)), sa.Column("days_late", sa.Float))
    lines = sa.Table("lines", meta, sa.Column("line_id", sa.Integer, primary_key=True, autoincrement=False),
                     sa.Column("order_id", sa.ForeignKey("orders.order_id")), sa.Column("quantity", sa.Integer), sa.Column("gift", sa.Boolean))
    calls = sa.Table("calls", meta, sa.Column("call_id", sa.Integer, primary_key=True, autoincrement=False),
                     sa.Column("customer_id", sa.ForeignKey("customers.id")), sa.Column("called_on", sa.Date),
                     sa.Column("minutes", sa.Float))
    sa.Table("notes", meta, sa.Column("note_id", sa.Integer, primary_key=True, autoincrement=False),
             sa.Column("customer_id", sa.ForeignKey("customers.id")), sa.Column("stars", sa.Integer))
    meta.create_all(engine)
    rng = random.Random(3)
    rows = [dict(order_id=i, customer_id=i % 4 + 1, ordered_at=START + i * DAY, amount=round(rng.uniform(5, 90), 2),
                 days_late=None if i >= orders - 6 else float(rng.randint(0, 9))) for i in range(orders)]
    said = [dict(call_id=i, customer_id=i % 4 + 1, called_on=(START + i * DAY).date(), minutes=float(i)) for i in range(orders)]
    if until:
        rows = [r for r in rows if r["ordered_at"] <= until]
        said = [r for r in said if r["called_on"] <= until.date()]
    kept = {r["order_id"] for r in rows}
    with engine.begin() as con:
        con.execute(customers.insert(), [dict(id=i, region="ns"[i % 2], age=20 + i) for i in range(1, 5)])
        con.execute(order.insert(), rows)
        con.execute(lines.insert(), [dict(line_id=2 * i + j, order_id=i, quantity=i + j, gift=None if j else i % 8 == 1) for i in range(orders) if i in kept
                                     for j in range(2)])
        con.execute(calls.insert(), said)
    return meta


def added(engine, **kwargs):
    where = kwargs.pop("where", None)
    df = read_table(engine, "orders", where=where)
    out, notes = add_related(engine, df, "orders", "days_late", "order_id", Related(at="ordered_at", **kwargs), where=where)
    return out.set_index("order_id").sort_index(), notes


def test_the_numbers_are_those_of_the_rows_before(engine):
    shop(engine)
    out, notes = added(engine, window_days=10)
    raw = pd.DataFrame({"amount": read_table(engine, "orders").set_index("order_id").sort_index()["amount"].astype(float)})
    # Order 21 is by customer 2, who ordered 1, 5, 9, 13 and 17 before.
    row, before = out.loc[21], [1, 5, 9, 13, 17]
    assert row["customers_region"] == "n" and row["customers_age"] == 22
    assert row["orders_count"] == 5 and row["orders_count_10d"] == 2
    assert row["orders_days_since"] == pytest.approx(4)
    assert row["orders_avg_amount"] == pytest.approx(raw.loc[before, "amount"].mean(), abs=1e-4)
    assert row["orders_last_amount"] == pytest.approx(raw.loc[17, "amount"], abs=1e-4)
    # The lines have no time of their own and take that of their order.
    assert row["lines_count"] == 10 and row["lines_last_quantity"] in (17, 18)
    assert row["lines_avg_quantity"] == pytest.approx(sum(before) / 5 + 0.5)
    # Orders 1, 9 and 17 have a gift, 5 and 13 do not, and the second line of each says nothing.
    assert row["lines_avg_gift"] == pytest.approx(0.6)
    # The last line is silent about the gift, so the last value is that of the line before it.
    assert row["lines_last_gift"] == 1
    # The first order of a customer has no past.
    assert out.loc[1, "orders_count"] == 0 and pd.isna(out.loc[1, "orders_days_since"])
    # The target of earlier rows may not have been known, and notes have no time.
    assert not [c for c in out.columns if "days_late" in c and c != "days_late"]
    assert not [c for c in out.columns if c.startswith("notes_")] and any(n.startswith("notes: not used") for n in notes)


def test_a_date_on_the_day_of_the_prediction_is_left_out(engine):
    shop(engine)
    out, _ = added(engine)
    # Call 21 is dated the day of order 21, perhaps after it.
    assert out.loc[21, "calls_count"] == 5 and out.loc[21, "calls_last_minutes"] == 17


def test_removing_the_future_changes_nothing(engine, tmp_path):
    shop(engine)
    out, _ = added(engine)
    for last in (7, 20, 33):
        cut = sa.create_engine(f"sqlite:///{tmp_path}/cut{last}.db")
        shop(cut, until=START + last * DAY)
        early, _ = added(cut)
        cut.dispose()
        assert list(early.index) == list(range(last + 1))
        cols = [c for c in out.columns if c not in ("ordered_at", "amount", "days_late")]
        pd.testing.assert_frame_equal(out.loc[early.index, cols], early[cols], check_dtype=False, rtol=1e-6)


def test_where_chooses_the_rows_and_not_their_past(engine):
    shop(engine)
    out, _ = added(engine, where="order_id >= 21")
    assert len(out) == 19 and out.loc[21, "orders_count"] == 5


def test_a_table_is_left_out_or_named(engine):
    shop(engine)
    out, _ = added(engine, tables=["calls"])
    assert [c.split("_")[0] for c in out.columns[4:]] == ["calls"] * 5
    with pytest.raises(CausiloDBError, match="No such tables: 'visits'"):
        added(engine, tables=["visits"])


def test_a_link_stands_for_a_reference_that_is_not_declared(engine):
    with engine.begin() as con:
        con.execute(sa.text("CREATE TABLE users (id INTEGER, joined TIMESTAMP NULL)" if engine.dialect.name != "mssql"
                            else "CREATE TABLE users (id INTEGER, joined DATETIME2)"))
    meta = sa.MetaData()
    seen = sa.Table("seen", meta, sa.Column("uid", sa.Integer), sa.Column("seen_at", sa.DateTime), sa.Column("updated_at", sa.DateTime),
                    sa.Column("good", sa.Integer))
    asks = sa.Table("asks", meta, sa.Column("ask_id", sa.Integer, primary_key=True, autoincrement=False), sa.Column("uid", sa.Integer),
                    sa.Column("at_time", sa.DateTime), sa.Column("y", sa.Float))
    meta.create_all(engine)
    with engine.begin() as con:
        con.execute(sa.text("INSERT INTO users (id) VALUES (1)"))
        con.execute(seen.insert(), [dict(uid=1, seen_at=START + i * DAY, updated_at=START + 9 * DAY, good=i % 2) for i in range(6)])
        con.execute(asks.insert(), [dict(ask_id=i, uid=1, at_time=START + i * DAY, y=float(i)) for i in range(6)])
    df = read_table(engine, "asks")

    def run(**kwargs):
        return add_related(engine, df, "asks", "y", "ask_id", Related(at="at_time", tables=["seen"], **kwargs))

    with pytest.raises(CausiloDBError, match="No way from asks to seen"):
        run()
    links = {"seen.uid": "users.id", "asks.uid": "users.id"}
    with pytest.raises(CausiloDBError, match="several time columns"):
        run(links=links)
    out, _ = run(links=links, times={"seen": "seen_at"})
    assert out.set_index("ask_id")["seen_count"].to_dict() == {i: i for i in range(6)}
    with pytest.raises(CausiloDBError, match="must be written as table.column"):
        run(links={"seen": "users.id"})


def test_what_cannot_be_kept_apart_from_the_future_is_refused(engine):
    shop(engine)
    df = read_table(engine, "orders")
    for at, message in (("missing", "No column named"), ("days_late", "is the target"), ("amount", "not a date or time")):
        with pytest.raises(CausiloDBError, match=message):
            add_related(engine, df, "orders", "days_late", "order_id", Related(at=at))
    blank = df.assign(ordered_at=[pd.NaT, *df["ordered_at"][1:]])
    with pytest.raises(CausiloDBError, match="blank in some rows"):
        add_related(engine, blank, "orders", "days_late", "order_id", Related(at="ordered_at"))
    with pytest.raises(CausiloDBError, match="whole number of days"):
        added(engine, window_days=0)


def test_the_time_of_the_last_change_is_not_taken_for_an_event(tmp_path):
    eng = sa.create_engine(f"sqlite:///{tmp_path}/a.db")
    with eng.begin() as con:
        con.execute(sa.text("CREATE TABLE a (id INTEGER PRIMARY KEY, t DATETIME, y FLOAT)"))
        con.execute(sa.text("CREATE TABLE b (id INTEGER PRIMARY KEY, a INTEGER REFERENCES a(id), updated_at DATETIME)"))
        con.execute(sa.text("INSERT INTO a VALUES (1, '2026-01-01 00:00:00', 1)"))
    with pytest.raises(CausiloDBError, match="last change"):
        add_related(eng, read_table(eng, "a"), "a", "y", "id", Related(at="t"))


def test_pull_writes_the_columns_to_both_files(engine, tmp_path, capsys):
    shop(engine)
    history, new = tmp_path / "h.csv", tmp_path / "n.csv"
    known, blank, _ = pull_table(engine, "orders", "days_late", id_column="order_id", history=history, new=new,
                                 related=Related(at="ordered_at"))
    assert (known, blank) == (34, 6)
    h, n = pd.read_csv(history), pd.read_csv(new)
    assert list(h.columns[:-1]) == list(n.columns[1:]) and "orders_count" in h.columns
    assert n.set_index("order_id").loc[39, "orders_count"] == 9


def test_the_command_line(tmp_path, capsys):
    url = f"sqlite:///{tmp_path}/shop.db"
    eng = sa.create_engine(url)
    shop(eng)
    base = ["pull", url, "orders", "days_late", "--id", "order_id", "--history", str(tmp_path / "h.csv"), "--new", str(tmp_path / "n.csv")]
    assert main([*base, "--related", "all"]) == 2 and "needs --at" in capsys.readouterr().err
    assert main([*base, "--at", "ordered_at"]) == 2 and "go with --related" in capsys.readouterr().err
    assert main([*base, "--window", "7"]) == 2 and "go with --related" in capsys.readouterr().err
    assert main([*base, "--related", "all", "--at", "ordered_at", "--window", "7"]) == 0
    assert "note: calls: rows with called_on before ordered_at" in capsys.readouterr().err
    assert "orders_count_7d" in pd.read_csv(tmp_path / "h.csv").columns


def test_predict_sends_the_columns(engine):
    shop(engine)
    client = FakeCausilo()
    result, pred = predict_table(engine, "orders", "days_late", id_column="order_id", features=["amount"], task="reg",
                                 client=client, related=Related(at="ordered_at", tables=["calls"]))
    assert len(result) == 6 and any(n.startswith("calls:") for n in pred.notes)
    with pytest.raises(CausiloDBError, match="need the id column"):
        predict_table(engine, "orders", "days_late", client=client, related=Related(at="ordered_at"))


# Each of the following let something later than the prediction, or the target, into the columns, or counted wrongly.

def build(engine, *tables):
    """Tables as (name, columns, rows); a column is (name, type) or (name, type, "table.column" it refers to)."""
    meta = sa.MetaData()
    made = []
    for name, columns, rows in tables:
        cols = [sa.Column(c[0], c[1], *[sa.ForeignKey(c[2])] if len(c) > 2 else [], primary_key=i == 0,
                          **{"autoincrement": False} if i == 0 else {}) for i, c in enumerate(columns)]
        made.append((sa.Table(name, meta, *cols), [dict(zip([c[0] for c in columns], r)) for r in rows]))
    meta.create_all(engine)
    with engine.begin() as con:
        for t, rows in made:
            if rows:
                con.execute(t.insert(), rows)


def day(n, hour=12):
    return dt.datetime(2026, 1, n, hour)


INT, NUM, TIME, TEXT = sa.Integer, sa.Float, sa.DateTime, sa.String(40)
ASKS = [("id", INT), ("cust", INT, "customers.id"), ("at", TIME), ("y", NUM)]
CUSTOMERS = ("customers", [("id", INT), ("region", TEXT)], [(1, "n"), (2, "s")])


def related(engine, table="asks", target="y", **kwargs):
    out, notes = add_related(engine, read_table(engine, table), table, target, "id", Related(at="at", **kwargs))
    return out.set_index("id").sort_index(), notes


def test_what_the_target_refers_to_is_not_added(engine):
    build(engine, CUSTOMERS, ("labels", [("id", INT), ("name", TEXT)], [(1, "yes"), (2, "no")]),
          ("asks", [("id", INT), ("cust", INT, "customers.id"), ("at", TIME), ("y", INT, "labels.id")],
           [(1, 1, day(1), 1), (2, 1, day(2), 2), (3, 1, day(3), None)]))
    out, _ = related(engine)
    assert not [c for c in out.columns if c.startswith("labels")] and list(out["asks_count"]) == [0, 1, 2]


def test_a_parent_dated_after_the_prediction_is_blank(engine):
    build(engine, CUSTOMERS, ("refunds", [("id", INT), ("refunded", TIME), ("amount", NUM)], [(1, day(3), 99.0), (2, day(1), 5.0)]),
          ("asks", [*ASKS, ("refund", INT, "refunds.id")], [(1, 1, day(2), 1.0, 1), (2, 1, day(2), 1.0, 2)]))
    out, _ = related(engine, tables=["refunds"])
    assert pd.isna(out.loc[1, "refunds_amount"]) and pd.isna(out.loc[1, "refunds_refunded"]) and out.loc[2, "refunds_amount"] == 5


def test_a_time_of_a_parent_that_is_still_to_come_is_blank(engine):
    build(engine, ("customers", [("id", INT), ("joined", TIME), ("left_on", TIME)], [(1, day(1), day(9)), (2, day(1), day(2))]),
          ("asks", ASKS, [(1, 1, day(5), 1.0), (2, 2, day(5), 1.0)]))
    out, _ = related(engine)
    assert pd.isna(out.loc[1, "customers_left_on"]) and not pd.isna(out.loc[2, "customers_left_on"])


def test_the_row_between_must_be_dated_before_too(engine):
    build(engine, CUSTOMERS, ("asks", ASKS, [(1, 1, day(2), 1.0), (2, 1, day(9), 1.0)]),
          ("visits", [("id", INT), ("ask", INT, "asks.id"), ("seen", TIME), ("pages", NUM)], [(1, 2, day(1), 45.0)]))
    out, _ = related(engine)
    assert out.loc[1, "visits_count_2"] == 0 and pd.isna(out.loc[1, "visits_avg_pages_2"])


def test_a_loop_is_not_followed(engine):
    build(engine, ("asks", [("id", INT), ("cust", INT), ("at", TIME), ("y", NUM)], [(1, 1, day(1), 1.0), (2, 1, day(2), 1.0)]),
          ("customers", [("id", INT), ("last_ask", INT, "asks.id")], [(1, 2)]),
          ("calls", [("id", INT), ("cust", INT, "customers.id"), ("called", TIME)], [(1, 1, day(1, 1))]))
    out, _ = related(engine, links={"asks.cust": "customers.id"}, tables=["calls"])
    assert list(out["calls_count"]) == [1, 1] and len([c for c in out.columns if c.startswith("calls_count")]) == 2


def test_a_time_kept_as_text_is_named_or_the_table_is_left_out(engine):
    build(engine, CUSTOMERS, ("asks", ASKS, [(1, 1, day(1), 1.0), (2, 1, day(2), 1.0)]),
          ("more", [("id", INT), ("ask", INT, "asks.id"), ("event_time", sa.BigInteger), ("candidate", INT)], [(1, 1, 1767700000, 5)]),
          ("rest", [("id", INT), ("ask", INT, "asks.id"), ("candidate", INT), ("add_on", INT)], [(1, 1, 5, 6)]),
          ("lines", [("id", INT), ("ask", INT, "asks.id"), ("happened_at", TEXT), ("amount", NUM)], [(1, 1, "2026-01-03 12:00", 80.0)]))
    out, notes = related(engine)
    assert not [c for c in out.columns if c.startswith("more")] and out.loc[2, "rest_avg_candidate"] == 5
    assert not [c for c in out.columns if c.startswith("lines")] and any("happened_at looks like a time" in n for n in notes)
    if engine.dialect.name == "sqlite":
        assert related(engine, times={"lines": "happened_at"})[0].loc[2, "lines_count_2"] == 0
    else:
        with pytest.raises(CausiloDBError, match="not a date or time column"):
            related(engine, times={"lines": "happened_at"})


def test_a_key_that_repeats_is_refused(engine):
    build(engine, ("shops", [("id", INT), ("code", INT)], [(1, 7), (2, 7)]),
          ("asks", [("id", INT), ("code", INT), ("at", TIME), ("y", NUM)], [(1, 7, day(5), 1.0)]),
          ("sales", [("id", INT), ("code", INT), ("sold", TIME)], [(1, 7, day(1))]))
    with pytest.raises(CausiloDBError, match="shops.code has repeated values"):
        related(engine, links={"asks.code": "shops.code", "sales.code": "shops.code"})


def test_tables_that_name_the_parent_by_another_key(engine):
    build(engine, ("customers", [("id", INT), ("code", TEXT)], [(1, "a"), (2, "b")]), ("asks", ASKS, [(1, 1, day(5), 1.0), (2, 2, day(5), 1.0)]),
          ("calls", [("id", INT), ("code", TEXT), ("called", TIME)], [(1, "a", day(1)), (2, "a", day(2)), (3, "b", day(6))]))
    out, _ = related(engine, links={"calls.code": "customers.code"})
    assert list(out["calls_count"]) == [2, 0]


def test_links_are_checked(engine):
    build(engine, CUSTOMERS, ("asks", ASKS, [(1, 1, day(1), 1.0)]))
    with pytest.raises(CausiloDBError, match="customers.missing, which is not a column"):
        related(engine, links={"asks.cust": "customers.missing"})
    with pytest.raises(CausiloDBError, match="joins text"):
        related(engine, links={"asks.cust": "customers.region"})


def test_names_and_the_number_of_columns(engine):
    build(engine, ("causilo", [("id", INT), ("code", INT), ("Größe % :x", NUM)], [(5, 1, 2.0)]),
          ("asks", [("id", INT), ("code", INT), ("at", TIME), ("y", NUM)], [(1, 1, day(1), 1.0)]))
    out, _ = related(engine, links={"asks.code": "causilo.code"})
    assert out.loc[1, "causilo_Größe % :x"] == 2


def test_a_wide_parent_is_refused(tmp_path):
    eng = sa.create_engine(f"sqlite:///{tmp_path}/a.db")
    build(eng, ("customers", [("id", INT), *[(f"c{i}", NUM) for i in range(401)]], [(1,)]), ("asks", ASKS, [(1, 1, day(1), 1.0)]))
    with pytest.raises(CausiloDBError, match="more than 400 columns"):
        related(eng)


def test_days_since_and_the_last_value_agree_on_the_order_of_times(tmp_path):
    eng = sa.create_engine(f"sqlite:///{tmp_path}/a.db")
    build(eng, CUSTOMERS, ("asks", ASKS, [(1, 1, day(3), 1.0)]), ("calls", [("id", INT), ("cust", INT, "customers.id"), ("called", TIME), ("n", NUM)], []))
    with eng.begin() as con:
        con.execute(sa.text("INSERT INTO calls VALUES (1, 1, '2026-01-02T01:00:00', 1), (2, 1, '2026-01-02 11:00:00', 2)"))
    out, _ = related(eng)
    assert out.loc[1, "calls_days_since"] == pytest.approx(25 / 24) and out.loc[1, "calls_last_n"] == 2
    with eng.begin() as con:
        con.execute(sa.text("INSERT INTO calls VALUES (3, 1, '01/02/2025', 1)"))
    out, notes = related(eng)
    assert "calls_count" not in out.columns and any("calls.called has values that are not times" in n for n in notes)
    with pytest.raises(CausiloDBError, match="calls.called has values that are not times"):
        related(eng, times={"calls": "called"})


def test_a_time_of_the_table_itself_after_the_prediction_is_noted(engine):
    build(engine, CUSTOMERS, ("asks", [*ASKS, ("delivered", TIME)], [(1, 1, day(1), 1.0, day(4)), (2, 1, day(2), None, None)]))
    _, notes = related(engine)
    assert any(n.startswith("delivered: later than at in 1 rows") for n in notes)


def test_postgresql_partitions_and_zones(engine):
    if engine.dialect.name != "postgresql":
        pytest.skip("PostgreSQL only")
    build(engine, CUSTOMERS)
    with engine.begin() as con:
        for line in ("CREATE TABLE asks (id int, cust int REFERENCES customers(id), at timestamptz, y float) PARTITION BY RANGE (at)",
                     "CREATE TABLE asks_2026 PARTITION OF asks FOR VALUES FROM ('2026-01-01') TO ('2027-01-01')",
                     "CREATE TABLE calls (id int PRIMARY KEY, cust int REFERENCES customers(id), called timestamptz)",
                     "INSERT INTO asks VALUES (1, 1, '2026-01-02 12:00+00', 1), (2, 1, '2026-01-03 12:00+00', 2)",
                     "INSERT INTO calls VALUES (1, 1, '2026-01-02 23:00-08')"):
            con.execute(sa.text(line))
    try:
        out, _ = related(engine)
        assert not [c for c in out.columns if "2026" in c or c.endswith("_y")] and list(out["asks_count"]) == [0, 1]
        assert list(out["calls_count"]) == [0, 1] and out.loc[2, "calls_days_since"] == pytest.approx(5 / 24)
    finally:
        with engine.begin() as con:
            con.execute(sa.text("DROP TABLE asks; DROP TABLE calls"))


def test_the_target_does_not_order_ties_or_pass_in_another_case(tmp_path):
    eng = sa.create_engine(f"sqlite:///{tmp_path}/a.db")
    with eng.begin() as con:
        for line in ("CREATE TABLE labels (id INTEGER PRIMARY KEY, name TEXT)", "CREATE TABLE cust (id INTEGER PRIMARY KEY)",
                     'CREATE TABLE asks (id INTEGER UNIQUE, c INTEGER REFERENCES cust(id), at DATETIME, y INTEGER, amount FLOAT, '
                     'PRIMARY KEY (y, id), FOREIGN KEY ("Y") REFERENCES labels(id))',
                     'CREATE TABLE calls (id INTEGER PRIMARY KEY, ask INTEGER REFERENCES asks(id), t DATETIME, "Y" INTEGER)',
                     "INSERT INTO labels VALUES (1, 'yes'), (4, 'no')", "INSERT INTO cust VALUES (1)", "INSERT INTO calls VALUES (1, 3, '2026-01-01', 7)",
                     "INSERT INTO asks VALUES (1, 1, '2026-01-01', 1, 10), (2, 1, '2026-01-01', 2, 20), (3, 1, '2026-01-02', 3, 30)"):
            con.exec_driver_sql(line)
    first, _ = related(eng)
    with eng.begin() as con:
        con.exec_driver_sql("UPDATE asks SET y = 4 WHERE id = 1")
    second, _ = related(eng)
    assert first.loc[3, "asks_last_amount"] == second.loc[3, "asks_last_amount"] == 20
    assert not [c for c in first.columns if c.startswith("labels") or c.lower().endswith("_y")]


def test_a_text_column_named_time_is_noticed(engine):
    build(engine, ("asks", [("id", INT), ("at", TIME), ("y", NUM)], [(1, day(2), 1.0)]),
          ("visits", [("id", INT), ("ask", INT, "asks.id"), ("when", TEXT)], [(1, 1, "2026-01-03")]),
          ("items", [("id", INT), ("visit", INT, "visits.id"), ("t", TIME), ("amount", NUM)], [(1, 1, day(1), 10.0)]))
    with pytest.raises(CausiloDBError, match="when looks like a time"):
        related(engine)


def test_a_parent_with_several_times_is_blank_until_one_has_passed(engine):
    build(engine, ("refunds", [("id", INT), ("created_at", TIME), ("updated_at", TIME), ("refunded_on", sa.Date), ("amount", NUM)],
                   [(1, day(3), day(4), None, 99.0), (2, day(1), day(9), day(2).date(), 5.0)]),
          ("asks", [("id", INT), ("refund", INT, "refunds.id"), ("at", TIME), ("y", NUM)], [(1, 1, day(2), 1.0), (2, 2, day(2), 1.0)]))
    out, notes = related(engine)
    assert pd.isna(out.loc[1, "refunds_amount"]) and out.loc[2, "refunds_amount"] == 5
    # The date of the refund is the day of the prediction, and the last change came later.
    assert out[["refunds_refunded_on", "refunds_updated_at"]].isna().all(axis=None)
    assert any("blank where created_at and refunded_on are not before at" in n for n in notes)


def test_a_parent_whose_time_is_text_is_added_only_by_name(engine):
    build(engine, ("refunds", [("id", INT), ("refunded_at", TEXT), ("amount", NUM)], [(1, "2026-01-03", 99.0)]),
          ("asks", [("id", INT), ("refund", INT, "refunds.id"), ("at", TIME), ("y", NUM)], [(1, 1, day(2), 1.0)]))
    out, notes = related(engine)
    assert "refunds_amount" not in out.columns and any("refunded_at looks like a time" in n for n in notes)
    out, _ = related(engine, tables=["refunds"])
    assert out.loc[1, "refunds_amount"] == 99 and "refunds_refunded_at" not in out.columns


def test_what_sqlite_lets_into_a_column(tmp_path):
    eng = sa.create_engine(f"sqlite:///{tmp_path}/a.db")
    with eng.begin() as con:
        for line in ("CREATE TABLE customers (id INTEGER PRIMARY KEY)", "INSERT INTO customers VALUES (1)",
                     "CREATE TABLE asks (id INTEGER PRIMARY KEY, cust INTEGER REFERENCES Customers(ID), at DATETIME, y FLOAT)",
                     "INSERT INTO asks VALUES (1, 1, '2026-01-09 12:00:00', 1)",
                     "CREATE TABLE calls (id INTEGER PRIMARY KEY, cust INTEGER REFERENCES customers(id), t DATETIME, n INTEGER)",
                     "INSERT INTO calls VALUES (1, 1, '2026-01-01', 10), (2, 1, '2026-01-02', ''), (3, 1, '2026-01-03', 'N/A')",
                     "CREATE TABLE odd (id INTEGER PRIMARY KEY, cust INTEGER REFERENCES customers(id), t DATETIME)", "INSERT INTO odd VALUES (1, 1, '')"):
            con.exec_driver_sql(line)
    out, notes = related(eng)
    assert out.loc[1, ["calls_count", "calls_avg_n", "calls_last_n"]].tolist() == [3, 10, 10]
    assert any(n.startswith("odd: not used, odd.t has values that are not times") for n in notes)


def test_postgresql_tables_that_inherit_are_tables_of_their_own(engine):
    if engine.dialect.name != "postgresql":
        pytest.skip("PostgreSQL only")
    try:
        with engine.begin() as con:
            for line in ("CREATE TABLE stamped (created_at timestamp)", "CREATE TABLE customers (id int PRIMARY KEY, age int) INHERITS (stamped)",
                         "CREATE TABLE asks (id int PRIMARY KEY, cust int REFERENCES customers(id), at timestamp, y float)",
                         "INSERT INTO customers VALUES ('2025-01-01', 1, 30)", "INSERT INTO asks VALUES (1, 1, '2026-01-01', 1)"):
                con.execute(sa.text(line))
        assert related(engine)[0].loc[1, "customers_age"] == 30
    finally:
        with engine.begin() as con:
            con.execute(sa.text("DROP TABLE asks; DROP TABLE customers; DROP TABLE stamped"))
