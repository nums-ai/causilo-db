"""Add columns from related tables, using only rows dated before each prediction.

Every row of the table has a time at which its prediction is made (``at``).
The columns of the tables it refers to are added as they stand, unless their
row is dated later. Rows of other tables that refer to it, or to the same
parent, are summarized over the time before ``at``: how many, how many lately,
days since the last one, and the average and last value of each number. The
database does the work in SELECT statements; nothing is written to it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .core import CausiloDBError

DIALECTS = ("postgresql", "mysql", "mariadb", "mssql", "oracle", "sqlite")
MAX_NUMBERS = 12  # number columns summarized for each table
MAX_COLUMNS = 400
# A time that says when a row was last touched, not when it happened.
_TOUCHED = re.compile(r"(^|_)(updated|modified|changed|edited|synced|loaded|deleted)(_|$)|(updated|modified)(at|on)?$", re.I)
# Times that the database does not type as such: text that reads as a date, and numbers named like one.
_DATE_TEXT = re.compile(r"\s*(\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{4})(\D|$)")
_TIME_NUMBER = re.compile(r"(^|_)(at|ts|date|datetime|timestamp|epoch|event_time)$|[a-z](At|Date|Timestamp)$|^time$")


@dataclass
class Related:
    """Which tables to add and how to read them.

    ``tables`` is ``"all"`` or the names of the tables. ``at`` is the column of
    the table with the time of each prediction. ``links`` adds references the
    database does not declare, as ``{"orders.customer_id": "customers.id"}``.
    ``times`` names the time column of a table that has several.
    """

    at: str
    tables: str | list[str] = "all"
    window_days: int = 30
    links: dict[str, str] = field(default_factory=dict)
    times: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class _Ref:
    table: str
    column: str
    to_table: str
    to_column: str


@dataclass(frozen=True)
class _Path:
    """From a row of the table to the rows of ``leaf``, over a parent, a table between, both or neither."""

    ref: _Ref
    up: _Ref | None = None
    further: _Ref | None = None
    tag: str = ""


def _split(name: str, what: str) -> tuple[str, str]:
    table, dot, column = name.rpartition(".")
    if not dot or not table or not column:
        raise CausiloDBError(f"{what} {name!r} must be written as table.column.")
    return table, column


def _match(name: str, among: Any) -> str | None:
    """The name as the database has it; SQLite declares references in any case."""
    if name in among:
        return name
    same = [a for a in among if a.casefold() == name.casefold()]
    return same[0] if len(same) == 1 else None


def _partitions(conn: Any, schema: str | None) -> list[tuple[str, str]]:
    """PostgreSQL tables that are parts of another one, with that one."""
    import sqlalchemy as sa

    if conn.dialect.name != "postgresql":
        return []
    return [tuple(r) for r in conn.execute(sa.text(
        "SELECT c.relname, p.relname FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid "
        "JOIN pg_class p ON p.oid = i.inhparent JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE c.relispartition AND n.nspname = coalesce(:s, current_schema())"), {"s": schema})]


class _Sql:
    """The few expressions that differ between databases."""

    def __init__(self, dialect: str):
        self.dialect = dialect

    def time(self, col: Any) -> Any:
        import sqlalchemy as sa

        # SQLite keeps times as text, where "2026-01-02" sorts before "2026-01-02 00:00:00".
        return sa.func.julianday(col) if self.dialect == "sqlite" else col

    def before(self, event: Any, at: Any) -> Any:
        """Dated before ``at``. Midnight on that day may be a date without its time, so it does not count."""
        import sqlalchemy as sa

        if self.dialect == "sqlite":
            day = sa.func.julianday(sa.func.substr(at, 1, 10))
        elif self.dialect == "oracle":
            day = sa.func.trunc(at)
        else:
            day = sa.cast(at, sa.Date)
        return sa.and_(self.time(event) < self.time(at), self.time(event) != day)

    def days_between(self, event: Any, at: Any) -> Any:
        import sqlalchemy as sa

        if self.dialect == "sqlite":
            return sa.func.julianday(at) - sa.func.julianday(event)
        if self.dialect == "postgresql":
            kind = sa.DateTime(timezone=_has_zone(event) or _has_zone(at))
            return sa.cast(sa.extract("epoch", sa.cast(at, kind) - sa.cast(event, kind)), sa.Float(53)) / 86400.0
        if self.dialect in ("mysql", "mariadb"):
            return sa.func.timestampdiff(sa.text("SECOND"), event, at) / sa.literal_column("86400e0")
        if self.dialect == "mssql":
            return sa.cast(sa.func.datediff_big(sa.text("second"), event, at), sa.Float(53)) / 86400.0
        days = sa.cast(at, sa.Date) - sa.cast(event, sa.Date)
        return sa.type_coerce(sa.func.to_binary_double(days), sa.Float)

    def number(self, col: Any) -> Any:
        import sqlalchemy as sa

        if self.dialect == "sqlite":
            # A number column can hold text there, such as the '' an import leaves in an empty cell.
            return sa.case((sa.func.typeof(col).in_(["integer", "real"]), sa.cast(col, sa.REAL)), else_=None)
        if isinstance(col.type, sa.Boolean):
            return sa.case((col == sa.true(), 1.0), (col == sa.false(), 0.0), else_=None)
        if self.dialect == "oracle":
            return col
        if self.dialect in ("mysql", "mariadb"):
            return col + sa.literal_column("0e0")
        return sa.cast(col, sa.Float(53))


def _is_time(col: Any) -> bool:
    import sqlalchemy as sa

    return isinstance(col.type, (sa.DateTime, sa.Date))


def _has_zone(col: Any) -> bool:
    return bool(getattr(col.type, "timezone", False))


def add_related(engine: Any, df: pd.DataFrame, table: str, target: str, id_column: str, spec: Related, *,
                schema: str | None = None, where: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """``df``, the rows of ``table``, with columns from the related tables, and notes on what was used."""
    if engine.dialect.name not in DIALECTS:
        raise CausiloDBError(f"Related tables can be added on {', '.join(DIALECTS)}, not on {engine.dialect.name}.")
    if isinstance(spec.window_days, bool) or not isinstance(spec.window_days, int) or not 1 <= spec.window_days <= 36500:
        raise CausiloDBError("The window must be a whole number of days from 1 to 36500.")
    if spec.at not in df.columns:
        raise CausiloDBError(f"No column named {spec.at!r}.")
    if spec.at in (target, id_column):
        raise CausiloDBError(f"{spec.at!r} is the target or the id; name the column with the time of each prediction.")
    if df[spec.at].isna().any():
        raise CausiloDBError(f"{spec.at!r} is blank in some rows; without a time, later rows could not be kept out.")
    if df[id_column].isna().any() or df[id_column].duplicated().any():
        raise CausiloDBError(f"{id_column!r} has blank or repeated values. Name a column with one value for each row.")
    with engine.connect() as conn:
        return _Adder(conn, df, table, target, id_column, spec, schema, where).run()


class _Adder:
    def __init__(self, conn: Any, df: pd.DataFrame, table: str, target: str, id_column: str, spec: Related,
                 schema: str | None, where: str | None):
        import sqlalchemy as sa

        self.conn, self.table, self.target, self.id, self.spec, self.schema = conn, table, target, id_column, spec, schema
        self.insp, self.meta, self.tables = sa.inspect(conn), sa.MetaData(), {}
        self.sql, self.notes, self.unused = _Sql(conn.dialect.name), [], {}
        self.checked: set[tuple[str, str]] = set()
        self.odd: dict[str, list[str]] = {}
        self.names = self.insp.get_table_names(schema=schema)
        if table not in self.names:
            raise CausiloDBError(f"{table!r} is not a table here; related tables cannot be found from a view.")
        # The parts of a table hold its rows again, and with them the target.
        parts = _partitions(conn, schema)
        hidden, above = {c for c, _ in parts}, {table}
        while more := {p for c, p in parts if c in above} - above:
            above |= more
        self.hidden = (hidden | above) - {table}
        self.names = [n for n in self.names if n not in self.hidden]
        if spec.tables == "all":
            self.chosen = set(self.names)
        else:
            self.chosen = {spec.tables} if isinstance(spec.tables, str) else set(spec.tables)
            if unknown := sorted(self.chosen - set(self.names)):
                raise CausiloDBError(f"No such tables: {', '.join(map(repr, unknown))}.")
        self.times = {table: spec.at}
        for name, column in spec.times.items():
            if name not in self.names:
                raise CausiloDBError(f"No table named {name!r}.")
            if column not in self.load(name).c:
                raise CausiloDBError(f"No column named {column!r} in {name!r}.")
            self.times[name] = column
        if self.times[table] != spec.at:
            raise CausiloDBError(f"The time of {table} is {spec.at}, the column named as the time of the prediction.")
        self.refs = self.references()
        source = self.load(table)
        if not _is_time(source.c[spec.at]):
            raise CausiloDBError(f"{spec.at!r} is not a date or time column.")
        if why := self.unreadable(source.c[spec.at]):
            raise CausiloDBError(f"{why}.")
        keys = {r.column for r in self.refs if r.table == table} | {r.to_column for r in self.refs if r.to_table == table}
        query = sa.select(*[source.c[c] for c in dict.fromkeys([id_column, spec.at, *sorted(keys)])])
        if where:
            query = query.where(sa.text(where))
        self.base = query.subquery("causilo_base")
        self.at = self.base.c[spec.at]
        self.out, self.own = df.reset_index(drop=True), len(df.columns)
        self.taken = {*df.columns, "causilo_id"}
        self.used: set[str] = set()

    def load(self, name: str) -> Any:
        import sqlalchemy as sa

        if name not in self.tables:
            self.tables[name] = sa.Table(name, self.meta, schema=self.schema, autoload_with=self.conn, resolve_fks=False)
        return self.tables[name]

    def is_target(self, name: str) -> bool:
        """The target, or a column that has its name in any case."""
        return name.casefold() == self.target.casefold()

    def references(self) -> list[_Ref]:
        import sqlalchemy as sa

        refs = []
        for name in self.names:
            for fk in self.insp.get_foreign_keys(name, schema=self.schema):
                other = _match(fk["referred_table"], self.names)
                if (fk.get("referred_schema") or self.schema) != self.schema or other is None:
                    if name == self.table and fk["referred_table"] not in self.hidden:
                        self.notes.append(f"{fk['referred_table']}: not used, it is not in the same schema")
                    continue
                if len(fk["constrained_columns"]) != 1:
                    self.notes.append(f"{name}: its reference to {other} has several columns and was not used")
                    continue
                keys = fk["referred_columns"] or [c.name for c in self.load(other).primary_key]
                key = _match(keys[0], self.load(other).c.keys()) if len(keys) == 1 else None
                column = _match(fk["constrained_columns"][0], self.load(name).c.keys())
                if key is not None and column is not None:
                    refs.append(_Ref(name, column, other, key))
        for left, right in self.spec.links.items():
            ref = _Ref(*_split(left, "The link"), *_split(right, "The link"))
            kinds = []
            for table, column in ((ref.table, ref.column), (ref.to_table, ref.to_column)):
                if table not in self.names or column not in self.load(table).c:
                    raise CausiloDBError(f"The link {left}={right} names {table}.{column}, which is not a column here.")
                kinds.append(isinstance(self.load(table).c[column].type, sa.String))
            if kinds[0] != kinds[1]:
                raise CausiloDBError(f"The link {left}={right} joins text to a column that is not text.")
            refs.append(ref)
        # What hangs on the target would tell it.
        return [r for r in dict.fromkeys(refs) if (r.table, r.column) != (self.table, self.target)
                and (r.to_table, r.to_column) != (self.table, self.target)]

    def check_key(self, ref: _Ref) -> None:
        """A key that names several rows would count them all."""
        import sqlalchemy as sa

        t = self.load(ref.to_table)
        c = t.c[ref.to_column]
        if [k.name for k in t.primary_key] == [c.name] or (ref.to_table, ref.to_column) in self.checked:
            return
        self.checked.add((ref.to_table, ref.to_column))
        if self.conn.execute(sa.select(c).where(c.is_not(None)).group_by(c).having(sa.func.count() > 1).limit(1)).first():
            raise CausiloDBError(f"{ref.to_table}.{ref.to_column} has repeated values, so {ref.table}.{ref.column} does not "
                                 "name one row by it.")

    def unreadable(self, col: Any) -> str | None:
        """SQLite takes anything as a time and compares what it cannot read as blank."""
        import sqlalchemy as sa

        if self.sql.dialect != "sqlite":
            return None
        bad = sa.select(sa.literal(1)).select_from(col.table).where(
            col.is_not(None), sa.or_(sa.func.typeof(col) != "text", sa.func.julianday(col).is_(None))).limit(1)
        if self.conn.execute(bad).first():
            return f"{col.table.name}.{col.name} has values that are not times written as 2026-01-31 or 2026-01-31 12:00:00"
        return None

    def time_of(self, name: str) -> tuple[Any, str | None]:
        """The column that says when a row happened, or why there is none; no reason when it has no time at all."""
        import sqlalchemy as sa

        t = self.load(name)
        if name in self.times:
            col = t.c[self.times[name]]
            if not _is_time(col) and self.sql.dialect != "sqlite":
                raise CausiloDBError(f"{name}.{col.name} is not a date or time column.")
        else:
            found = [c for c in t.c if _is_time(c)]
            if len(found) > 1:
                return None, (f"it has several time columns ({', '.join(c.name for c in found)}); name the one that says "
                              "when a row happened")
            if not found:
                odd = self.untyped_times(name)
                return None, (f"{', '.join(odd)} looks like a time but does not have the type of one" if odd else None)
            col = found[0]
            if _TOUCHED.search(col.name):
                return None, (f"its time column {col.name} looks like the time of the last change, not of the event; name "
                              "it if it is right")
        at = self.load(self.table).c[self.spec.at]
        if _has_zone(col) != _has_zone(at) and not isinstance(col.type, sa.Date) and not isinstance(at.type, sa.Date):
            return None, f"only one of {col.name} and {self.spec.at} has a time zone"
        if why := self.unreadable(col):
            if name in self.times:
                raise CausiloDBError(f"{why}.")
            return None, why
        return col, None

    def untyped_times(self, name: str) -> list[str]:
        """Columns that hold times without the type of one."""
        import sqlalchemy as sa

        if name in self.odd:
            return self.odd[name]
        t = self.load(name)
        keys = {c.name for c in t.primary_key} | {r.column for r in self.refs if r.table == name}
        odd = set()
        for c in t.c:
            if c.name in keys or _is_time(c) or self.is_target(c.name):
                continue
            if isinstance(c.type, sa.String):
                query = sa.select(c).where(c.is_not(None)).limit(50)
                seen = [str(v) for v in self.conn.execute(query).scalars() if str(v).strip()]
                if seen and sum(bool(_DATE_TEXT.match(v)) for v in seen) * 2 > len(seen):
                    odd.add(c.name)
            elif isinstance(c.type, (sa.Integer, sa.Numeric, sa.Float)) and _TIME_NUMBER.search(c.name):
                odd.add(c.name)
        if self.sql.dialect == "sqlite":
            quote = self.conn.dialect.identifier_preparer.quote_identifier
            place = f"{quote(self.schema)}." if self.schema else ""
            for row in self.conn.exec_driver_sql(f"PRAGMA {place}table_info({quote(name)})"):
                if re.search("DATE|TIME", row[2] or "", re.I) and not _is_time(t.c[row[1]]):
                    odd.add(row[1])
        self.odd[name] = sorted(odd)
        return self.odd[name]

    def name_for(self, name: str) -> str:
        candidate, i = name, 2
        while candidate in self.taken:
            candidate, i = f"{name}_{i}", i + 1
        self.taken.add(candidate)
        return candidate

    def room(self, more: int) -> None:
        if len(self.out.columns) - self.own + more > MAX_COLUMNS:
            raise CausiloDBError(f"The related tables add more than {MAX_COLUMNS} columns; name fewer tables.")

    def join(self, frame: pd.DataFrame) -> None:
        if frame["causilo_id"].duplicated().any():
            raise CausiloDBError("A related table matched one row several times; its key is not unique.")
        rows = frame.set_index("causilo_id").reindex(self.out[self.id])
        rows.index = self.out.index
        self.out = pd.concat([self.out, rows], axis=1)

    def run(self) -> tuple[pd.DataFrame, list[str]]:
        self.look_at_own_times()
        parents = [r for r in self.refs if r.table == self.table and r.to_table != self.table]
        for ref in parents:
            self.check_key(ref)
            if ref.to_table in self.chosen:
                self.add_parent(ref, sum(p.to_table == ref.to_table for p in parents) > 1)
        for path in self.paths(parents):
            self.add_history(path)
        self.notes += [f"{name}: not used, {why}" for name, why in self.unused.items() if name not in self.used]
        if self.spec.tables != "all":
            if apart := sorted(self.chosen - self.used - set(self.unused)):
                raise CausiloDBError(f"No way from {self.table} to {', '.join(apart)}. Name the reference with a link, such "
                                     f"as {apart[0]}.<column>={self.table}.<column>.")
        if not self.used:
            raise CausiloDBError("No related table could be used" + (f": {'; '.join(self.notes)}." if self.notes else
                                 "; the database declares no references to or from it. Name them with links."))
        return self.out, self.notes

    def look_at_own_times(self) -> None:
        """A time of the table itself that comes after the prediction is the caller's to leave out, and easy to miss."""
        form = {"format": "ISO8601"} if self.sql.dialect == "sqlite" else {}
        at = pd.to_datetime(self.out[self.spec.at], utc=True, errors="coerce", **form)
        for c in self.load(self.table).c:
            if _is_time(c) and c.name not in (self.spec.at, self.target, self.id) and c.name in self.out:
                late = int((pd.to_datetime(self.out[c.name], utc=True, errors="coerce", **form) > at).sum())
                if late:
                    self.notes.append(f"{c.name}: later than {self.spec.at} in {late:,} rows of {self.table}; leave it out of "
                                      "the features if it is not known when the prediction is made")

    def add_parent(self, ref: _Ref, several: bool) -> None:
        import sqlalchemy as sa

        parent = self.load(ref.to_table)
        when, why = self.time_of(ref.to_table)
        times, odd = [c for c in parent.c if _is_time(c)], self.untyped_times(ref.to_table)
        if when is None and why:
            zoned = _has_zone(self.load(self.table).c[self.spec.at])
            unclear = any(self.unreadable(c) or _has_zone(c) != zoned and not isinstance(c.type, sa.Date) for c in times)
            # Without any typed time the row cannot be checked; it is added only when the caller names the table.
            leave = unclear if times else self.spec.tables == "all"
        else:
            leave = False
        if leave:
            self.unused.setdefault(ref.to_table, why)
            return
        hide = {ref.to_column} | {r.column for r in self.refs if r.table == ref.to_table}
        hide |= {c.name for c in parent.primary_key} | {c for c in odd if when is None or c != when.name}
        cols = [c for c in parent.c if c.name not in hide and not self.is_target(c.name)
                and not isinstance(c.type, (sa.LargeBinary, sa.JSON))]
        if not cols:
            self.unused.setdefault(ref.to_table, "it has no columns besides its keys")
            return
        self.room(len(cols))
        # A row that is later than the prediction was not there yet. When no one time says when it happened, a row
        # is there once any of its times has passed, other than that of its last change.
        dated = [when] if when is not None else [c for c in times if not _TOUCHED.search(c.name)]
        there = sa.or_(sa.and_(*[c.is_(None) for c in dated]), *[self.sql.before(c, self.at) for c in dated]) if dated else None
        picks = []
        for i, c in enumerate(cols):
            known = ([there] if there is not None else []) + ([self.sql.before(c, self.at)] if _is_time(c) else [])
            picks.append((sa.case((sa.and_(*known), c), else_=None) if known else c).label(f"c{i}"))
        prefix = f"{ref.to_table}_{ref.column}" if several else ref.to_table
        labels = {f"c{i}": self.name_for(f"{prefix}_{c.name}") for i, c in enumerate(cols)}
        rows = pd.read_sql(sa.select(self.base.c[self.id].label("causilo_id"), *picks).select_from(
            self.base.join(parent, parent.c[ref.to_column] == self.base.c[ref.column])), self.conn)
        self.join(rows.rename(columns=labels))
        self.used.add(ref.to_table)
        self.notes.append(f"{ref.to_table}: {len(cols)} columns added as they stand now"
                          + (f", blank where {' and '.join(c.name for c in dated)} {'is' if len(dated) == 1 else 'are'} not "
                             f"before {self.spec.at}" if dated else "")
                          + "; leave the table out if they change after the prediction")

    def paths(self, parents: list[_Ref]) -> list[_Path]:
        """Where the history hangs: on the row itself, or on the parent it shares with other rows."""
        above = {r.to_table for r in parents}

        def twice(ref: _Ref) -> str:
            same = sum(r.table == ref.table and r.to_table == ref.to_table for r in self.refs) > 1
            return f"_{ref.column}" if same else ""

        first = [_Path(r, tag=twice(r)) for r in self.refs if r.to_table == self.table and r.table != self.table]
        for up in parents:
            tag = f"_{up.column}" if len(parents) > 1 else ""
            first += [_Path(r, up, tag=tag + (twice(r) if twice(r) != tag else "")) for r in self.refs
                      if r.to_table == up.to_table]
        found = []
        for path in first:
            if path.ref.table in above:
                # A customer's "last order" says which order was the last.
                self.unused.setdefault(path.ref.table, f"its reference to {path.ref.to_table} is part of a loop")
                continue
            found.append(path)
            found += [_Path(path.ref, path.up, r, path.tag) for r in self.refs
                      if r.to_table == path.ref.table and r.table not in {self.table, path.ref.table, *above}]
        return list(dict.fromkeys(found))

    def add_history(self, path: _Path) -> None:
        import sqlalchemy as sa

        ref, further, sql = path.ref, path.further, self.sql
        name = further.table if further else ref.table
        if name not in self.chosen:
            return
        middle, leaf = self.load(ref.table).alias("m"), self.load(name).alias("e")
        when, why = self.time_of(name)
        between, reason = self.time_of(ref.table) if further else (None, None)
        if reason:
            why = why or f"{ref.table}, which leads to it, cannot be placed in time: {reason}"
            when = None
        elif when is None and not why:
            why = None if between is not None else "it has no time column, so its rows cannot be placed before the prediction"
        if why:
            self.unused.setdefault(name, why)
            return
        # The rows of an order have the time of their order.
        event = leaf.c[when.name] if when is not None else middle.c[between.name]
        self.check_key(ref)
        skip = {r.column for r in self.refs if r.table == name} | {r.to_column for r in self.refs if r.to_table == name}
        skip |= {c.name for c in leaf.primary_key} | set(self.untyped_times(name))
        numbers = [c for c in leaf.c if c.name not in skip and not self.is_target(c.name)
                   and isinstance(c.type, (sa.Numeric, sa.Float, sa.Integer, sa.Boolean))]
        if len(numbers) > MAX_NUMBERS:
            self.notes.append(f"{name}: the first {MAX_NUMBERS} of its {len(numbers)} number columns were used")
            numbers = numbers[:MAX_NUMBERS]
        self.room(3 + 2 * len(numbers))

        joined, key = self.base, self.base.c[path.up.column if path.up else ref.to_column]
        if path.up and path.up.to_column != ref.to_column:
            parent = self.load(ref.to_table).alias("p")
            joined, key = joined.join(parent, parent.c[path.up.to_column] == key), parent.c[ref.to_column]
        joined = joined.join(middle if further else leaf, (middle if further else leaf).c[ref.column] == key)
        past = [sql.before(event, self.at)]
        if further:
            self.check_key(further)
            joined = joined.join(leaf, leaf.c[further.column] == middle.c[further.to_column])
            if between is not None and when is not None:
                past.append(sql.before(middle.c[between.name], self.at))
        ties = [c for c in leaf.primary_key if not self.is_target(c.name)] or numbers
        order = [sql.time(event).desc(), *[c.desc() for c in ties]]

        def rank(c: Any) -> Any:
            # Ranked among the rows that have a value, so that the last value is the last one known.
            empty = sa.case((sql.number(c).is_(None), 1), else_=0)
            return sa.func.row_number().over(partition_by=[self.base.c[self.id], empty], order_by=order)

        inner = (sa.select(self.base.c[self.id].label("k"), sql.days_between(event, self.at).label("d"),
                           *[sql.number(c).label(f"v{i}") for i, c in enumerate(numbers)],
                           *[rank(c).label(f"r{i}") for i, c in enumerate(numbers)])
                 .select_from(joined).where(*past).subquery("causilo_past"))
        picks = [inner.c.k.label("causilo_id"), sa.func.count().label("n"), sa.func.min(inner.c.d).label("d"),
                 sa.func.sum(sa.case((inner.c.d <= self.spec.window_days, 1), else_=0)).label("w")]
        for i in range(len(numbers)):
            v = inner.c[f"v{i}"]
            picks += [sa.func.avg(v).label(f"a{i}"), sa.func.max(sa.case((inner.c[f"r{i}"] == 1, v), else_=None)).label(f"l{i}")]
        rows = pd.read_sql(sa.select(*picks).group_by(inner.c.k), self.conn)
        prefix = name + path.tag
        labels = {"n": f"{prefix}_count", "w": f"{prefix}_count_{self.spec.window_days}d", "d": f"{prefix}_days_since"}
        for i, c in enumerate(numbers):
            labels |= {f"a{i}": f"{prefix}_avg_{c.name}", f"l{i}": f"{prefix}_last_{c.name}"}
        labels = {k: self.name_for(v) for k, v in labels.items()}
        frame = pd.DataFrame({"causilo_id": rows["causilo_id"],
                              **{v: pd.to_numeric(rows[k]).astype("float64") for k, v in labels.items()}})
        self.join(frame)
        counts = [labels["n"], labels["w"]]
        self.out[counts] = self.out[counts].fillna(0)
        self.used.add(name)
        note = f"{name}: rows with {event.name if when is not None else f'{ref.table}.{event.name}'} before {self.spec.at} summarized"
        if further:
            note += f", through {ref.table}" + ("" if between is not None else ", which has no time and is read as it stands now")
        self.notes.append(note + (f", for the same {path.up.column}" if path.up else ""))
