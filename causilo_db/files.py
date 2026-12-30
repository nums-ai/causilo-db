"""Take a table out as CSV files, and put a file of predictions back as a table.

For predictions made outside the database from CSV files. ``pull_table`` writes
the rows whose target is filled to one file and the blank ones to another;
``push_table`` stores the predictions made for the second file. Neither calls the Causilo API.
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .core import CausiloDBError, _class_columns, _normalize, check_id_column
from .related import Related, add_related
from .sql import _engine, read_table, write_table


def _id_text(value: Any) -> str:
    """An id as it stands in the files; 7, 7.0 and Decimal('7') are one id."""
    if value is None or (pd.api.types.is_scalar(value) and pd.isna(value)):
        return ""
    try:
        if not isinstance(value, (str, bytes)) and value == int(value):
            return str(int(value))
    except (TypeError, ValueError, OverflowError):
        pass
    return str(value)


def _blank(col: pd.Series) -> pd.Series:
    """Missing, or text of spaces only, which a CSV file cannot tell from missing."""
    return col.isna() | col.map(lambda v: isinstance(v, str) and not v.strip()).astype(bool)


def _written(df: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    """The columns as both files write them, decided on all rows so that the files agree."""
    out = _normalize(df).convert_dtypes()
    for name in out.columns:
        col = out[name]
        if not pd.api.types.is_datetime64_any_dtype(col):
            continue
        if getattr(col.dt, "tz", None) is not None:
            col = col.dt.tz_convert("UTC").dt.tz_localize(None)
            if not df[name].dropna().map(lambda v: getattr(v, "tzinfo", None) is None).all():
                notes.append(f"{name}: times written in UTC")
        known = col.dropna()
        if (known == known.dt.normalize()).all():
            form = "%Y-%m-%d"
        else:
            form = "%Y-%m-%d %H:%M:%S.%f" if known.dt.microsecond.any() else "%Y-%m-%d %H:%M:%S"
        out[name] = col.dt.strftime(form)
    return out


def _save(df: pd.DataFrame, path: Path) -> None:
    # A new file only its owner can read: it holds rows of the database.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        df.to_csv(f, index=False)


def pull_table(url_or_engine: Any, table: str, target: str, *, id_column: str, history: Any = "history.csv",
               new: Any = "new.csv", schema: str | None = None, where: str | None = None,
               features: list[str] | None = None, related: Related | None = None) -> tuple[int, int, list[str]]:
    """Write the filled rows to ``history`` and the blank ones to ``new``.

    ``new`` has the id column and not the target; ``history`` has the target
    and not the id. Returns the rows in each file and notes. An existing file
    is refused, and ``new`` is not written when no row is blank. ``related``
    adds columns from other tables, see ``Related``.
    """
    check_id_column(id_column, target)
    history, new = Path(history), Path(new)
    if history.absolute() == new.absolute():
        raise CausiloDBError("The two files need different names.")
    for path in (history, new):
        if path.exists() or path.is_symlink():
            raise CausiloDBError(f"{path} already exists; it is not overwritten.")
        if not path.parent.is_dir():
            raise CausiloDBError(f"The folder {path.parent} does not exist.")
    engine = _engine(url_or_engine)
    df = read_table(engine, table, schema=schema, where=where)
    wanted = [c for c in df.columns if c not in (id_column, target)] if features is None else \
        [c for c in dict.fromkeys(features) if c not in (id_column, target)]
    missing = [c for c in (id_column, target, *wanted) if c not in df.columns]
    if missing:
        raise CausiloDBError(f"No such columns: {', '.join(map(repr, missing))}.")
    if not wanted:
        raise CausiloDBError("No feature columns are left to predict from.")
    ids = df[id_column].map(_id_text).astype(object)
    if ids.map(lambda v: not v.strip()).any() or ids.duplicated().any():
        raise CausiloDBError(f"{id_column!r} has blank or repeated values; the predictions could not be matched "
                             "to their rows. Name a column with one value for each row.")
    blank = _blank(df[target])
    if blank.all():
        raise CausiloDBError(f"Column {target!r} has no values to learn from.")
    notes: list[str] = []
    if related is not None:
        own = len(df.columns)
        df, notes = add_related(engine, df, table, target, id_column, related, schema=schema, where=where)
        ids, blank = ids.reset_index(drop=True), blank.reset_index(drop=True)
        wanted = [*wanted, *df.columns[own:]]
    out = _written(df[[*wanted, target]], notes)
    _save(out[~blank], history)
    if blank.any():
        rows = out.loc[blank, wanted]
        rows.insert(0, id_column, ids[blank])
        try:
            _save(rows, new)
        except Exception:
            history.unlink(missing_ok=True)
            raise
    else:
        notes.append(f"no blank {target}, so {new} was not written")
    return int((~blank).sum()), int(blank.sum()), notes


def _answers(path: Any, id_column: str) -> tuple[pd.DataFrame, str, list[str]]:
    """The file as text, the name of its prediction column and those of its probabilities."""
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            header, *rows = list(csv.reader(f)) or [[]]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise CausiloDBError(f"Cannot read {path}: {exc}") from exc
    rows = [r for r in rows if r]
    if len(set(header)) != len(header) or any(len(r) != len(header) for r in rows):
        raise CausiloDBError(f"{path} has a repeated column or a row of another length.")
    # The prediction is numbered when a column before it already has that name.
    found = [i for i, c in enumerate(header) if re.fullmatch(r"prediction(_\d+)?", c) and c != id_column]
    shares = header[found[-1] + 1:] if found else []
    if not found or not all(c.startswith("probability_") for c in shares):
        raise CausiloDBError(f"{path} is not a file of predictions: it must end with the column prediction, or with prediction "
                             "and one probability_<class> column for each class.")
    if id_column not in header[:found[-1]]:
        raise CausiloDBError(f"{path} has no column {id_column!r} before the prediction; copy it from the file of "
                             "new rows.")
    if not rows:
        raise CausiloDBError(f"{path} has no rows.")
    return pd.DataFrame(rows, columns=header, dtype=object), header[found[-1]], shares


def _numbers(col: pd.Series, path: Any) -> pd.Series:
    try:
        out = pd.to_numeric(col).astype("float64")
    except (TypeError, ValueError):
        out = None
    if out is None or not out.map(lambda v: abs(v) < float("inf")).all():
        raise CausiloDBError(f"{path} has a blank or a value that is not a number in {col.name!r}.")
    return out


def push_table(url_or_engine: Any, answers: Any, table: str, target: str, *, id_column: str, out_table: str,
               schema: str | None = None, out_schema: str | None = None) -> pd.DataFrame:
    """Write a file of predictions to the new table ``out_table``.

    The ids are looked up in ``table``, so they are stored with the type they
    have there and an id that is not in the table is refused. The columns are
    those of ``predict_table`` without the quartiles, which the file does not
    have. An existing table is always refused.
    """
    check_id_column(id_column, target)
    data, predicted, shares = _answers(answers, id_column)
    engine = _engine(url_or_engine)
    import sqlalchemy as sa

    if sa.inspect(engine).has_table(out_table, schema=out_schema):
        name = f"{out_schema}.{out_table}" if out_schema else out_table
        raise CausiloDBError(f"Table {name} already exists; write the predictions to a new table.")
    try:
        source = read_table(engine, table, schema=schema, columns=[id_column])[id_column]
    except KeyError:
        raise CausiloDBError(f"No column named {id_column!r}.") from None
    texts = source.map(_id_text)
    at = dict(zip(texts, range(len(source))))
    ids = data[id_column]
    if ids.duplicated().any():
        raise CausiloDBError(f"{answers} has the same {id_column!r} more than once.")
    lost = [v for v in ids if not v or v not in at]
    if lost:
        raise CausiloDBError(f"{len(lost):,} ids of {answers} are not in {table}, the first is {lost[0]!r}.")
    result = pd.DataFrame({id_column: source.iloc[[at[v] for v in ids]].to_numpy()})
    values = data[predicted]
    if not shares:
        result[target] = _numbers(values, answers)
        write_table(result, engine, out_table, schema=out_schema)
        return result
    if values.map(lambda v: not v.strip()).any():
        raise CausiloDBError(f"{answers} has a blank prediction.")
    # A label such as 01 stays text; 0 and 1 go back to numbers.
    whole = values.map(lambda v: re.fullmatch(r"0|-?[1-9]\d{0,17}", v) is not None).all()
    result[target] = values.astype("int64") if whole else values
    numbers = {c: _numbers(data[c], answers) for c in shares}
    result[f"{target}_probability"] = [
        numbers[f"probability_{v}"].iloc[i] if f"probability_{v}" in numbers else None for i, v in enumerate(values)]
    names = _class_columns(target, [c.removeprefix("probability_") for c in shares], [id_column])
    for name, c in zip(names, shares):
        result[name] = numbers[c]
    write_table(result, engine, out_table, schema=out_schema)
    return result
