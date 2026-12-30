"""causilo-db command line: predict the blank cells of a column of a database table."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .core import DEFAULT_ENDPOINT, CausiloDBError
from .files import pull_table, push_table
from .related import Related
from .sql import predict_table

EPILOG = f"""example:
  export CAUSILO_API_KEY=csl_...
  causilo-db predict postgresql+psycopg://user@host/shop customers churn \\
      --id customer_id --out customers_churn_prediction

Get an API key at https://causilo.com and set CAUSILO_API_KEY.
The API defaults to {DEFAULT_ENDPOINT}. Set CAUSILO_ENDPOINT to override it.
Calls are billed to that key. See https://causilo.com/docs/ for API documentation."""


def _add_related_options(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("related tables", "Add columns from tables that refer to this one or that it refers to. "
                             "Only rows dated before --at are read from a table with a time.")
    g.add_argument("--related", metavar="TABLES", help="comma-separated tables to add, or all")
    g.add_argument("--at", metavar="COLUMN", help="the column with the time at which each row is predicted")
    g.add_argument("--window", type=int, metavar="DAYS", help="length of the recent period (default: 30)")
    g.add_argument("--link", action="append", default=[], metavar="TABLE.COLUMN=TABLE.COLUMN",
                   help="a reference the database does not declare, from the column that refers to the key; repeatable")
    g.add_argument("--time", action="append", default=[], metavar="TABLE.COLUMN",
                   help="the column that says when a row of a table happened, when it has several; repeatable")


def _related(args: argparse.Namespace) -> Related | None:
    if not args.related:
        if args.at or args.link or args.time or args.window is not None:
            raise CausiloDBError("--at, --window, --link and --time go with --related.")
        return None
    if not args.at:
        raise CausiloDBError("--related needs --at, the column with the time at which each row is predicted.")
    links, times = {}, {}
    for item in args.link:
        left, equals, right = item.partition("=")
        if not equals:
            raise CausiloDBError(f"--link {item!r} must be written as table.column=table.column.")
        links[left.strip()] = right.strip()
    for item in args.time:
        table, dot, column = item.rpartition(".")
        if not dot:
            raise CausiloDBError(f"--time {item!r} must be written as table.column.")
        times[table] = column
    names = [t.strip() for t in args.related.split(",") if t.strip()]
    return Related(at=args.at, tables="all" if names == ["all"] else names, window_days=30 if args.window is None else args.window,
                   links=links, times=times)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="causilo-db", description="Predict the blank cells of a database column with the hosted Causilo API.",
        epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"causilo-db {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="predict the blank cells of a column", epilog=EPILOG,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("url", help="SQLAlchemy URL, e.g. postgresql+psycopg://user@host/db "
                               "(a password here shows in shell history; prefer the driver's password file)")
    p.add_argument("table", help="the table to read (see --schema)")
    p.add_argument("target", help="the column whose blank cells are predicted")
    p.add_argument("--schema", help="the schema of the table")
    p.add_argument("--where", help="SQL condition choosing the rows to read")
    p.add_argument("--id", dest="id_column", help="a column that identifies rows; not used as a feature")
    p.add_argument("--features", help="comma-separated feature columns (default: all others)")
    p.add_argument("--task", choices=["clf", "reg"], help="classification or regression (default: inferred)")
    p.add_argument("--out", dest="out_table", help="write the result to this table")
    p.add_argument("--out-schema", help="the schema of the result table")
    p.add_argument("--if-exists", choices=["fail", "replace", "append"], default="fail",
                   help="when the result table exists (default: fail, checked before predicting)")
    _add_related_options(p)
    p = sub.add_parser("pull", help="write a table to CSV files; nothing is predicted")
    p.add_argument("url", help="SQLAlchemy URL")
    p.add_argument("table", help="the table to read (see --schema)")
    p.add_argument("target", help="the column to predict")
    p.add_argument("--id", dest="id_column", required=True, help="a column with one value for each row")
    p.add_argument("--schema", help="the schema of the table")
    p.add_argument("--where", help="SQL condition choosing the rows to read")
    p.add_argument("--features", help="comma-separated feature columns (default: all others)")
    p.add_argument("--history", default="history.csv", help="file for the rows with a value (default: %(default)s)")
    p.add_argument("--new", default="new.csv", help="file for the rows to predict (default: %(default)s)")
    _add_related_options(p)
    p = sub.add_parser("push", help="write a CSV file of predictions to a new table")
    p.add_argument("url", help="SQLAlchemy URL")
    p.add_argument("answers", help="the CSV file: the id column, prediction and any probability_<class> columns")
    p.add_argument("table", help="the table the rows came from (see --schema)")
    p.add_argument("target", help="the column that was predicted")
    p.add_argument("--id", dest="id_column", required=True, help="the id column given to pull")
    p.add_argument("--schema", help="the schema of the table")
    p.add_argument("--out", dest="out_table", required=True, help="the new table")
    p.add_argument("--out-schema", help="the schema of the new table")
    args = parser.parse_args(argv)

    try:
        if args.command == "pull":
            known, blank, notes = pull_table(
                args.url, args.table, args.target, id_column=args.id_column, history=args.history, new=args.new,
                schema=args.schema, where=args.where, related=_related(args),
                features=[f.strip() for f in args.features.split(",") if f.strip()] if args.features else None)
            print(f"{known:,} rows written to {args.history}" + (f", {blank:,} to {args.new}" if blank else ""),
                  file=sys.stderr)
            for note in notes:
                print(f"note: {note}", file=sys.stderr)
            return 0
        if args.command == "push":
            result = push_table(args.url, args.answers, args.table, args.target, id_column=args.id_column,
                                out_table=args.out_table, schema=args.schema, out_schema=args.out_schema)
            print(f"{len(result):,} predictions written to {args.out_table}", file=sys.stderr)
            return 0
        result, pred = predict_table(
            args.url, args.table, args.target, schema=args.schema, where=args.where,
            id_column=args.id_column, task=args.task,
            features=[f.strip() for f in args.features.split(",") if f.strip()] if args.features else None,
            out_table=args.out_table, out_schema=args.out_schema, if_exists=args.if_exists, related=_related(args),
        )
    except CausiloDBError as exc:
        print(f"causilo-db: {exc}", file=sys.stderr)
        saved = getattr(exc, "result", None)
        if saved is not None:
            # Paid for but not written: keep it on stdout rather than lose it.
            saved.to_csv(sys.stdout, index=False)
            print("causilo-db: the predictions were printed to stdout instead", file=sys.stderr)
        return 2
    except ModuleNotFoundError as exc:
        print(f"causilo-db: the driver {exc.name!r} is not installed; install the matching extra, "
              'e.g. pip install "causilo-db[postgres]", and check the URL prefix', file=sys.stderr)
        return 2
    except Exception as exc:  # database and API errors: one line, not a traceback
        first = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        print(f"causilo-db: {type(exc).__name__}: {first}", file=sys.stderr)
        return 2
    summary = (f"{pred.n_query:,} blank cells of {pred.target} predicted from {pred.n_context:,} rows "
               f"({'regression' if pred.task == 'reg' else 'classification'}, {pred.calls} call(s))")
    print(summary, file=sys.stderr)
    for note in pred.notes:
        print(f"note: {note}", file=sys.stderr)
    if args.out_table:
        print(f"written to {args.out_table}", file=sys.stderr)
    else:
        result.to_csv(sys.stdout, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
