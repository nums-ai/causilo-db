# Changelog

## Unreleased

- `--window` without `--related` is refused instead of ignored.
- The README says how calls are charged from 1 January 2027 and what related
  tables send.

## 0.4.0

- `pull` and `predict` can add columns from related tables with `--related` and
  `--at`: the columns of the tables this one refers to, and a summary of the
  earlier rows of the tables around it. Only rows dated before each prediction
  are read. On PostgreSQL, MySQL, MariaDB, SQL Server, Oracle and SQLite.

## 0.3.1

- Spark and Databricks: the columns carried from the source keep their types.
  A DECIMAL(12,2) column was saved only as wide as the values at hand, so a
  later append of a larger value failed after its predictions were charged. A
  table saved by an earlier version stays narrow; write to a new one.

## 0.3.0

- `causilo-db pull` writes a table to CSV files, the rows with a value to one
  and the blank ones to another, and `causilo-db push` writes a file of
  predictions to a new table, matched by id. Neither calls the API.

## 0.2.3

- The check on the output table is stricter. A table is replaced only when its
  columns are those of an earlier result: every column a prediction adds and
  the same id column, and nothing else. A table with a target and one
  percentile, for example, used to pass. Appending allows further columns.
- SQLite: an output that is also the name of a temporary table is refused, as
  the write would go to the temporary table. A dot in a table's own name is
  not taken for a schema.
- Spark: an output that is also the name of a temporary view is refused, as the
  write would go to the table behind it.

## 0.2.2

- `predict_table`, for SQLAlchemy and for Spark, and the command line could
  replace the source table with the predictions when the output named the same
  table in another way, such as `out_schema="main"` in SQLite with
  `if_exists="replace"`. Replacing and appending now take only a table that
  holds an earlier prediction of the target; any other existing table is
  refused before any call is made. An output with the source's own table name
  also needs the schema of both tables.
- A classification target with a name of about 50 characters or more could have
  its predicted class, or its id column, clash with a class probability.
- Spark: a target with more than 64 classes is refused even when sampling the
  context would have dropped the rare ones, and whether a numeric target is
  read as classes is decided on every value.
- BigQuery: a 502 from the API, whose work was charged, is no longer retried.
  `deploy.sh` passes `CAUSILO_ENDPOINT` to the service.
- Numbers such as 100000.25 or 0.000001 are no longer read as whole numbers, so such a
  target is a regression.
- An answer with the wrong number of columns or classes raises `PartialPredictionError`
  with the charged calls.
- More than 4,095 features, the API's limit, are refused before any call.
- Classes are counted as the labels that are sent, also under a
  case-insensitive collation in PostgreSQL.
- The README's upgrade notes cover every adapter.

## 0.2.1

- The default API address is `https://api.causilo.com`. `api.nums.world`
  still serves the same API. If a firewall or a network rule allows only the
  old host, see "API key" in the README before upgrading.
- A call carries at most 300,000 rows, the API's limit. A table of up to 22
  features with more blank cells than fit used to be sent in one call and
  refused; it is now sent in several. This applies to every adapter, including
  the PostgreSQL function on the `http` extension and Snowflake.
- A classification target with more than 64 distinct values, the API's limit,
  is refused before any call is made, also with `task='clf'`. The check used to
  be 200 distinct text values, and none with `task='clf'`.

## 0.2.0

- A Snowflake Native App (`snowflake/native_app/`) with `CORE.PREDICT`, the
  Snowflake procedure packaged so that an account installs it as an
  application. `scripts/build_snowflake_app.py` generates it from the core and
  `scripts/deploy_snowflake_app.py` installs it in a test account and checks it
  on the example tables.
- A test fails when `sql/snowflake/install.sql` or the app's files are out of
  date with `causilo_db/core.py`.
- `sql/postgres/install_http.sql`: `causilo.predict` in PL/pgSQL on the `http`
  extension (pgsql-http 1.6 or later), for hosted PostgreSQL that allows that
  extension but not PL/Python, such as Supabase. Same arguments and result
  columns as the PL/Python function; the README lists where it differs.
- `docker/postgres-http.Dockerfile`, a PostgreSQL 17 with pgsql-http 1.6.1 for
  trying it.
- `scripts/live_check.py --function` checks an installed `causilo.predict`.
- The README's guidance on hosted PostgreSQL now names the services that allow
  each installer.
- A BigQuery remote function, `causilo_predict` and
  `causilo_predict_with_options`, backed by a Cloud Run service you deploy in
  your own project (`bigquery/`, with `deploy.sh` and `teardown.sh`). It takes
  table names, reads the table with its own service account, writes the result
  to a new table and returns a one-line summary. A call that BigQuery repeats
  or retries is predicted once.
- `scripts/bigquery_live_check.py` repeats the live check through the
  function.
- When a call fails after earlier calls of the same prediction completed,
  `predict_frame` raises `PartialPredictionError` (a `CausiloDBError`), which
  says how many calls were charged, counting a call whose answer came back but
  could not be used, even the first; the PL/pgSQL function and the Snowflake
  procedures say the same in their error. The BigQuery service keeps the
  output table and does not ask BigQuery to retry such a call.
- BigQuery: DATE columns are sent as seconds since 1970, as elsewhere; the id
  column is required; id and target names a load job could not write are
  refused before anything is paid for; the call fingerprint includes the
  source's last-modified time and a view's definition; dataset names in
  `ALLOWED_DATASETS` are compared case-sensitively; `teardown.sh` deletes only
  what `deploy.sh` created.
- `install_http.sql`: a call stopped by `statement_timeout` or a client cancel
  is cancelled at the API.

## 0.1.0

First release.

- `causilo-db predict` command line and `causilo_db.predict_table` for any
  SQLAlchemy database, with extras for PostgreSQL, MySQL and MariaDB, SQL
  Server, Oracle, ClickHouse, Trino, Redshift, BigQuery and Snowflake.
- `causilo_db.duckdb.predict`, and `causilo_db.spark.predict` and
  `predict_table` for Spark and Databricks.
- `causilo.predict`, a PL/Python function for PostgreSQL
  (`sql/postgres/install.sql`).
- `CAUSILO.PREDICT`, a stored procedure for Snowflake
  (`sql/snowflake/install.sql`).
- A Databricks notebook (`notebooks/databricks_predict.py`).
- The id column, `if_exists`, the output table and the target are checked
  before any call is made, so a mistake costs nothing.
