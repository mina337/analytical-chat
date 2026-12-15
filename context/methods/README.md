# Methods

One file per metric or formula the agent may apply. The agent sees each method's `name` and `when_to_use` line,
reads the whole file when a question matches, chooses the parameters, and states them on the dashboard.

A file starts with a TOML header between `+++` lines:

- `name` (the file name), `title`, `kind` (`description`, `sql` or `python`), `when_to_use`
- `needs`, `produces`, `check`, `show_as`: plain sentences for the agent
- `[parameters.<name>]`: `type` (number, integer, string, boolean, list, object), `default`, `range`, `choices`, `guidance`
- `[inputs.<name>]` (python): the tables the method takes, with required `columns`
- `[functions.<name>]` (sql): `args` and a one-expression `sql` body, created as a DuckDB function at start-up
- `[example]`: `inputs` (SQL per input table), `parameters` and `check_sql`, a query that must return true.
  `{result}` in it is the method's output. `make eval-datachat` runs every example.

Below the header, explain the maths, the steps, pitfalls and how to read the result. A `python` method also needs
`<name>.py` with `run(inputs: dict[str, DataFrame], parameters: dict, data_dir: Path) -> DataFrame`; it runs in an
isolated process (no network where the OS allows, a time limit, no keys in its environment).
