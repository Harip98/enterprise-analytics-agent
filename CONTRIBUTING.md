# Contributing

Python 3.12 with [uv](https://docs.astral.sh/uv/). Install with `uv sync --locked`.

Run these before opening a pull request:

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
uv run python scripts/check.py   # full suite; needs the local PostgreSQL container
```

`scripts/check.py` **replaces the rows** in the database named in `.env`. Point it only at
a dedicated synthetic database. Plain `pytest` skips database tests.

## Conventions

- Unit tests need neither PostgreSQL nor model credentials.
- Money is `Decimal` / `NUMERIC`. Net revenue subtracts discounts and refunds.
- All data is synthetic. Inference and tracing stay off by default.
- Report measured results only, and label scripted-fixture results as such.
- Never commit credentials, generated databases or local environments.
- Record significant design choices in [docs/decisions](docs/decisions).
