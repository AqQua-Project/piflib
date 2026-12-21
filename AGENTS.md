# PIFlib Agent Instructions

Use project docs for general onboarding and workflow details.

## Required Tooling

Use `uv` for Python dependency management and runtime commands.

## Change Validation

Before finalizing code changes, run the checks of the [CI configuration](.github/workflows/ci.yml) from this directory:
`uv run pytest tests/`, `uv run ruff check src`, `uv run ruff format --check src`,
`uv run pyright src`, and for documentation changes
`uv run --group docs sphinx-build -M html docs/source docs/build --fail-on-warning --nitpicky`.

## Source-Format Readers

Consult the [guide to implementing a source data reader](docs/source/readers.rst) when a task involves implementing or modifying source-format readers (`Repository`, `ImageSet`, `ImageBundle`, or `ImageAccessor` behavior).
