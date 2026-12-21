# PIFlib

PIFlib is a Python library for reading plankton-imaging datasets, converting them to the Plankton Imaging Format (PIF), and accessing processed data.

PIF was developed in the [AqQua](https://www.aqqua.life/) project.

The package is not available from a public package index; install a release from GitHub
with [uv](https://docs.astral.sh/uv/), e.g. `uv add git+https://github.com/AqQua-Project/piflib --tag v0.1.0` (see the
[installation instructions](https://aqqua-project.github.io/piflib/installation.html)).

- [Documentation](https://aqqua-project.github.io/piflib/)
- [Implementing a reader](docs/source/readers.rst)
- License: [MIT](LICENSE)

## Quick start

Convert a single image set, a directory with an `image-set.toml` and the data in `raw/`:

```python
from piflib.core import open_image_set

with open_image_set("path/to/my-image-set", reader="generic") as image_set:
    image_set.write_to("path/to/output")
```

or on the command line:

```bash
piflib convert path/to/my-image-set --reader generic --out path/to/output
```

A converted image set can be exported as EcoTaxa import archives with
`piflib export-ecotaxa path/to/output --out path/to/archives`.

Repositories and catalogs, which share defaults and LMDB key ranges between many image sets,
are optional; see the documentation.

## Your own data formats

Data that no built-in reader handles can often be read with the generic reader and a
*preprocessing function* that turns the source's own metadata files into the ones the reader
expects. For formats the generic reader cannot handle, write a reader.

Neither has to live in PIFlib: a package provides preprocessing functions and readers
through the entry point groups `piflib.preprocessing` and `piflib.readers`, and
`register_preprocessing` (from `piflib.readers.generic`) and `register_reader` (from
`piflib.core`) add one for the running process, e.g. in a notebook. See `examples/example_preprocessing.py`, `examples/example_reader.py`,
and the documentation of the generic reader and of implementing a source data reader.

## Contributing

This repository is a copy of PIFlib as developed in the AqQua project's own repository:
`develop` follows every change merged there, `main` holds the releases. Issues and pull
requests are welcome here. An accepted pull request is applied in the development
repository, crediting you as its author, and arrives here with the next update.

## Development

Dependencies are managed with [uv](https://docs.astral.sh/uv/); run the commands in this
directory:

```bash
uv sync --group docs
uv run pytest tests/
uv run ruff check src && uv run ruff format --check src
uv run pyright src
uv run sphinx-build -M html docs/source docs/build --fail-on-warning --nitpicky
```
