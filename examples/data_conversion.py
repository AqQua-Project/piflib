from pathlib import Path

from piflib.core import RepositoryCatalog, assign_ids

catalog = RepositoryCatalog("path/to/repository-catalog")

# Writes the new IDs into the catalog's TOML files, which have to be kept: the IDs
# determine the LMDB keys of the converted data.
assign_ids(catalog)

# Only repositories and image sets with an ID are converted, the others are skipped.
catalog.write(Path("path/to/output"), n_workers=4)
