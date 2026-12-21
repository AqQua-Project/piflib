# %% [markdown]
# # Example: Read IFCB data and write PIF
#
# This executable tutorial uses a small IFCB dataset included in the repository to
# demonstrate reading a dataset, accessing an image and its metadata, and converting the
# dataset to the Plankton Imaging Format (PIF).
# Run it from a repository checkout; no separate data download is needed.
#
# A catalog can contain multiple repositories using different readers, although this
# example filters to IFCB. This generality grew from the library's original use for
# converting AqQua datasets.

# %%
import tempfile
from pathlib import Path

from IPython.display import display
from PIL import Image

from piflib.core import RepositoryCatalog
from piflib.readers.pif import PifImageSet

# %%
source_root = Path("../../tests/data-repo-catalog")
repository_catalog = RepositoryCatalog(source_root, inclusion_patterns=["ifcb"])

# %% [markdown]
# Load one image and its metadata, then convert the image set to PIF. The
# output goes to a temporary directory so the notebook does not leave generated
# files in the checkout. The output is removed when the kernel exits; choose
# another path to keep it.

# %%
pif_output = tempfile.TemporaryDirectory(prefix="pif-quickstart-")
pif_root = Path(pif_output.name)

with repository_catalog:
    repository = next(iter(repository_catalog))
    with repository:
        image_set = repository.find("plain-ifcb-image-set")
        with image_set:
            work_unit = next(iter(image_set.work_units()))
            with work_unit:
                image_bundle = next(iter(work_unit))
                with image_bundle:
                    metadata = image_bundle.metadata.copy()
                    image_index = metadata.index[0]
                    image = image_bundle.images[image_index].copy()

            print(f"Image shape (C x H x W): {image.shape}")
            metadata.head()
            conversion_report = image_set.write(
                source_root, pif_root, lmdb_key_initial=0
            )

print(
    f"Conversion status: {conversion_report.status}; "
    f"images converted: {conversion_report.num_samples_converted}"
)

# %%
pif_image_set_path = pif_root / "ifcb" / image_set.path.name
pif_image_set = PifImageSet.from_path(pif_image_set_path)

with pif_image_set:
    work_unit = next(iter(pif_image_set.work_units()))
    with work_unit:
        image_bundle = next(iter(work_unit))
        with image_bundle:
            pif_metadata = image_bundle.metadata
            display(Image.fromarray(image_bundle.images[pif_metadata.index[0]][0]))
            display(pif_metadata[["image-name", "image-height", "image-width"]].iloc[0])

# %%
