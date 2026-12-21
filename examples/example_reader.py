import functools
from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from piflib.core.base import (
    ImageBundle,
    ImageSet,
    Representable,
    SimpleWorkUnit,
)


# An image accessor acts like a dictionary to access images by their index.
# It can be used to load images on demand, which is useful for large datasets
# (like the ones we're dealing with).
class ExampleImageAccessor(Mapping[int, np.ndarray], Representable):
    def __init__(self, image_bundle: "ExampleImageBundle") -> None:
        super().__init__()

        self.image_bundle = image_bundle

    def __getitem__(self, key: int) -> np.ndarray:
        # Lookup img_file_name.
        # Here, we assume that the metadata DataFrame has a column "img_file_name"
        # that contains the file names of the images.
        img_file_name = self.image_bundle.raw_metadata.loc[key, "img_file_name"]

        # Load image file
        image = self._load_image(img_file_name)

        return image

    def _load_image(self, img_file_name: str) -> np.ndarray:
        # Implement the logic to load the image from the file.
        # This could be a simple file read operation, or more complex logic
        # depending on how the images are stored (e.g., in a zip file).
        ...

    def __iter__(self) -> Iterator[int]:
        # Return an iterator over the keys (image indices)
        return iter(self.image_bundle.raw_metadata.index)

    def __len__(self) -> int:
        # Return the number of images
        return len(self.image_bundle)

    def __repr__(self) -> str:
        # TODO: Insert relevant arguments to identify the accessor

        # In this example, we just use the image bundle.
        return self._repr_format(self.image_bundle)


# An ImageBundle is the smallest sub-unit of an image set that can be processed independently.
# It contains the images and their metadata.
class ExampleImageBundle(ImageBundle):
    # These methods need to be implemented
    @functools.cached_property
    def raw_metadata(self) -> pd.DataFrame:  # type: ignore
        # Load raw image metadata and return as a Pandas DataFrame.
        ...

    @property
    def _metadata(self) -> pd.DataFrame:
        # Convert raw image metadata to the PIF metadata format.
        # Further information is added automatically by the base class.
        ...

    @functools.cached_property
    def images(self) -> Mapping[int, np.ndarray]:
        # Provide access to the images.

        # In the simplest case, a dict could be returned
        # that maps an integer row index to the image array.
        #
        #   return {i: get_image(i) for i, image in self.metadata.index}
        #
        # However, loading all images at once might not be efficient for large datasets.
        #
        # Therefore, it makes more sense to implement
        # a custom accessor class that acts like a dictionary.
        return ExampleImageAccessor(self)

    def close(self):
        # Implement if any resources need to be released.
        # For example, if the image bundle opens files (like archives or metadata tables),
        # they should be closed here.

        super().close()

    def __len__(self) -> int:
        # Return the number of images in the bundle.
        return len(self.raw_metadata)

    def __repr__(self) -> str:
        # TODO: Insert relevant arguments to identify the bundle
        return self._repr_format(...)


class ExampleImageSet(ImageSet):
    """An example image set."""

    # At least the `work_units` method must be implemented
    def work_units(self) -> list[SimpleWorkUnit]:
        # A work unit is a collection of image bundles that should be processed together
        # to optimize performance.
        #
        # SimpleWorkUnit can be used if no special handling is necessary to prepare a work unit.
        # If more complex processing is needed (e.g. extracting archives, preprocessing, ...), implement a custom WorkUnit class.
        #
        # Here, we assume that the image bundles are stored in a directory structure and that each bundle is a zip file.
        # (This is just an example; adjust the logic as needed for your data structure.)

        work_units = []
        for work_unit_path in self.path.iterdir():
            if not work_unit_path.is_dir():
                continue

            work_units.append(
                SimpleWorkUnit(
                    [
                        ExampleImageBundle(bundle_path, self)
                        for bundle_path in work_unit_path.glob("*.zip")
                    ]
                )
            )

        return work_units


# Register the reader under the name repositories give as their repository-type; a
# package offers its readers through the piflib.readers entry point group instead.
if __name__ == "__main__":
    from piflib.core import open_image_set, register_reader

    register_reader("example", ExampleImageSet)

    with open_image_set("path/to/my-image-set", reader="example") as image_set:
        image_set.write_to(Path("path/to/output"))
