"""A preprocessing function for the generic reader, tried out without packaging it.

The image set holds a zip of images sorted into one folder per class and a list of
the images with the station each was sampled at. The function turns that list into
the metadata file the generic reader reads, with each image's position taken from a
station table in ``args``. The relevant part of its ``image-set.toml``:

.. code-block:: toml

   [generic.bundle]
   file = "IFCB_images.zip"

   [generic.bundle.meta]
   metadata-file = "metadata.csv"
   metadata-location = "preprocessed"
   parent-as-label = true

   [generic.preprocessing]
   func = "preprocess_station_list"
   in-files = { csv-file = "list_of_images.csv" }

   [generic.preprocessing.args.stations]
   "Sarno river" = { latitude = 40.72, longitude = 14.48 }
   "Torre del Greco" = { latitude = 40.78, longitude = 14.37 }
"""

from pathlib import Path

import pandas as pd

from piflib.core import open_image_set
from piflib.readers.generic import register_preprocessing


def preprocess_station_list(
    in_files: dict[str, Path], args: dict, output_dir: Path
) -> None:
    images = pd.read_csv(in_files["csv-file"])  # columns ROI, class, sampling_station
    stations = pd.DataFrame.from_dict(args["stations"], orient="index")
    image_paths = "IFCB_images/" + images["class"] + "/" + images["ROI"] + ".png"
    metadata = pd.DataFrame(
        {
            "image-name": image_paths,
            "image-latitude": images["sampling_station"].map(stations["latitude"]),
            "image-longitude": images["sampling_station"].map(stations["longitude"]),
        }
    )
    metadata.to_csv(output_dir / "metadata.csv", index=False)


if __name__ == "__main__":
    register_preprocessing("preprocess_station_list", preprocess_station_list)

    with open_image_set("path/to/my-image-set", reader="generic") as image_set:
        image_set.write_to(Path("path/to/output"))
