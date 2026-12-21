from pathlib import Path

from piflib.core import open_image_set

# A directory with an `image-set.toml` that configures the reader, and the data in `raw/`.
with open_image_set("path/to/my-image-set", reader="generic") as image_set:
    report = image_set.write_to(Path("path/to/output"))

print(report.status)
