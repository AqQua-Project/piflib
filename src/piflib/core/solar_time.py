"""Local solar time computed from longitude and UTC time."""

import importlib.resources
from collections.abc import (
    Callable,
)

import numpy as np
import pandas as pd
import pyarrow as pa
import skyfield.api


# Only the segments that the apparent position of the Sun seen from the Earth needs (Sun,
# Earth, Earth-Moon barycenter, and Jupiter and Saturn for the deflection of light), for
# the full range of JPL's DE421, which keeps the package 9 MiB smaller than all of DE421:
#   python -m jplephem excerpt --targets 3,5,6,10,399 1900/1/1 2050/1/1 de421.bsp \
#       de421_sun_earth.bsp
_EPHEMERIS_FILE = "de421_sun_earth.bsp"


def get_solar_timer() -> Callable:
    """Function to convert longitude information and datetime of a recording into
    the local solar time information
    """

    eph = skyfield.api.load_file(
        str(importlib.resources.files("piflib") / "data" / _EPHEMERIS_FILE)
    )
    timescale = skyfield.api.load.timescale()

    def utc_longitude_to_solar_time(metadata: pd.DataFrame) -> pd.Series:
        """Function that takes a dataframe that contains at least longitudinal
        ('image-longitude') and datetime ('image-datetime) information and returns
        the local solar time in milliseconds for each row.

        Parameters
        ----------
        metadata: pd.DataFrame
            Input metadata dataframe with one row per image sample; has to contain
            a 'image-longitude' column with the longitude information and a
            'image-datetime column with the recording date and time of each sample.

        Returns
        -------
        pd.Series
            Returns the local solar time in milliseconds of each row, computed by
            combining longitude and datetime.
        """
        image_datetimes = timescale.from_datetimes(metadata["image-datetime"].tolist())

        astrometric = eph["earth"].at(image_datetimes).observe(eph["sun"]).apparent()  # pyright: ignore
        # Apparent sidereal time counts from the equinox of date, so the right ascension
        # must too; radec() without an epoch refers to J2000, which shifts the solar
        # time by about 3.4 s per year away from 2000.
        ra = astrometric.radec(epoch="date")[0].hours

        # Local sidereal time = GAST + longitude offset
        gast = image_datetimes.gast
        lst = (gast + metadata["image-longitude"].to_numpy() / 15.0) % 24  # pyright: ignore

        # Hour angle
        ha = (lst - ra) % 24

        # Solar time = hour angle + 12h
        sol_hours = (ha + 12.0) % 24

        # Truncated to whole seconds, the sub-second digits of an ephemeris hour
        # angle are not meaningful. The stored type is `time32[ms]` only because
        # parquet has no seconds-resolution time type.
        # `% 86400` guards some rounding edge cases
        seconds = (sol_hours * 3600).astype(np.int32) % 86400
        return pd.Series(
            seconds * 1000, index=metadata.index, dtype=pd.ArrowDtype(pa.time32("ms"))
        )

    return utc_longitude_to_solar_time
