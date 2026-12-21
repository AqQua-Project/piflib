"""Local solar time and the bundled ephemeris it is computed with."""

from datetime import time

import pandas as pd
import pytest

from piflib.core.solar_time import get_solar_timer


def test_solar_time_is_computed_over_the_whole_range_of_the_ephemeris():
    rows = pd.DataFrame(
        {
            "image-datetime": pd.to_datetime(
                [
                    "1900-01-02T00:00:00Z",
                    "1987-07-04T03:15:30Z",
                    "2049-12-31T12:00:00Z",
                ],
                utc=True,
            ),
            "image-longitude": [-179.9, 0.0, 179.9],
        }
    )

    solar_times = get_solar_timer()(rows)

    assert solar_times.notna().all()
    assert list(solar_times.index) == list(rows.index)


# Local apparent solar time, from Skyfield's hour angle of the Sun; they also match the
# equation of time (the sundial is about 7 min behind the clock in late March and
# 3 min behind at the turn of the year).
@pytest.mark.parametrize(
    ("utc", "longitude", "solar_time"),
    [
        ("1905-03-21T12:00:00Z", 0.0, "11:53:11"),
        ("1987-07-04T03:15:30Z", -122.5, "19:01:15"),
        ("2000-01-01T12:00:00Z", 0.0, "11:56:43"),
        ("2024-11-03T23:59:59Z", 151.2, "10:21:13"),
        ("2049-12-31T12:00:00Z", 179.9, "23:56:26"),
    ],
)
def test_solar_time_is_the_local_apparent_solar_time(utc, longitude, solar_time):
    rows = pd.DataFrame(
        {
            "image-datetime": pd.to_datetime([utc], utc=True),
            "image-longitude": [longitude],
        }
    )

    [computed] = get_solar_timer()(rows)

    expected = time.fromisoformat(solar_time)
    seconds = (
        (computed.hour - expected.hour) * 3600
        + (computed.minute - expected.minute) * 60
        + (computed.second - expected.second)
    )
    assert abs(seconds) <= 2
