from pathlib import Path

import pytest

from piflib.readers.ifcb import (
    FilesetIFCBImageBundle,
    IFCBImageSet,
    ZipIFCBImageBundle,
)


@pytest.fixture
def fileset_bundle(plain_ifcb_image_set) -> FilesetIFCBImageBundle:
    return FilesetIFCBImageBundle(
        plain_ifcb_image_set.data_path / "IFCB1_2006_161_045357",
        image_set=plain_ifcb_image_set,
    )


@pytest.fixture
def fileset_bundle_latlong(plain_ifcb_image_set) -> FilesetIFCBImageBundle:
    return FilesetIFCBImageBundle(
        plain_ifcb_image_set.data_path / "D20231017T223602_IFCB113",
        image_set=plain_ifcb_image_set,
    )


@pytest.fixture
def zip_bundle(plain_ifcb_image_set) -> ZipIFCBImageBundle:
    return ZipIFCBImageBundle(
        plain_ifcb_image_set.data_path / "IFCB1_2006_189_050524.zip",
        plain_ifcb_image_set,
    )


@pytest.fixture
def sb_image_set_path(ifcb_repo_path):
    return Path(ifcb_repo_path, "sb-ifcb-image-set")


@pytest.fixture
def sb_ifcb_image_set(ifcb_repo, sb_image_set_path):
    yield IFCBImageSet.from_path(sb_image_set_path, ifcb_repo)


@pytest.fixture
def scs_image_set_path(ifcb_repo_path):
    return Path(ifcb_repo_path, "scs-ifcb-image-set")


@pytest.fixture
def scs_ifcb_image_set(ifcb_repo, scs_image_set_path):
    yield IFCBImageSet.from_path(scs_image_set_path, ifcb_repo)
