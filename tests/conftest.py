import importlib
import shutil
from collections.abc import Callable, Iterable, Sequence
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
import slugify
import tifffile
from PIL import Image

from piflib.core import (
    ImageSet,
    Repository,
    RepositoryCatalog,
    SimpleWorkUnit,
    Settings,
)
from piflib.core import plugins
from piflib.core.plugins import PluginRegistry
from piflib.core.base import raw_settings_path
from piflib.readers.generic import GenericImageBundle, GenericImageSet
from piflib.readers.ifcb import IFCBImageSet


@pytest.fixture(scope="session")
def repo_catalog_path(tmp_path_factory):
    """Path to the repository catalog test data."""

    tmp_repo_catalog_path = tmp_path_factory.mktemp("repo_catalog")

    # Copy the source data to a temp location to avoid modifying the source data
    shutil.copytree(
        Path(__file__).parent / "data-repo-catalog",
        tmp_repo_catalog_path,
        dirs_exist_ok=True,
    )

    return tmp_repo_catalog_path


#: The one work unit the dummy image sets are laid out in, below ``data_path``.
_WORKUNIT_DIR = "workunit"

#: What a mask file is called, relative to the image it belongs to. Public
#: because a test that goes looking for the files needs the same convention.
MASK_SUFFIX = "-mask"

#: Mask reader config, added to the settings only when a test asks for masks.
#: ``one-plane-per-object`` takes the binary plane-per-object layout that
#: :py:func:`_store_masks` writes, which is the packing's own output undone.
_MASKS_CONFIG = {
    "norm-type": "one-plane-per-object",
    "extension": ".tif",
    "use-tifffile": True,
}


@pytest.fixture
def dummy_image_set_settings() -> dict[str, dict[str, Any]]:
    return dict(
        meta={
            "image-set-name": "dummy-image-set",
            "image-set-handle": "https://example.com/dummy-image-set",
            "image-set-copyright": "Dummy Copyright",
            "image-set-sensor": "dummy-sensor",
            "image-set-sensor-family": "dummy-sensor-family",
            "image-set-spectral-resolution": "grayscale",
            "image-set-channel": [{"name": "grayscale", "kind": "brightfield"}],
        },
        **{
            "aqqua-internal": True,
            "data-sharing": {
                "dsf-response-id": 99993,
                "dsf-dataset-id": "dummy",
                "allow-geospatial-exploration": True,
                "allow-annotations": True,
            },
        },
        generic={
            # One work unit holding one directory per bundle, rather than the
            # "single" layout of one work unit that *is* the bundle: the bundles of
            # a work unit share its lmdb, and a test that wants to see one bundle
            # affect another needs them to sit in the same one.
            "format": "filesystem",
            "workunits": {"glob": _WORKUNIT_DIR},
            "bundle": {
                "glob": "*",
                "images": {"extension": ".png"},
                # json rather than csv: a csv cell holds one scalar, so nested
                # `image-annotations` would not survive the trip through the reader
                "meta": {"metadata-file": "metadata.json"},
            },
        },
    )


@pytest.fixture
def dummy_bundle_metadata() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "image-name": ["image1.png", "image2.png"],
            "image-datetime": pd.to_datetime(
                ["2023-01-01T15:17:00+00:00", "2023-01-02T15:17:00+00:00"]
            ),
            "image-latitude": [23.79, 56.37],
            "image-longitude": [-32.26, 3.09],
            "image-depth-meters": [7.5, 9.0],
            "image-pixel-size-um": [1.0, 1.0],
            "image-annotations": ["speciesA", "speciesB"],
        },
        index=pd.RangeIndex(2),
    )


def create_dummy_images(
    n: int,
    n_channels: int,
) -> list[np.ndarray]:
    """Create dummy images with the specified number of channels."""
    return [
        np.random.randint(0, 256, (n_channels, 3, 3), dtype=np.uint8) for _ in range(n)
    ]


def _store_images(
    dest: Path,
    images: Iterable[np.ndarray],
    image_names: Iterable[str],
) -> None:
    """Store dummy images (channel-first) in the specified destination directory."""
    for img, img_name in zip(images, image_names):
        img_path = dest / img_name
        img_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "RGB" if img.shape[0] == 3 else "L"
        img = np.squeeze(
            np.moveaxis(img, 0, -1)
        )  # PIL expects channel-last and 2D for grayscale
        Image.fromarray(img, mode=mode).save(img_path)


def _store_masks(
    dest: Path,
    masks: Sequence[np.ndarray | None],
    image_names: Iterable[str],
) -> list[str | None]:
    """Write each mask beside the image it belongs to, and name it for the metadata.

    A multi-page tiff, because a mask has one plane per object and PIL has no way
    to hold that. The returned column is ``_image-mask-source``, which is how a
    preprocessing step hands masks to :py:class:`GenericMaskAccessor`: by name,
    without an extension, which the reader takes from its own config.
    """
    sources: list[str | None] = []
    for mask, image_name in zip(masks, image_names):
        if mask is None:
            sources.append(None)
            continue
        sources.append(source := f"{Path(image_name).stem}{MASK_SUFFIX}")
        tifffile.imwrite(dest / f"{source}.tif", mask)
    return sources


def _write_bundles(
    data_path: Path,
    bundles: Sequence[
        tuple[pd.DataFrame, Iterable[np.ndarray], Sequence[np.ndarray | None] | None]
    ],
) -> None:
    """Lay out one work unit holding one directory per bundle, in order.

    The bundle directory names are what :py:data:`_WORKUNIT_DIR`'s ``glob`` picks
    up, so they only have to be distinct.
    """
    for i, (metadata, images, masks) in enumerate(bundles):
        (bundle_path := data_path / _WORKUNIT_DIR / f"bundle-{i}").mkdir(parents=True)
        if masks is not None:
            metadata = metadata.assign(
                **{
                    "_image-mask-source": pd.Series(
                        _store_masks(bundle_path, masks, metadata["image-name"]),
                        dtype=object,
                    )
                }
            )
        metadata.to_json(
            bundle_path / "metadata.json", orient="records", date_format="iso"
        )
        _store_images(bundle_path, images, image_names=metadata["image-name"])


@pytest.fixture
def dummy_repository_catalog(
    tmp_path,
    dummy_image_set_settings,
    dummy_bundle_metadata,
) -> RepositoryCatalog:
    """Fixture to provide a temporary repository catalog for tests."""
    repo_catalog_path = tmp_path / "repository_catalog"

    catalog_settings = Settings(
        raw_settings_path(repo_catalog_path, RepositoryCatalog.SETTINGS_FILE_STEM),
        data={
            "repository-ids": {
                (_repo_uuid := "ce8d7d01-3ab1-4383-9b7e-b36a40018701"): 0
            }
        },
    )
    catalog_settings.save()
    repo_catalog = RepositoryCatalog(repo_catalog_path)

    repo_path = repo_catalog_path / "dummy_repo"
    repo_settings = {
        "meta": {
            "repository-name": "dummy-repository",
            "repository-type": "generic",
            "repository-uuid": _repo_uuid,
        }
    }
    repo = Repository.create_at(
        repo_path,
        repo_catalog,
        repo_settings,
    )

    img_set_path = repo_path / "dummy_image_set"
    image_set = GenericImageSet.create_at(img_set_path, repo, dummy_image_set_settings)
    repo.settings["image-set-ids"] = {image_set.settings["meta"]["image-set-uuid"]: 0}
    repo.settings.save()

    _write_bundles(
        image_set.data_path,
        [
            (
                dummy_bundle_metadata,
                create_dummy_images(
                    len(dummy_bundle_metadata),
                    len(dummy_image_set_settings["meta"]["image-set-channel"]),
                ),
                None,
            )
        ],
    )

    return repo_catalog


@pytest.fixture
def processed_repository_catalog(dummy_repository_catalog):
    """Processed dummy repository catalog with `pif_croissant.json` dataset
    description at its root path."""
    dest = dummy_repository_catalog.path.parent / "processed"
    dummy_repository_catalog.write(dest, verbose=True)
    croissant_path = (
        Path(__file__).parent.parent / "docs" / "source" / "pif_croissant.json"
    )
    shutil.copyfile(
        croissant_path,
        dest / croissant_path.name,
    )
    return RepositoryCatalog(dest)


@pytest.fixture
def dummy_repository(dummy_repository_catalog) -> Repository:
    """Fixture to provide a temporary repository for tests."""
    return next(iter(dummy_repository_catalog))


@pytest.fixture
def dummy_image_set(dummy_repository) -> GenericImageSet:
    """Fixture to provide a temporary image set for tests."""
    return next(iter(dummy_repository))


@pytest.fixture
def dummy_work_unit(dummy_image_set) -> SimpleWorkUnit:
    return dummy_image_set.work_units()[0]


@pytest.fixture
def dummy_image_bundle(dummy_work_unit) -> GenericImageBundle:
    """Fixture to provide a temporary image bundle for tests."""
    return next(iter(dummy_work_unit))  # pyright: ignore[reportReturnType]


@pytest.fixture
def empty_config_image_set_path(dummy_repository) -> Path:
    """Fixture to provide an image set directory path with an empty image-set.toml"""
    image_set_path = dummy_repository.path / "empty_config"
    image_set_path.mkdir()
    raw_settings_path(image_set_path, ImageSet.SETTINGS_FILE_STEM).touch()
    return image_set_path


@pytest.fixture
def make_dummy_image_set_and_bundle(
    dummy_repository, dummy_image_set_settings, dummy_bundle_metadata
) -> Callable[..., tuple[GenericImageSet, GenericImageBundle]]:
    """Factory fixture to create a dummy image set and its bundles.

    `bundle_metadata`, `images` and `masks` take either one bundle's worth or, to
    put several bundles in the one work unit, a sequence of them.

    Returns the image set and its *first* bundle -- the only one in the usual
    single-bundle case. A test that wants the others asks the image set for them,
    with `list(image_set.work_units()[0])`.
    """

    def _create(
        image_set_settings: dict[str, Any] | None = None,
        bundle_metadata: pd.DataFrame | Sequence[pd.DataFrame] | None = None,
        images: Sequence[np.ndarray] | Sequence[Sequence[np.ndarray]] | None = None,
        masks: Sequence[np.ndarray | None]
        | Sequence[Sequence[np.ndarray | None]]
        | None = None,
        image_set_name: str = "Dummy Factory Image Set",
    ) -> tuple[GenericImageSet, GenericImageBundle]:
        image_set_settings = image_set_settings or dummy_image_set_settings
        image_set_settings.setdefault("generic", dummy_image_set_settings["generic"])
        image_set_settings.setdefault("meta", {})["image-set-name"] = image_set_name
        given_metadata: pd.DataFrame | Sequence[pd.DataFrame] = (
            dummy_bundle_metadata if bundle_metadata is None else bundle_metadata
        )
        metadata_per_bundle: list[pd.DataFrame] = (
            [given_metadata]
            if isinstance(given_metadata, pd.DataFrame)
            else list(given_metadata)
        )
        n_channels = len(image_set_settings["meta"]["image-set-channel"])
        images_per_bundle: list[Sequence[np.ndarray]]
        if images is None:
            images_per_bundle = [
                create_dummy_images(len(metadata), n_channels)
                for metadata in metadata_per_bundle
            ]
        else:
            given = list(images)
            # one bundle's images are arrays, several bundles' are sequences of them
            images_per_bundle = (
                [given]  # pyright: ignore[reportAssignmentType]
                if isinstance(given[0], np.ndarray)
                else [list(bundle_images) for bundle_images in given]
            )
        # A mask per image, `None` where an image has none. With several bundles
        # that is one such sequence per bundle. Masks turn the reader's mask
        # support on, so the config goes in only when a test asks for them.
        masks_per_bundle: list[Sequence[np.ndarray | None] | None]
        if masks is None:
            masks_per_bundle = [None] * len(metadata_per_bundle)
        else:
            masks_per_bundle = (
                [masks]  # pyright: ignore[reportAssignmentType]
                if len(metadata_per_bundle) == 1
                else list(masks)  # pyright: ignore[reportArgumentType]
            )
            image_set_settings["generic"]["bundle"]["masks"] = _MASKS_CONFIG

        img_set_path = dummy_repository.path / slugify.slugify(image_set_name)
        image_set = GenericImageSet.create_at(
            img_set_path, dummy_repository, image_set_settings
        )
        dummy_repository.settings["image-set-ids"][
            image_set_settings["meta"]["image-set-uuid"]
        ] = 0
        dummy_repository.settings.save()

        _write_bundles(
            image_set.data_path,
            list(zip(metadata_per_bundle, images_per_bundle, masks_per_bundle)),
        )
        # The first bundle, which is the only one unless several metadata frames
        # were given; `list()` here would exhaust the work unit's generator and so
        # run the cleanup that an archive-backed one holds open.
        bundle = next(iter(image_set.work_units()[0]))
        return image_set, cast(GenericImageBundle, bundle)

    return _create


@pytest.fixture
def ifcb_repo_catalog(repo_catalog_path):
    """Create a proper repository catalog from the test data."""
    return RepositoryCatalog(repo_catalog_path, inclusion_patterns=["*ifcb*"])


@pytest.fixture
def ifcb_repo_path(repo_catalog_path):
    return Path(repo_catalog_path, "ifcb")


@pytest.fixture
def plain_image_set_path(ifcb_repo_path):
    return Path(ifcb_repo_path, "plain-ifcb-image-set")


@pytest.fixture
def zipped_image_set_path(ifcb_repo_path):
    return Path(ifcb_repo_path, "zipped-ifcb-image-set")


@pytest.fixture
def ifcb_repo(ifcb_repo_path, ifcb_repo_catalog):
    """Create a proper repository from the test data."""
    return Repository.from_path(ifcb_repo_path, ifcb_repo_catalog)


@pytest.fixture
def plain_ifcb_image_set(ifcb_repo, plain_image_set_path):
    yield IFCBImageSet.from_path(plain_image_set_path, ifcb_repo)


@pytest.fixture
def zipped_ifcb_image_set(ifcb_repo, zipped_image_set_path):
    yield IFCBImageSet.from_path(zipped_image_set_path, ifcb_repo)


@pytest.fixture
def generic_repo_catalog(repo_catalog_path):
    """Create a proper repository catalog from the test data."""
    return RepositoryCatalog(repo_catalog_path, inclusion_patterns=["*generic*"])


@pytest.fixture
def generic_repo_path(repo_catalog_path):
    return Path(repo_catalog_path, "generic")


@pytest.fixture
def generic_repo(generic_repo_path, generic_repo_catalog):
    """Create a proper repository from the test data."""
    return Repository.from_path(generic_repo_path, generic_repo_catalog)


@pytest.fixture
def zooscan_image_set_path(generic_repo_path):
    return Path(generic_repo_path, "Zooscan")


@pytest.fixture
def zooscan_image_set(generic_repo, zooscan_image_set_path):
    yield GenericImageSet.from_path(zooscan_image_set_path, generic_repo)


@pytest.fixture
def install_plugins(monkeypatch) -> Callable[..., None]:
    """Pretend that installed packages provide the given plugins of a registry, as
    ``name="module:attribute"``."""

    def install(registry: PluginRegistry, **installed: str) -> None:
        entry_points = [
            EntryPoint(name, value, registry.group) for name, value in installed.items()
        ]
        monkeypatch.setattr(
            plugins,
            "entry_points",
            lambda group: [ep for ep in entry_points if ep.group == group],
        )
        monkeypatch.setattr(registry, "_installed_cache", None)

    return install


@pytest.fixture
def install_packages(tmp_path, monkeypatch) -> Callable[..., Path]:
    """Install a package that provides the given plugins of a registry, as
    ``name="module:attribute"``, so that they are found like those of a real
    package, with the package's name. Modules written to the returned directory can
    be imported."""
    site_packages = tmp_path / "site-packages"
    site_packages.mkdir()
    monkeypatch.syspath_prepend(site_packages)

    def install(registry: PluginRegistry, distribution: str, **installed: str) -> Path:
        # The name in a dist-info directory has no hyphens (see the wheel spec).
        dist_info = site_packages / f"{distribution.replace('-', '_')}-1.0.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {distribution}\nVersion: 1.0\n"
        )
        (dist_info / "entry_points.txt").write_text(
            "\n".join(
                [f"[{registry.group}]"]
                + [f"{name} = {value}" for name, value in installed.items()]
            )
            + "\n"
        )
        importlib.invalidate_caches()
        monkeypatch.setattr(registry, "_installed_cache", None)
        return site_packages

    return install


@pytest.fixture
def isolate_registrations(monkeypatch) -> Callable[[PluginRegistry], None]:
    """Keep what a test registers in a registry from leaking into other tests."""
    return lambda registry: monkeypatch.setattr(registry, "_registered", {})
