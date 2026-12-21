import re

import pytest

from piflib.core.base import RepositoryCatalog


def test_none_patterns(repo_catalog_path):
    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=None,
        exclusion_patterns=None,
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert "ifcb_copy" in repos
    assert "imagestream" in repos

    assert "zipped-ifcb" in imagesets
    assert "plain-ifcb" in imagesets
    assert "zipped-stream" in imagesets


def test_star_inclusion_pattern(repo_catalog_path):
    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=["*"],
        exclusion_patterns=None,
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert "ifcb_copy" in repos
    assert "imagestream" in repos

    assert "zipped-ifcb" in imagesets
    assert "plain-ifcb" in imagesets
    assert "zipped-stream" in imagesets

    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=["*/"],
        exclusion_patterns=None,
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert "ifcb_copy" in repos
    assert "imagestream" in repos

    assert "zipped-ifcb" in imagesets
    assert "plain-ifcb" in imagesets
    assert "zipped-stream" in imagesets


def test_star_exclusion_pattern(repo_catalog_path):
    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=None,
        exclusion_patterns=["*"],
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert repos == ""
    assert imagesets == ""


EMPTY_PATTERN_MSG = re.escape(
    "Filename patterns cannot contain empty strings, use '*' instead."
)


def test_empty_exclusion_pattern(repo_catalog_path):
    with pytest.raises(
        ValueError,
        match=EMPTY_PATTERN_MSG,
    ):
        _ = RepositoryCatalog(
            repo_catalog_path,
            inclusion_patterns=None,
            exclusion_patterns=[""],
        )

    with pytest.raises(
        ValueError,
        match=EMPTY_PATTERN_MSG,
    ):
        _ = RepositoryCatalog(
            repo_catalog_path,
            inclusion_patterns=None,
            exclusion_patterns=["IFCB", ""],
        )


def test_empty_inclusion_pattern(repo_catalog_path):
    with pytest.raises(
        ValueError,
        match=EMPTY_PATTERN_MSG,
    ):
        _ = RepositoryCatalog(
            repo_catalog_path,
            inclusion_patterns=[""],
            exclusion_patterns=None,
        )

    with pytest.raises(
        ValueError,
        match=EMPTY_PATTERN_MSG,
    ):
        _ = RepositoryCatalog(
            repo_catalog_path,
            inclusion_patterns=["IFCB", ""],
            exclusion_patterns=None,
        )


def test_inclusion_patterns(repo_catalog_path):
    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=["ifcb"],
        exclusion_patterns=None,
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert "ifcb" in repos
    assert "ifcb_copy" not in repos
    assert "imagestream" not in repos

    assert "zipped-ifcb" in imagesets
    assert "plain-ifcb" in imagesets

    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=["ifcb/*"],
        exclusion_patterns=None,
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert "ifcb" in repos
    assert "ifcb_copy" not in repos
    assert "imagestream" not in repos

    assert "zipped-ifcb" in imagesets
    assert "plain-ifcb" in imagesets

    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=["ifcb*/zipped*"],
        exclusion_patterns=None,
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert "ifcb" in repos
    assert "ifcb_copy" in repos
    assert "imagestream" not in repos

    assert "zipped-ifcb" in imagesets
    assert "plain-ifcb" not in imagesets
    assert "zipped-stream" not in imagesets

    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=["*/zipped*"],
        exclusion_patterns=None,
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert "ifcb" in repos
    assert "ifcb_copy" in repos
    assert "imagestream" in repos

    assert "zipped-ifcb" in imagesets
    assert "plain-ifcb" not in imagesets
    assert "zipped-stream" in imagesets


def test_exclusion_patterns(repo_catalog_path):
    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=None,
        exclusion_patterns=["*ifcb*"],
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert "ifcb" not in repos
    assert "imagestream" in repos

    assert "zipped-stream" in imagesets
    assert "plain-ifcb" not in imagesets

    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=None,
        exclusion_patterns=["ifcb"],
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert "ifcb/" not in repos
    assert "ifcb_copy" in repos
    assert "imagestream" in repos

    assert "zipped-stream" in imagesets
    assert "ifcb/zipped-ifcb" not in imagesets
    assert "copy/zipped-ifcb" in imagesets

    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=None,
        exclusion_patterns=["ifcb*/zipped*"],
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert "ifcb" in repos
    assert "imagestream" in repos

    assert "zipped-stream" in imagesets
    assert "zipped-ifcb" not in imagesets
    assert "plain-ifcb" in imagesets

    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=None,
        exclusion_patterns=["ifcb*/*"],
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert "ifcb" in repos
    assert "imagestream" in repos

    assert "zipped-stream" in imagesets
    assert "zipped-ifcb" not in imagesets
    assert "plain-ifcb" not in imagesets

    rc = RepositoryCatalog(
        repo_catalog_path,
        inclusion_patterns=None,
        exclusion_patterns=["*/zipped*"],
    )
    repos = ",".join([str(repo.path) for repo in rc])
    imagesets = ",".join([str(ims.path) for repos in rc for ims in repos])

    assert "ifcb" in repos
    assert "imagestream" in repos

    assert "zipped-stream" not in imagesets
    assert "zipped-ifcb" not in imagesets
    assert "plain-ifcb" in imagesets
