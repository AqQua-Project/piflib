import pytest

from piflib.core import RepositoryCatalog


@pytest.fixture
def generic_repo_catalog(repo_catalog_path) -> RepositoryCatalog:
    return RepositoryCatalog(repo_catalog_path, inclusion_patterns=["generic"])


@pytest.fixture
def generic_repo(generic_repo_catalog):
    return generic_repo_catalog.find("generic")
