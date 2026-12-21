import pytest

from piflib.core import Repository, RepositoryCatalog


@pytest.fixture
def null_repository(repo_catalog_path) -> Repository:
    """Fixture to provide a Null repository."""
    repo_catalog = RepositoryCatalog(repo_catalog_path)
    repository = repo_catalog.find("Null")
    return repository
