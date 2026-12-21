import pytest

from piflib.core import plugins
from piflib.core.plugins import PluginError, PluginRegistry


@pytest.fixture
def registry() -> PluginRegistry:
    return PluginRegistry(
        kind="widget",
        group="piflib.test-widgets",
        builtins={"length": "builtins:len"},
        is_valid=callable,
        expected="callable",
    )


def test_a_name_provided_by_two_packages_names_both(registry, install_packages):
    install_packages(registry, "pkg-a", dup="builtins:abs")
    install_packages(registry, "pkg-b", dup="builtins:round")

    with pytest.raises(PluginError) as error:
        registry.get("dup")

    for provider in ["builtins:abs from pkg-a", "builtins:round from pkg-b"]:
        assert provider in str(error.value)


def test_a_duplicate_name_only_affects_itself(registry, install_packages, caplog):
    install_packages(registry, "pkg-a", dup="builtins:abs", fine="builtins:abs")
    install_packages(registry, "pkg-b", dup="builtins:round")

    assert registry.get("fine") is abs
    assert registry.get("length") is len
    assert "dup" in registry.names()
    assert "'dup' is provided by several installed packages" in caplog.text


def test_a_duplicate_name_cannot_be_registered(registry, install_packages):
    install_packages(registry, "pkg-a", dup="builtins:abs")
    install_packages(registry, "pkg-b", dup="builtins:round")

    with pytest.raises(ValueError, match="'dup' already exists"):
        registry.register("dup", print)


def test_an_installed_plugin_does_not_replace_a_builtin_one(
    registry, install_packages, caplog
):
    install_packages(registry, "pkg-a", length="builtins:abs", fine="builtins:abs")

    assert registry.get("length") is len
    assert registry.get("fine") is abs
    assert registry.names() == ("fine", "length")
    assert "Ignoring the installed widget 'length' (builtins:abs from pkg-a)" in (
        caplog.text
    )


def test_a_plugin_that_cannot_be_imported_names_itself(registry, install_packages):
    install_packages(registry, "pkg-a", broken="no_such_module:Widget")

    with pytest.raises(PluginError) as error:
        registry.get("broken")

    assert "'broken' (no_such_module:Widget from pkg-a)" in str(error.value)
    assert "ModuleNotFoundError" in str(error.value)
    assert isinstance(error.value.__cause__, ModuleNotFoundError)


def test_a_plugin_that_fails_while_importing_only_affects_itself(
    registry, install_packages
):
    site_packages = install_packages(
        registry, "pkg-a", failing="failing_widget:widget", fine="builtins:abs"
    )
    (site_packages / "failing_widget.py").write_text("raise RuntimeError('boom')\n")

    with pytest.raises(PluginError, match="RuntimeError: boom"):
        registry.get("failing")
    assert registry.get("fine") is abs
    assert set(registry.names()) == {"failing", "fine", "length"}


def test_an_installed_plugin_of_the_wrong_kind_is_reported(registry, install_packages):
    install_packages(registry, "pkg-a", pi="math:pi")

    with pytest.raises(
        PluginError, match=r"'pi' \(math:pi from pkg-a\) is not callable"
    ):
        registry.get("pi")


def test_installed_plugins_are_looked_up_once_per_process(registry, monkeypatch):
    calls = []

    def entry_points(group):
        calls.append(group)
        return []

    monkeypatch.setattr(plugins, "entry_points", entry_points)

    registry.names()
    registry.get("length")

    assert calls == ["piflib.test-widgets"]
