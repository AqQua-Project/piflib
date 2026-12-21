# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys

from docutils import nodes
from docutils.parsers.rst import roles

sys.path.insert(0, os.path.abspath("_extensions"))


# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

project = "PIFlib"
copyright = "2026, AqQua Team"
author = "AqQua Team"
release = "2026"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "toml_schema",
    "myst_nb",
]

nb_custom_formats = {
    ".py": ["jupytext.reads", {"fmt": "py:percent"}],
}
nb_execution_timeout = 300

templates_path = ["_templates"]
exclude_patterns = ["conf.py", "_extensions/*.py"]

autodoc_mock_imports = ["pyecotaxa", "ifcb"]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
}
nitpick_ignore = [
    # Settings models are documented as TOML sections (plankton_imaging_format.rst),
    # not as classes
    ("py:class", "piflib.core.settings_schema.ImageSetSettings"),
    ("py:class", "M"),
    ("py:class", "T"),
    ("py:class", "Path"),
    ("py:class", "MembersView"),
    ("py:class", "pandas.core.frame.DataFrame"),
    ("py:class", "pandas.core.series.Series"),
    ("py:class", "ifcb.data.files.FilesetBin"),
    ("py:class", "ifcb.data.zip.ZipBin"),
    ("py:class", "latlon_to_region.latlon_region.RegionFinderCallable"),
]


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "alabaster"
html_static_path = ["_static"]
# Styles the `bold-code` role.
html_css_files = ["custom.css"]

# Make "code" the default role for interpreted text, so that `name` is code; references
# have to be marked explicitly, e.g. as :ref:`name`.
default_role = "code"


def bold_code_role(name, rawtext, text, lineno, inliner, options=None, content=None):
    node = nodes.literal(text, text)
    node["classes"].append("bold")
    return [node], []


def setup(app):
    roles.register_local_role("bold-code", bold_code_role)
