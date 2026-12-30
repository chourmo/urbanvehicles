"""Sphinx configuration of the urbanvehicles documentation"""

from importlib.metadata import version as _version

project = "urbanvehicles"
author = "chourmo"
copyright = "chourmo"
release = _version("urbanvehicles")
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build"]

# signatures with their type hints, descriptions from the numpy sections
autodoc_typehints = "signature"
autodoc_member_order = "bysource"
# the README links to CHANGELOG.md, a page of these docs
myst_heading_anchors = 3
suppress_warnings = ["myst.xref_missing"]

html_theme = "pydata_sphinx_theme"
html_title = f"urbanvehicles {release}"
html_theme_options = {
    "github_url": "https://github.com/chourmo/urbanvehicles",
    "navigation_with_keys": False,
}
