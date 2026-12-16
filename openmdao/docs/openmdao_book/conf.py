"""Sphinx configuration for OpenMDAO documentation."""

import inspect
import os
import subprocess
import sys

import openmdao

project = 'OpenMDAO'
author = 'The OpenMDAO Development Team'
copyright = '2026, OpenMDAO Development Team'
root_doc = 'index'

extensions = [
    'myst_nb',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.linkcode',
    'sphinx_sitemap',
    'numpydoc',
    'sphinxcontrib.bibtex',
    'sphinx_copybutton',
    'sphinx_design',
]

# MyST / myst-nb settings
myst_enable_extensions = [
    'amsmath',
    'colon_fence',
    'dollarmath',
    'linkify',
    'substitution',
]

# Do not re-execute notebooks; use the pre-executed outputs from papermill
nb_execution_mode = 'off'
nb_output_stderr = 'show'

GITHUB_REPO_URL = 'https://github.com/OpenMDAO/OpenMDAO'

# The docs site is served under this path on GitHub Pages (by upstream and by forks alike).
# Pages find the version switcher through this root-relative path, so they work on any
# host that serves the site under it, and a local build never contacts the online site.
DOCS_SITE_PATH = '/OpenMDAO/'

# Canonical links and the sitemap always name the upstream site, so that search engines
# treat copies of the docs (e.g. a fork's Pages site) as duplicates of it.
DOCS_SITE_URL = f'https://openmdao.github.io{DOCS_SITE_PATH}'


# Build identity: which commit/version these docs were built from. Set by CI; local
# builds fall back to the HEAD commit and the 'latest' version.
def _get_docs_commit():
    commit = os.environ.get('OPENMDAO_DOCS_COMMIT')
    if commit:
        return commit
    try:
        result = subprocess.run(  # nosec: trusted, fixed argv
            ['git', 'rev-parse', 'HEAD'],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'master'


_DOCS_COMMIT = _get_docs_commit()
_DOCS_VERSION = os.environ.get('OPENMDAO_DOCS_VERSION', 'latest')

# Theme
html_theme = 'om-theme'
html_theme_path = ['.']   # om-theme/ lives in the same directory as conf.py
html_static_path = ['_static']
html_theme_options = {
    'navigation_with_keys': False,
    'navbar_end': ['version-switcher', 'navbar-icon-links'],
    'icon_links': [
        {
            'name': 'GitHub',
            'url': GITHUB_REPO_URL,
            'icon': 'fa-brands fa-github',
            'type': 'fontawesome',
        },
    ],
    'switcher': {
        'json_url': f'{DOCS_SITE_PATH}switcher.json',
        'version_match': _DOCS_VERSION,
    },
    # The theme would otherwise look for switcher.json at build time, which a
    # root-relative json_url cannot point it to (publish_docs.py generates the file).
    'check_switcher': False,
}

# Site settings
html_baseurl = f'{DOCS_SITE_URL}{_DOCS_VERSION}/'
html_logo = 'OpenMDAO_Logo.png'
html_extra_path = []

# GitHub buttons
html_context = {
    'github_url': GITHUB_REPO_URL,
    'github_repo': 'OpenMDAO',
    'github_user': 'OpenMDAO',
    'github_version': _DOCS_COMMIT,
    'doc_path': 'openmdao/docs/openmdao_book',
}


def linkcode_resolve(domain, info):
    """
    Resolve a Python object to its source location on GitHub, for sphinx.ext.linkcode.

    Links point at the exact commit this build was run against (``_DOCS_COMMIT``)
    rather than a branch, so the highlighted lines always match what's on the page.

    Parameters
    ----------
    domain : str
        The domain of the object (only 'py' is handled).
    info : dict
        Information about the object, with 'module' and 'fullname' keys.

    Returns
    -------
    str or None
        The GitHub URL for the object's source, or None if it can't be resolved.
    """
    if domain != 'py' or not info['module']:
        return None

    obj = sys.modules.get(info['module'])
    if obj is None:
        return None
    for part in info['fullname'].split('.'):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            return None

    if isinstance(obj, property):
        obj = obj.fget
    obj = inspect.unwrap(obj) if callable(obj) else obj

    try:
        filename = inspect.getsourcefile(obj)
        source, lineno = inspect.getsourcelines(obj)
    except (TypeError, OSError):
        return None
    if filename is None:
        return None

    # Anchor on the imported openmdao package itself (not conf.py's own path),
    # since the build driver copies openmdao_book/ into _executed_book/ before
    # running Sphinx, which would otherwise throw off a path-counting approach.
    repo_root = os.path.dirname(os.path.dirname(os.path.realpath(openmdao.__file__)))
    filename = os.path.realpath(filename)
    if not filename.startswith(repo_root + os.sep):
        return None
    relpath = os.path.relpath(filename, repo_root).replace(os.sep, '/')

    start = lineno
    end = lineno + len(source) - 1
    return f'{GITHUB_REPO_URL}/blob/{_DOCS_COMMIT}/{relpath}#L{start}-L{end}'


# BibTeX
bibtex_bibfiles = ['references.bib']

# Sitemap
sitemap_filename = 'sitemap.xml'
# html_baseurl already ends in the version directory. The default scheme,
# '{lang}{version}{link}', would add 'en/' (Sphinx's default language), a path that
# does not exist on the site.
sitemap_url_scheme = '{link}'

# Autodoc / autosummary
autosummary_generate = True
numpydoc_class_members_toctree = False
suppress_warnings = ['autodoc', 'autodoc.import_object']
autodoc_default_options = {
    'members': True,
    'undoc-members': False,
    'inherited-members': False,
    'show-inheritance': True,
}

# Exclude patterns
exclude_patterns = [
    '_build',
    'Thumbs.db',
    '.DS_Store',
    '**/.ipynb_checkpoints',
    'template.ipynb',
]

# This tells myst to create "heading anchors" for first and second-level
# markdown headings (i.e. for both `# Title` and `## SubTitle`) that can be
# referenced (eg `[reference](/path/to/notebook.ipynb##subtitle)).
myst_heading_anchors = 2


def _pin_repo_links(app, doctree):
    """
    Point links to the repository's master branch at the commit these docs were built from.

    Notebooks link to source files on master, which works wherever a notebook is read.
    In the built docs, each version should instead link to its own code.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The Sphinx application.
    doctree : docutils.nodes.document
        The parsed document.
    """
    from docutils import nodes

    for kind in ('blob', 'tree'):
        master = f'{GITHUB_REPO_URL}/{kind}/master/'
        pinned = f'{GITHUB_REPO_URL}/{kind}/{_DOCS_COMMIT}/'
        for node in doctree.findall(nodes.reference):
            uri = node.get('refuri', '')
            if uri.startswith(master):
                node['refuri'] = pinned + uri[len(master):]


def setup(app):
    """
    Connect this configuration's Sphinx event handlers.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        The Sphinx application.
    """
    app.connect('doctree-read', _pin_repo_links)
