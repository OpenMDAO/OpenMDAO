"""
Publish built OpenMDAO docs to the gh-pages branch under a versioned directory.

Site layout on gh-pages:
    /index.html       redirects to /latest/
    /404.html         points readers of a removed version at the archive
    /switcher.json    version list for the pydata-sphinx-theme dropdown (see conf.py)
    /archive/         lists releases that are not hosted, with links to their docs tarballs
    /latest/          docs built from master
    /X.Y.Z/           docs for the MAX_HOSTED_RELEASES newest releases

Each publish checks out the current site in a temporary worktree, updates it, and pushes
the result as a new commit on top of gh-pages. The branch is never force-pushed, so its
history records every publish and any earlier state of the site can be restored by
reverting. History does not count toward the GitHub Pages size limit, which applies to
the published site only. If another publish lands first, the push is rejected as a
non-fast-forward and the publish is retried on top of the new tip. The full docs for
every release are also available as the openmdao-<tag>-docs.tar.gz asset on its GitHub
Release, which is what the archive page links to.

Usage (from the repository root):
    python openmdao/docs/publish_docs.py latest --html-dir <built html>
    python openmdao/docs/publish_docs.py 3.46.0 --html-dir <built html>
    python openmdao/docs/publish_docs.py latest --html-dir <built html> --dry-run
    python openmdao/docs/publish_docs.py latest --html-dir <built html> --out-dir <dir>

Links between versions are root-relative (under SITE_PATH), so the same site works on
upstream's Pages site and on a fork's. --out-dir writes the site under <dir>/OpenMDAO/,
so that `python -m http.server -d <dir>` serves it at http://localhost:8000/OpenMDAO/
just as GitHub Pages does.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from packaging.version import InvalidVersion, Version

# The path GitHub Pages serves the site under. It must match DOCS_SITE_PATH in conf.py.
SITE_PATH = '/OpenMDAO/'
RELEASES_URL = 'https://github.com/OpenMDAO/OpenMDAO/releases'

# Releases beyond this many (newest first) are removed from gh-pages and listed on the
# archive page instead. Each version is roughly 50-80 MB, and GitHub Pages sites are
# limited to 1 GB.
MAX_HOSTED_RELEASES = 10

# The oldest release with a docs tarball attached to its GitHub Release. Older releases
# are not listed on the archive page.
MIN_ARCHIVE_VERSION = Version('3.33.0')

GH_PAGES = 'refs/heads/gh-pages'

# How many times to try a publish whose push is rejected because another publish (e.g. a
# release and a master merge building at the same time) updated gh-pages first.
PUSH_ATTEMPTS = 3

INDEX_HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>OpenMDAO Documentation</title>
<meta http-equiv="refresh" content="0; url=latest/">
<link rel="canonical" href="latest/">
</head>
<body>
<p>Redirecting to the <a href="latest/">latest documentation</a>.</p>
</body>
</html>
'''

NOT_FOUND_HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Page not found - OpenMDAO Documentation</title>
</head>
<body>
<h1>Page not found</h1>
<p>If you followed a link to an older OpenMDAO release, its documentation may no longer
be hosted here. See the <a href="{base}archive/">documentation archive</a>, or go to the
<a href="{base}latest/">latest documentation</a>.</p>
</body>
</html>
'''

ARCHIVE_HTML = '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>OpenMDAO Documentation Archive</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
</head>
<body>
<h1>Archived Documentation</h1>
<p>The documentation for these releases is not hosted here. Each release has its built
docs attached to its GitHub Release as <code>openmdao-&lt;version&gt;-docs.tar.gz</code>.
To read them, download and extract the archive, then serve it locally:</p>
<pre><code>tar -xzf openmdao-&lt;version&gt;-docs.tar.gz
python -m http.server -d openmdao-&lt;version&gt;-docs 8000</code></pre>
<p>and open <a href="http://localhost:8000">http://localhost:8000</a>.</p>
<ul>
{items}
</ul>
<p><a href="../">Back to the current documentation</a></p>
</body>
</html>
'''


def _git(args, cwd, capture=False):
    """
    Run a git command, echoing it for CI logs.

    Parameters
    ----------
    args : list of str
        Arguments to git.
    cwd : Path
        Directory to run git in.
    capture : bool
        If True, return the command's stripped stdout.

    Returns
    -------
    str or None
        The command's output if capture is True.
    """
    print(f'$ git {" ".join(args)}', flush=True)
    # Commit the site's files byte for byte, whatever the local line ending settings.
    result = subprocess.run(['git', '-c', 'core.autocrlf=false', *args], cwd=cwd, check=True,
                            capture_output=capture, text=True)
    return result.stdout.strip() if capture else None


def get_release_tags(repo_root):
    """
    Return the repository's release tags, newest first.

    Parameters
    ----------
    repo_root : Path
        The repository to read tags from.

    Returns
    -------
    list of Version
        Every tag that is a valid PEP 440 version.
    """
    versions = []
    for tag in _git(['tag', '-l'], repo_root, capture=True).split():
        try:
            versions.append(Version(tag))
        except InvalidVersion:
            pass
    return sorted(versions, reverse=True)


def get_hosted_releases(site):
    """
    Return the releases with a directory in the site, newest first.

    Parameters
    ----------
    site : Path
        Root of the site.

    Returns
    -------
    list of Version
        Hosted releases.
    """
    versions = []
    for path in site.iterdir():
        if path.is_dir():
            try:
                versions.append(Version(path.name))
            except InvalidVersion:
                pass
    return sorted(versions, reverse=True)


def build_switcher(site):
    """
    Build the switcher.json entries for the pydata-sphinx-theme version dropdown.

    Parameters
    ----------
    site : Path
        Root of the site.

    Returns
    -------
    list of dict
        The latest docs, each hosted release with the newest stable one marked
        preferred, and a link to the archive.
    """
    entries = []
    if (site / 'latest').is_dir():
        entries.append({'name': 'latest', 'version': 'latest', 'url': f'{SITE_PATH}latest/'})

    hosted = get_hosted_releases(site)
    stable = next((v for v in hosted if not (v.is_prerelease or v.is_devrelease)), None)
    for v in hosted:
        entry = {'version': str(v), 'url': f'{SITE_PATH}{v}/'}
        if v == stable:
            entry.update(name=f'{v} (stable)', preferred=True)
        entries.append(entry)

    entries.append({'name': 'Older releases', 'version': 'archive',
                    'url': f'{SITE_PATH}archive/'})
    return entries


def build_archive(site, tags):
    """
    Build the archive page, listing every archived release that is not hosted.

    Parameters
    ----------
    site : Path
        Root of the site.
    tags : list of Version
        All release tags, newest first.

    Returns
    -------
    str
        The page's HTML.
    """
    hosted = set(get_hosted_releases(site))
    items = '\n'.join(
        f'  <li><a href="{RELEASES_URL}/tag/{v}">{v}</a>'
        f' (<a href="{RELEASES_URL}/download/{v}/openmdao-{v}-docs.tar.gz">download docs</a>)'
        f'</li>'
        for v in tags if v >= MIN_ARCHIVE_VERSION and v not in hosted)
    return ARCHIVE_HTML.format(items=items or '  <li>No archived releases yet.</li>')


def update_site(site, version, html_dir, tags):
    """
    Add one version's docs to the site, remove old releases and rewrite the site-wide files.

    Parameters
    ----------
    site : Path
        Root of the site.
    version : str
        'latest', or the release the docs were built for.
    html_dir : Path
        The built HTML to publish.
    tags : list of Version
        All release tags, newest first.
    """
    dest = site / version
    if dest.exists():
        shutil.rmtree(dest)
    print(f'  copying {html_dir} -> {dest}')
    # .doctrees is Sphinx's build cache, which is large and not needed to serve the site.
    shutil.copytree(html_dir, dest, ignore=shutil.ignore_patterns('.doctrees'))

    for v in get_hosted_releases(site)[MAX_HOSTED_RELEASES:]:
        print(f'  removing {v} (only the {MAX_HOSTED_RELEASES} newest releases are hosted)')
        shutil.rmtree(site / str(v))

    write_site_files(site, tags)


def write_site_files(site, tags):
    """
    Write the site-wide files: switcher.json, the landing, 404 and archive pages.

    Parameters
    ----------
    site : Path
        Root of the site.
    tags : list of Version
        All release tags, newest first.
    """
    (site / 'switcher.json').write_text(json.dumps(build_switcher(site), indent=2) + '\n',
                                        newline='\n')
    (site / 'index.html').write_text(INDEX_HTML, newline='\n')
    (site / '404.html').write_text(NOT_FOUND_HTML.format(base=SITE_PATH), newline='\n')
    (site / 'archive').mkdir(exist_ok=True)
    (site / 'archive' / 'index.html').write_text(build_archive(site, tags), newline='\n')
    # Serve the files as they are, without GitHub Pages' Jekyll processing.
    (site / '.nojekyll').write_text('')


def publish(repo_root, version, html_dir, dry_run=False):
    """
    Publish one version's docs to the gh-pages branch of the 'origin' remote.

    The new commit is a child of the current gh-pages tip and is pushed without force. If
    the push is rejected because gh-pages moved, the publish is redone on the new tip, up to
    PUSH_ATTEMPTS times.

    Parameters
    ----------
    repo_root : Path
        The repository whose 'origin' remote is published to.
    version : str
        'latest', or the release the docs were built for.
    html_dir : Path
        The built HTML to publish.
    dry_run : bool
        If True, make the new gh-pages commit but do not push it.
    """
    tags = get_release_tags(repo_root)
    for attempt in range(1, PUSH_ATTEMPTS + 1):
        try:
            _publish_once(repo_root, version, html_dir, tags, dry_run)
            return
        except _PushRejected:
            if attempt == PUSH_ATTEMPTS:
                raise
            print(f'  push failed (attempt {attempt} of {PUSH_ATTEMPTS}), probably because '
                  'another publish updated gh-pages first; retrying on the new tip', flush=True)


class _PushRejected(subprocess.CalledProcessError):
    """Raised when the push of a new gh-pages commit fails."""


def _publish_once(repo_root, version, html_dir, tags, dry_run):
    """
    Make one attempt to add a version to gh-pages and push it.

    Parameters
    ----------
    repo_root : Path
        The repository whose 'origin' remote is published to.
    version : str
        'latest', or the release the docs were built for.
    html_dir : Path
        The built HTML to publish.
    tags : list of Version
        All release tags, newest first.
    dry_run : bool
        If True, make the new gh-pages commit but do not push it.
    """
    with tempfile.TemporaryDirectory(prefix='gh-pages-') as tmp:
        site = Path(tmp) / 'site'

        if _git(['ls-remote', 'origin', GH_PAGES], repo_root, capture=True):
            _git(['fetch', '--no-tags', 'origin', GH_PAGES], repo_root)
            old = _git(['rev-parse', 'FETCH_HEAD'], repo_root, capture=True)
            _git(['worktree', 'add', '--detach', str(site), old], repo_root)
        else:
            print('  origin has no gh-pages branch; it will be created')
            old = ''
            _git(['worktree', 'add', '--detach', '--no-checkout', str(site)], repo_root)
            _git(['read-tree', '--empty'], site)

        try:
            update_site(site, version, html_dir, tags)
            _git(['add', '--all', '.'], site)
            tree = _git(['write-tree'], site, capture=True)
            if old and tree == _git(['rev-parse', f'{old}^{{tree}}'], site, capture=True):
                print('No changes to publish.')
                return
            # The new commit extends gh-pages, so the history records every publish.
            parent = ['-p', old] if old else []
            commit = _git(['commit-tree', tree, *parent, '-m', f'Publish docs for {version}'],
                          site, capture=True)
            if dry_run:
                print(f'--dry-run: not pushing new gh-pages commit {commit}')
                return
            # No force: a push that would drop another publish's commit is rejected.
            try:
                _git(['push', 'origin', f'{commit}:{GH_PAGES}'], site)
            except subprocess.CalledProcessError as err:
                raise _PushRejected(err.returncode, err.cmd) from err
        finally:
            _git(['worktree', 'remove', '--force', str(site)], repo_root)


def main(argv=None):
    """
    Publish docs to gh-pages, or assemble the site in a local directory.

    Parameters
    ----------
    argv : list of str or None
        Command line arguments, or None to use sys.argv.

    Returns
    -------
    int
        Exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument('version', help="'latest', or the release tag the docs were built for")
    parser.add_argument('--html-dir', required=True, help='The built HTML to publish.')
    parser.add_argument('--dry-run', action='store_true',
                        help='Make the new gh-pages commit but do not push it.')
    parser.add_argument('--out-dir',
                        help='Add the docs to a site under DIR/OpenMDAO/ instead of gh-pages.')
    args = parser.parse_args(argv)

    if args.version != 'latest':
        try:
            canonical = str(Version(args.version))
        except InvalidVersion:
            canonical = None
        # The directory name must match how get_hosted_releases reads it back.
        if canonical != args.version:
            parser.error(f"version must be 'latest' or a release tag like 3.46.0, "
                         f'not {args.version!r}')
    html_dir = Path(args.html_dir).resolve()
    if not html_dir.is_dir():
        parser.error(f'HTML directory not found: {html_dir}')

    repo_root = Path.cwd()
    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
        site = out_dir / SITE_PATH.strip('/')
        site.mkdir(parents=True, exist_ok=True)
        update_site(site, args.version, html_dir, get_release_tags(repo_root))
        print(f'Site written to {site}. Preview it with `python -m http.server -d {out_dir}` '
              f'at http://localhost:8000{SITE_PATH}')
    else:
        publish(repo_root, args.version, html_dir, args.dry_run)
    return 0


if __name__ == '__main__':
    sys.exit(main())
