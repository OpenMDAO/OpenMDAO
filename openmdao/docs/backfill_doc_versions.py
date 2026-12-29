"""
One-time backfill of switcher-era release docs onto gh-pages.

Only tags that use today's Sphinx/papermill build pipeline (those with a pixi.toml and
openmdao/devtools/build_docs.py) can be rebuilt with a working version-switcher
dropdown. Older releases need no action: publish_docs.py lists them on the archive page.
Processing order doesn't matter: each publish recomputes the switcher and the archive
page from the releases that are hosted.

For each tag:
    1. Add a disposable git worktree checked out at the tag.
    2. Overlay today's openmdao_book/conf.py onto that worktree, so the
       historical build picks up the version-switcher / linkcode config
       instead of whatever conf.py looked like back then.
    3. Install that tag's own locked pixi environment inside the worktree
       (not today's), so dependency versions match what that release was
       actually built and tested against -- plus an editable install of
       openmdao itself and the Julia-related deps (omjlcomps/juliacall/
       juliapkg), neither of which `pixi install` alone provides.
    4. Run that tag's own `python -m openmdao.devtools.build_docs build`.
    5. Publish the resulting HTML with publish_docs.py.

This is a one-time, manually-run operation against the real gh-pages branch of
OpenMDAO/OpenMDAO -- it is intentionally NOT wired into regular CI. It assumes
a Julia toolchain is already installed on the machine (install-julia-deps
needs one). It does not set up SNOPT, or the CI-specific MPI transport
workarounds from setup_mpi_ci (only needed on GitHub Actions runners) -- on a
machine with a working local MPI/SNOPT setup this is a non-issue, but expect
to need per-tag troubleshooting on a machine without one; stop and fix the
offending tag rather than skip it silently.

Usage:
    python openmdao/docs/backfill_doc_versions.py
    python openmdao/docs/backfill_doc_versions.py --tags 3.45.0 3.45.1
    python openmdao/docs/backfill_doc_versions.py --dry-run
    python openmdao/docs/backfill_doc_versions.py --out-dir /tmp/site
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_TAGS = ['3.45.0', '3.45.1', '3.45.2']

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
CONF_PY_RELPATH = Path('openmdao/docs/openmdao_book/conf.py')
PUBLISH_SCRIPT = HERE / 'publish_docs.py'


def _run(cmd, cwd=None, env=None):
    """Run a subprocess command, echoing it for the operator to follow along."""
    print(f'$ {" ".join(cmd)}' + (f'   (cwd={cwd})' if cwd else ''))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def backfill_one(tag, dry_run, out_dir=None):
    """
    Rebuild and publish a single switcher-era release tag.

    Parameters
    ----------
    tag : str
        Release tag name (e.g. '3.45.0').
    dry_run : bool
        If True, build normally but pass --dry-run through to publish_docs.py
        (no `git push` of the gh-pages branch).
    out_dir : str or None
        If given, assemble the site tree in this directory instead of
        committing to gh-pages (passed through as --out-dir).
    """
    print(f'\n=== Backfilling {tag} ===')
    with tempfile.TemporaryDirectory(prefix=f'backfill-{tag}-') as tmp:
        worktree = Path(tmp) / tag

        _run(['git', 'worktree', 'add', '--detach', str(worktree), tag], cwd=REPO_ROOT)
        try:
            # Overlay today's conf.py so this historical build gets the
            # version-switcher dropdown and linkcode source links.
            shutil.copy2(REPO_ROOT / CONF_PY_RELPATH, worktree / CONF_PY_RELPATH)

            for required in ('pixi.toml', 'openmdao/devtools/build_docs.py'):
                if not (worktree / required).exists():
                    raise SystemExit(
                        f'{tag} has no {required}; it predates the pixi/papermill docs '
                        'pipeline and cannot be backfilled (it belongs on the archive page).')

            env = os.environ.copy()
            env['OPENMDAO_DOCS_COMMIT'] = _run_capture(['git', 'rev-parse', tag], cwd=REPO_ROOT)
            env['OPENMDAO_DOCS_VERSION'] = tag

            _run(['pixi', 'install', '-e', 'dev'], cwd=worktree, env=env)
            # `pixi install` only resolves the declared dependencies; openmdao
            # itself still needs an editable install into that fresh env (the
            # non-pre-commit half of the `install-openmdao-dev` pixi task —
            # skipped here since this worktree is disposable and sharing the
            # main repo's .git/hooks, so reinstalling hooks from it would be
            # an unwanted side effect on the user's real checkout).
            _run(
                ['pixi', 'run', '-e', 'dev', 'pip', 'install', '--no-deps', '-e', '.'],
                cwd=worktree, env=env,
            )
            # The Julia AD notebook needs omjlcomps/juliacall/juliapkg on top
            # of the base dev env (requires a Julia toolchain to already be
            # installed on the machine -- not something this script sets up).
            # Only releases from the Julia-notebook era define this task; older ones
            # neither need nor have it.
            if 'install-julia-deps' in (worktree / 'pixi.toml').read_text():
                _run(['pixi', 'run', '-e', 'dev', 'install-julia-deps'], cwd=worktree, env=env)
            else:
                print('  no install-julia-deps task in this release; skipping Julia deps')
            _run(
                ['pixi', 'run', '-e', 'dev', 'python', '-m',
                 'openmdao.devtools.build_docs', 'build', '--no-rich'],
                cwd=worktree, env=env,
            )

            html_dir = worktree / 'openmdao' / 'docs' / '_executed_book' / '_build' / 'html'
            publish_cmd = [sys.executable, str(PUBLISH_SCRIPT), tag, '--html-dir', str(html_dir)]
            if out_dir:
                publish_cmd += ['--out-dir', str(out_dir)]
            elif dry_run:
                publish_cmd.append('--dry-run')
            _run(publish_cmd, cwd=REPO_ROOT, env=env)
        finally:
            _run(['git', 'worktree', 'remove', '--force', str(worktree)], cwd=REPO_ROOT)


def _run_capture(cmd, cwd=None):
    """Run a subprocess command and return its stripped stdout."""
    result = subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def parse_args(argv):
    """
    Parse command-line arguments.

    Parameters
    ----------
    argv : list of str or None
        Argument list to parse, or None to use sys.argv.

    Returns
    -------
    argparse.Namespace
        The parsed arguments.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument(
        '--tags', nargs='+', default=DEFAULT_TAGS,
        help=f'Tags to backfill, oldest first (default: {DEFAULT_TAGS}).',
    )
    ap.add_argument(
        '--dry-run', action='store_true',
        help='Build normally but skip the final `git push` of gh-pages.',
    )
    ap.add_argument(
        '--out-dir', default=None,
        help='Assemble the full site tree for all requested tags in this '
        'directory instead of committing to gh-pages (no git involved). '
        'Preview with `python -m http.server -d <dir>`.',
    )
    return ap.parse_args(argv)


def main(argv=None):
    """
    Backfill every requested tag, stopping on the first failure.

    Parameters
    ----------
    argv : list of str or None
        Argument list to parse, or None to use sys.argv.

    Returns
    -------
    int
        Process exit code.
    """
    args = parse_args(argv)
    out_dir = Path(args.out_dir).resolve() if args.out_dir else None
    for tag in args.tags:
        backfill_one(tag, args.dry_run, out_dir)
    print('\nDone.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
