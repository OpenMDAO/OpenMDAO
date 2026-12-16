"""Tests for publish_docs.py, run against a local bare repository standing in for GitHub."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from openmdao.docs import publish_docs


def git(*args, cwd):
    return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def make_html(parent, text):
    html = Path(parent) / f'html-{text}'
    (html / '.doctrees').mkdir(parents=True, exist_ok=True)
    (html / 'index.html').write_text(text)
    (html / '.doctrees' / 'cache.pickle').write_text('cache')
    return html


class TestPublishDocs(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

        # Ignore the developer's global and system git config (e.g. commit or tag signing),
        # for the test's own git calls and for those made by publish_docs.
        env = mock.patch.dict(os.environ, {'GIT_CONFIG_GLOBAL': os.devnull,
                                           'GIT_CONFIG_NOSYSTEM': '1'})
        env.start()
        self.addCleanup(env.stop)

        # 'remote' plays the part of GitHub; 'work' is the checkout publishing to it.
        self.remote = self.tmp / 'remote.git'
        self.work = self.tmp / 'work'
        git('init', '--quiet', '--bare', str(self.remote), cwd=self.tmp)
        git('init', '--quiet', str(self.work), cwd=self.tmp)
        git('config', 'user.name', 'Test', cwd=self.work)
        git('config', 'user.email', 'test@example.com', cwd=self.work)
        git('remote', 'add', 'origin', str(self.remote), cwd=self.work)
        git('commit', '--quiet', '--allow-empty', '-m', 'init', cwd=self.work)
        for tag in ('3.32.0', '3.33.0', '3.40.0', '3.41.0', '3.42.0rc1'):
            git('tag', tag, cwd=self.work)

    def tearDown(self):
        # Let git release its handles before the directory is removed (Windows).
        subprocess.run(['git', 'worktree', 'prune'], cwd=self.work)
        self._tmp.cleanup()

    def publish(self, version, text=None):
        html = make_html(self.tmp, text or version)
        publish_docs.publish(self.work, version, html)

    def remote_file(self, path):
        return git('show', f'gh-pages:{path}', cwd=self.remote)

    def remote_dirs(self):
        return set(git('ls-tree', '--name-only', 'gh-pages', cwd=self.remote).split())

    def log(self):
        return git('log', '--format=%s', 'gh-pages', cwd=self.remote).splitlines()

    def test_publish_creates_and_extends_branch(self):
        self.publish('latest')
        self.publish('3.40.0')
        self.publish('3.41.0')

        # Each publish is a new commit on top of the previous one.
        self.assertEqual(self.log(), ['Publish docs for 3.41.0', 'Publish docs for 3.40.0',
                                      'Publish docs for latest'])
        self.assertEqual(self.remote_dirs(),
                         {'.nojekyll', '404.html', 'index.html', 'switcher.json', 'archive',
                          'latest', '3.40.0', '3.41.0'})
        self.assertEqual(self.remote_file('3.40.0/index.html'), '3.40.0')
        # Sphinx's build cache is not published.
        self.assertNotIn('.doctrees', git('ls-tree', '-r', '--name-only', 'gh-pages',
                                          cwd=self.remote))

        switcher = json.loads(self.remote_file('switcher.json'))
        self.assertEqual([e['version'] for e in switcher],
                         ['latest', '3.41.0', '3.40.0', 'archive'])
        self.assertEqual([e['version'] for e in switcher if e.get('preferred')], ['3.41.0'])
        # Root-relative, so the site works wherever it is served under /OpenMDAO/.
        self.assertEqual([e['url'] for e in switcher],
                         ['/OpenMDAO/latest/', '/OpenMDAO/3.41.0/', '/OpenMDAO/3.40.0/',
                          '/OpenMDAO/archive/'])
        self.assertIn('href="/OpenMDAO/archive/"', self.remote_file('404.html'))

        # Archived: released at or after MIN_ARCHIVE_VERSION and not hosted.
        archive = self.remote_file('archive/index.html')
        self.assertIn('3.33.0', archive)
        self.assertIn('3.42.0rc1', archive)
        self.assertNotIn('3.32.0', archive)
        self.assertNotIn('>3.40.0<', archive)

    def test_republish_replaces_version(self):
        self.publish('latest', 'old')
        self.publish('latest', 'new')
        self.assertEqual(self.remote_file('latest/index.html'), 'new')
        self.assertEqual(git('rev-list', '--count', 'gh-pages', cwd=self.remote), '2')
        # The earlier build is still in the history.
        self.assertEqual(git('show', 'gh-pages~1:latest/index.html', cwd=self.remote), 'old')

    def test_no_change_makes_no_commit(self):
        self.publish('latest')
        before = git('rev-parse', 'gh-pages', cwd=self.remote)
        self.publish('latest')
        self.assertEqual(git('rev-parse', 'gh-pages', cwd=self.remote), before)

    def test_oldest_releases_are_removed(self):
        with mock.patch.object(publish_docs, 'MAX_HOSTED_RELEASES', 2):
            for tag in ('3.33.0', '3.40.0', '3.41.0'):
                self.publish(tag)
        self.assertNotIn('3.33.0', self.remote_dirs())
        self.assertIn('3.33.0', self.remote_file('archive/index.html'))

    def test_dry_run_does_not_push(self):
        publish_docs.publish(self.work, 'latest', make_html(self.tmp, 'latest'), dry_run=True)
        self.assertEqual(git('ls-remote', str(self.remote), cwd=self.tmp), '')

    def concurrent_publisher(self, times):
        # Simulates another publish landing between this one's fetch and push, the first
        # `times` times update_site is called.
        real_update_site = publish_docs.update_site
        calls = []

        def update_site(*args):
            if len(calls) < times:
                calls.append(None)
                other = self.tmp / f'other{len(calls)}'
                git('clone', '--quiet', str(self.remote), str(other), cwd=self.tmp)
                git('config', 'user.name', 'Test', cwd=other)
                git('config', 'user.email', 'test@example.com', cwd=other)
                with mock.patch.object(publish_docs, 'update_site', real_update_site):
                    publish_docs.publish(other, 'latest',
                                         make_html(self.tmp, f'concurrent{len(calls)}'))
            real_update_site(*args)

        return mock.patch.object(publish_docs, 'update_site', update_site)

    def test_rejected_push_is_retried_on_new_tip(self):
        self.publish('3.40.0')
        with self.concurrent_publisher(times=1):
            self.publish('3.41.0')
        # Neither publish is lost, and nothing was force-pushed.
        self.assertEqual(self.log(), ['Publish docs for 3.41.0', 'Publish docs for latest',
                                      'Publish docs for 3.40.0'])
        self.assertEqual(self.remote_file('latest/index.html'), 'concurrent1')
        self.assertEqual(self.remote_file('3.41.0/index.html'), '3.41.0')

    def test_gives_up_after_push_attempts(self):
        self.publish('3.40.0')
        with self.concurrent_publisher(times=publish_docs.PUSH_ATTEMPTS):
            with self.assertRaises(subprocess.CalledProcessError):
                self.publish('3.41.0')
        # The other publishes all landed; this one did not overwrite them.
        self.assertNotIn('3.41.0', self.remote_dirs())
        self.assertEqual(len(self.log()), 1 + publish_docs.PUSH_ATTEMPTS)

    def test_out_dir(self):
        out = self.tmp / 'site'
        html = make_html(self.tmp, 'latest')
        with mock.patch('pathlib.Path.cwd', return_value=self.work):
            publish_docs.main(['latest', '--html-dir', str(html), '--out-dir', str(out)])
        # Under OpenMDAO/, as on GitHub Pages, so the root-relative links resolve.
        self.assertEqual((out / 'OpenMDAO' / 'latest' / 'index.html').read_text(), 'latest')
        self.assertTrue((out / 'OpenMDAO' / 'switcher.json').exists())
        self.assertEqual(git('ls-remote', str(self.remote), cwd=self.tmp), '')

    def test_rejects_bad_version(self):
        html = make_html(self.tmp, 'latest')
        for version in ('v3.40.0', '../x'):
            with self.assertRaises(SystemExit):
                publish_docs.main([version, '--html-dir', str(html), '--dry-run'])


if __name__ == '__main__':
    unittest.main()
