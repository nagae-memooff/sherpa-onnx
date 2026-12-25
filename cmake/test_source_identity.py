#!/usr/bin/env python3
"""No-compiler regression for source identity. No Git write commands are used.

The mock is a protocol fixture, not a repository: .git only holds JSON state.
An optional public API binary check is used by CTest after the real build.
"""
import json
import os
import pathlib
import re
import subprocess
import sys
import unittest

ROOT = pathlib.Path(sys.argv[3]).resolve()
CMAKE, MODULE = sys.argv[1:3]
API_BINARY = sys.argv[4] if len(sys.argv) > 4 else None
API_HEADER = sys.argv[5] if len(sys.argv) > 5 else None
HEAD = "1" * 40
FAKE_GIT = """#!{python}
import json, pathlib, sys
args = sys.argv[1:]
if args == ['--version']:
    print('git version 2.43.0')
    raise SystemExit(0)
root = pathlib.Path.cwd() / '.git'
state = json.loads((root / 'state.json').read_text())
with (root / 'commands.jsonl').open('a') as f:
    f.write(json.dumps(args) + '\\n')
if args[0] == '--no-optional-locks':
    args = args[1:]
if state.get('fail'):
    raise SystemExit(1)
if args[0] == 'rev-parse':
    print(state['head'])
elif args[0] == 'status':
    print(state.get('status', ''), end='')
elif args[0] == 'show':
    print('2026-12-25T09:12:00+08:00')
elif args[0] == 'diff':
    print(state.get('diff', ''), end='')
elif args[:3] == ['-c', 'core.quotepath=false', 'ls-files']:
    print(state.get('untracked', ''), end='')
else:
    raise SystemExit('unexpected mock Git call: ' + repr(args))
"""


def identity(header):
    return re.search(r'#define SHERPA_ONNX_BUILD_GIT_SHA1 "([^"]+)"',
                     header.read_text()).group(1)


class SourceIdentityTest(unittest.TestCase):
    def setUp(self):
        self.work = ROOT / self._testMethodName
        self.work.mkdir(parents=True, exist_ok=True)
        self.source = self.work / "source"
        self.source.mkdir(exist_ok=True)
        (self.source / "CMakeLists.txt").write_text("# fixture\n")
        (self.source / "sherpa-onnx").mkdir(exist_ok=True)
        (self.source / "sherpa-onnx/example.cc").write_text("int example;\n")
        metadata = self.source / ".git"
        metadata.mkdir(exist_ok=True)
        self.state = metadata / "state.json"
        self.set_state()
        self.git = self.work / "mock-git"
        self.git.write_text(FAKE_GIT.format(python=sys.executable))
        self.git.chmod(0o700)
        self.binary = self.source / "arbitrary-build-name"
        self.header = self.binary / "generated/sherpa-onnx-build-version.h"

    def set_state(self, **values):
        self.state.write_text(json.dumps({"head": HEAD, **values}))

    def generate(self, source=None, header=None, extra=(), expected=0):
        command = [CMAKE, "-DGIT_EXECUTABLE:FILEPATH=" + str(self.git),
                   "-DSHERPA_IDENTITY_SOURCE_DIR:PATH=" + str(source or self.source),
                   "-DSHERPA_IDENTITY_BINARY_DIR:PATH=" + str(self.binary),
                   "-DSHERPA_IDENTITY_OUTPUT_FILE:FILEPATH=" + str(header or self.header),
                   *extra, "-P", MODULE]
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def archive(self, name):
        source = self.work / name
        source.mkdir(exist_ok=True)
        (source / "CMakeLists.txt").write_text("# fixture\n")
        (source / "sherpa-onnx").mkdir(exist_ok=True)
        (source / "sherpa-onnx/example.cc").write_text("int example;\n")
        return source

    def test_clean_full_head_and_commit_date(self):
        self.generate()
        self.assertEqual(identity(self.header), HEAD)
        self.assertIn("2026-12-25T09:12:00+08:00", self.header.read_text())
        calls = (self.source / ".git/commands.jsonl").read_text()
        self.assertNotIn("describe", calls)
        self.assertIn("--no-optional-locks", calls)

    def test_dirty_content_changes_identity(self):
        self.set_state(status=" M tracked.cc\n", diff="first")
        self.generate()
        first = identity(self.header)
        self.assertRegex(first, "^" + HEAD + "-dirty-[0-9a-f]{64}$")
        self.set_state(status=" M tracked.cc\n", diff="second")
        self.generate()
        self.assertNotEqual(identity(self.header), first)

    def test_full_sha256_head_is_not_truncated(self):
        self.set_state(head="3" * 64)
        self.generate()
        self.assertEqual(identity(self.header), "3" * 64)

    def test_untracked_content_changes_identity(self):
        self.set_state(status="?? new.cc\n", untracked="new.cc\n")
        path = self.source / "new.cc"
        path.write_text("first")
        self.generate()
        first = identity(self.header)
        path.write_text("second")
        self.generate()
        self.assertNotEqual(identity(self.header), first)

    def test_unchanged_header_timestamp_is_preserved(self):
        self.set_state(status=" M tracked.cc\n", diff="unchanged")
        self.generate()
        os.utime(self.header, ns=(1000000000000000000, 1000000000000000000))
        before = self.header.stat().st_mtime_ns
        self.generate()
        self.assertEqual(self.header.stat().st_mtime_ns, before)

    def test_head_change_without_source_rewrite(self):
        self.generate()
        before = (self.source / "sherpa-onnx/example.cc").read_bytes()
        self.set_state(head="2" * 40)
        self.generate()
        self.assertEqual(identity(self.header), "2" * 40)
        self.assertEqual((self.source / "sherpa-onnx/example.cc").read_bytes(), before)

    def test_build_outputs_are_excluded_from_git_queries(self):
        self.set_state(status=" M tracked.cc\n", diff="unchanged")
        self.generate()
        calls = [json.loads(x) for x in
                 (self.source / ".git/commands.jsonl").read_text().splitlines()]
        for call in calls:
            if "status" in call or "diff" in call or "ls-files" in call:
                self.assertIn(":(exclude)arbitrary-build-name", call)
        first = identity(self.header)
        (self.binary / "output.o").write_bytes(b"not source")
        self.generate()
        self.assertEqual(identity(self.header), first)

    def test_archive_is_reproducible_across_paths(self):
        a, b = self.archive("archive-a"), self.archive("archive-b")
        result = self.generate(source=a)
        first = identity(self.header)
        self.assertRegex(first, "^source-archive-sha256-[0-9a-f]{64}$")
        self.assertIn("Git metadata is unavailable", result.stderr)
        self.generate(source=b)
        self.assertEqual(identity(self.header), first)
        (b / "sherpa-onnx/example.cc").write_text("int changed;\n")
        self.generate(source=b)
        self.assertNotEqual(identity(self.header), first)

    def test_git_unavailable_has_explicit_fallback(self):
        self.generate(extra=["-DCMAKE_DISABLE_FIND_PACKAGE_Git=TRUE"])
        self.assertTrue(identity(self.header).startswith("source-archive-sha256-"))

    def test_failed_git_does_not_claim_clean_head(self):
        self.set_state(fail=True)
        self.generate()
        self.assertTrue(identity(self.header).startswith("source-archive-sha256-"))

    def test_unsafe_untracked_path_is_rejected(self):
        self.set_state(status="?? unsafe\n", untracked='"line\\\\nname"\n')
        result = self.generate(expected=1)
        self.assertIn("Cannot safely represent", result.stderr)

    @unittest.skipUnless(API_BINARY and API_HEADER, "requires the built public API")
    def test_compiled_public_api_matches_generated_header(self):
        result = subprocess.run([API_BINARY, "version"], capture_output=True,
                                text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("source_identity=" + identity(pathlib.Path(API_HEADER)),
                      result.stdout)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    unittest.main(argv=[sys.argv[0]], verbosity=2)
