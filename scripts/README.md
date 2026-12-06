# Release validation

For ordinary launcher development after installing the package and
`requirements-test.txt`, use `python -B scripts/run_launcher_tests.py`. Add
`--optimized` to repeat the assertions with Python `-O`. This public wrapper
uses the same installed-only import bootstrap and canonical temporary paths as
the clean distribution checks; it does not run whole-book numerical regression.
Use a normal `pip install .` or wheel installation, rather than an editable
install: the wrapper intentionally rejects a package imported from the checkout.

Run from a clean checkout with the separately supported Python version:

```sh
python -m pip install -r requirements-build.txt -r requirements-test.txt
python -B -m unittest discover -s scripts -p 'test_*.py' -v
python -m pip download --only-binary=:all: -r requirements-build.txt -r requirements-test.txt --dest ../launcher-tool-wheelhouse
python -B scripts/check_release.py
python -m build --no-isolation
python -B scripts/check_release.py --dist dist/neuralpde_book-1.1.0rc1-py3-none-any.whl --dist dist/neuralpde_book-1.1.0rc1.tar.gz
python -B scripts/test_distributions.py --tool-wheelhouse ../launcher-tool-wheelhouse --report-dir ../release-install-evidence
```

The build frontend creates the source distribution first and builds the wheel
from that source distribution. Exact tool pins and `--no-isolation` prevent the
backend from silently selecting a different build version. For byte-comparable
archive timestamps, set `SOURCE_DATE_EPOCH` to the source commit timestamp before
building. These tool pins are not a complete transitive dependency lock.

`check_release.py` checks metadata/version agreement, payload hashes and inventory,
required legal files, public Markdown links, native regression registrations,
English text and high-confidence credential patterns. It inspects wheel/sdist
members without extraction and compares every packaged source byte. Mathematical
Markdown/code and retained vendor grammar are handled separately. A required
immutable identity containing non-English text may use
`release_text_exceptions.json`: a list of `path`, `line_sha256` and `reason`
records. Each exception must match an existing exact line; it never exempts
credentials or an entire first-party file. This is a bounded hygiene gate, not
proof that Git history, all binary content or every possible secret is safe.

`test_distributions.py` installs the wheel and source distribution separately in
fresh virtual environments, outside the checkout, with system site-packages
disabled. Each child installs its exact tool pins and pytest from the required
offline wheelhouse. Parent-venv tools and global scientific packages are not
inherited; a child runtime probe rejects visible NumPy, SciPy or PyTorch. The
separate download stage may access the package index, while child installation
and tests use no index. Child pip caches are disabled, so source-distribution
installation does not require access to a user-global wheel cache.
Wheelhouse checksums and each resolved child environment
are retained in the evidence directory. Source equality, public launcher operations and the top-level launcher
tests run normally and with `-O`. The pytest bootstrap first rejects a package
origin inside the checkout, then exposes only the installed payload and its
`src` directory for launcher contracts that directly import `book_driver`.
Temporary paths are canonicalized before subprocess tests, including Windows
short-path aliases; test assertions remain intact. Receipts and logs stay in a new external
directory, and failures do not overwrite previous attempts.

`.github/workflows/release-checks.yml` defines automatic Ubuntu Python 3.11/3.12
and Windows 3.12 launcher checks. A separate dependency job installs the supported
CPU requirements, build tools and audit runner, records its resolved environment,
then audits that installed graph with OSV and strict failure handling. It does
not resolve generic CUDA dependencies or audit the archival environment.
`.github/workflows/numerical-checks.yml` is a separate manual
Linux CPU regression workflow. It initializes an external installed workspace,
calls the public `check` command (the combined `book_checks.py` registrations,
including its optimized repeat), and retains logs without model/data outputs.
These workflow definitions do not establish that GitHub Actions has run. The
manual workflow runs bounded regression fixtures; it never executes the formal
69-case training plan. No workflow publishes a package, Release or checkpoint.

Action revisions are pinned to verified upstream commits, with read-only token
permissions and checkout credentials disabled. Review these pins and advisory
results when updating dependencies. The current archival scientific environment
remains separate from the supported public environment.

The actions declare the supported Node.js 24 runtime: checkout 7.0.1,
setup-python 7.1.0 and upload-artifact 7.0.2. They require Actions Runner
2.327.1 or newer; these workflows target current GitHub-hosted Ubuntu/Windows
runners. GitHub retired Node.js 20 on September 23, 2026. This runtime review
does not claim that GitHub Actions has executed these workflow definitions.

References: [Python build frontend](https://build.pypa.io/en/stable/),
[Setuptools data-file exclusions](https://setuptools.pypa.io/en/latest/userguide/datafiles.html),
[GitHub workflow security](https://docs.github.com/en/actions/reference/security/secure-use),
and [pip-audit](https://github.com/pypa/pip-audit).
