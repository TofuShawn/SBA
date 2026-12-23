# Contributing to SBA

Thanks for helping improve **SBA — Basically Awful**.

For local environment setup, toolchain prerequisites, `python dev.py` commands,
and the repository layout, read [`docs/development.md`](docs/development.md)
first.

## Reporting Bugs and Proposing Changes

- Search existing issues and pull requests before opening a new one.
- For bug reports, include:
  - OS, Python version, and whether native binaries (`bin/`) or optional
    `torch` are installed
  - The exact command you ran (for example `python sba.py ...` or
    `python dev.py ...`)
  - Minimal reproduction steps and any relevant error output
- For structural changes (such as `src/` package boundaries, C/Rust FFI
  contracts, or engine behavior), check [`docs/decisions.md`](docs/decisions.md)
  before proposing a redesign so existing constraints are accounted for.

## Pull Request Workflow

1. **Target `dev`**: Open feature, bugfix, and dependency PRs against `dev`.
   `main` is the release branch; changes land on `dev` and pass CI before
   promoting to `main`.
2. **Keep changes focused**: Aim for one logical change per commit, with every
   intermediate commit passing tests and linters (see
   [`.gitmessage`](.gitmessage)).
3. **Use Conventional Commits**: Format commit messages and PR titles as
   `<type>(<scope>): <subject>` (imperative mood, lowercase start, no trailing
   period). PRs into `main` are squash-merged, so clean PR titles map directly
   to release history. In the PR or commit body, explain *why* the change is
   needed and include verification results.
4. **Do not commit local artifacts**: Keep compiled binaries (`bin/`,
   `target/`), local runtime logs (`logs/`), and trained model weights
   (`models/`, gitignored) out of commits.
5. **Keep technical report citations intact**: If you change line numbers inside
   code spans quoted by `docs/AlphaZero_UTTT_Technical_Report.html`, update
   the matching references and verify with
   `python docs/static-build/check-report.py` and
   `python docs/static-build/check-report-blocks.py`.

## Checks Before Submitting

Run all pre-commit gates in order (stopping at the first failure):

```bash
python dev.py check
```

This runs `lint`, `format`, `fmt`, `mypy`, `cgate`, `report`, `clippy`,
`clippy-core`, `clippy-tui`, `test-rust`, `test`, and `self-test` sequentially
(see [`docs/development.md`](docs/development.md) to run individual tasks or
forward extra flags).

**CPU-only / headless environments:**

- `clippy-core` checks the default `wgpu` + native Vulkan features at compile
  time and needs no GPU device.
- `test-rust` already passes `--no-default-features --features cpu` to
  `sba-core`, so Cargo tests run on CPU without Vulkan/DX12.
- If you want `pytest` to run the `sba-core` binary tests (`sba_debug`,
  `sba_selfplay`, `bench_burn`) on a machine without a GPU—just as headless
  Linux CI does—build them with the CPU backend:

  ```bash
  cargo build -p sba-core --no-default-features --features cpu \
      --bin sba_debug --bin sba_selfplay --bin bench_burn
  ```

  When those binaries are absent, `pytest` skips the exe-dependent tests; if
  they were built with the default `wgpu` backend (via `python dev.py build`),
  executing them requires a working GPU runtime.

CI runs these checks across Linux and Windows, along with `pip-audit` and
`pytest --cov` (65% minimum floor in [`pyproject.toml`](pyproject.toml)).

## Licensing of Contributions

This repository uses a split license recorded in [`NOTICE`](NOTICE):

- **Code and engineering records** (`src/`, `tests/`, C and Rust crates, root
  build/CI scripts, `docs/decisions.md`, `docs/development.md`, `CONTRIBUTING.md`,
  `docs/releases/*.md`, `docs/rocm-wsl2.md`): **GPL-3.0-or-later**
  ([`LICENSE`](LICENSE)).
- **Authored documents and artwork** (`docs/AlphaZero_UTTT_Technical_Report.html`,
  `docs/tutorial-zh*.md`, `static/backgrounds/*.svg`): **CC BY-NC 4.0**
  ([`LICENSE.docs`](LICENSE.docs)).
- **Trained model weights** (`.pt`, `.safetensors`, when published separately):
  **Apache-2.0** ([`LICENSE.models`](LICENSE.models)).

By submitting a pull request, you agree that your contribution is licensed under
the license covering the files you add or modify. Any third-party assets or
dependencies introduced must have a compatible license and proper attribution
in [`NOTICE`](NOTICE) and [`README.md`](README.md).
