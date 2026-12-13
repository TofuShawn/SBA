## Summary

<!-- Describe what this PR changes and why. -->

- Related issue / decision: <!-- e.g. Closes #123 or docs/decisions.md Dxx -->

## Verification

<!-- List the checks or benchmarks you ran and their observed results. -->

- `python dev.py check`

## Checklist

- [ ] Base branch is `dev` (unless promoting `dev` to `main`)
- [ ] PR title follows Conventional Commits (`<type>(<scope>): <subject>`, imperative lowercase, no trailing period)
- [ ] Local gates pass (`python dev.py check`; note any CPU-only `--features cpu` or skipped native steps)
- [ ] Technical report citations updated and verified (`python docs/static-build/check-report.py`) if quoted code spans changed
- [ ] Contribution follows the split license in `NOTICE` (`GPL-3.0-or-later` for code/records, `CC BY-NC 4.0` for docs/SVGs, `Apache-2.0` for weights) and omits `bin/`, `target/`, `logs/`, and `models/`
