# SBA AlphaZero Technical Paper (LaTeX / arXiv Preprint Edition)

English arXiv-style single-column LaTeX edition of the SBA Ultimate Tic-Tac-Toe technical report (corresponding to `v1.8` / `v2.0.0`, decisions D1–D106).

## Files

- `main.tex` — Paper source (arXiv single-column preprint layout, `booktabs`, `natbib`, `hyperref`).
- `references.bib` — 21 verified peer-reviewed / arXiv BibTeX references with clickable DOI / arXiv / conference links.
- `figures/fig1.pdf` .. `figures/fig8.pdf` — Vector PDF figures exported directly from the inline SVGs in `docs/AlphaZero_UTTT_Technical_Report.html`.

## Build

Using [Tectonic](https://tectonic-typesetting.github.io/) (recommended, single-command build with automatic package & BibTeX resolution):

```bash
cd docs/latex
tectonic main.tex
```

Or with standard TeX Live (`latexmk`):

```bash
cd docs/latex
latexmk -pdf main.tex
```

Output: `docs/latex/main.pdf` (gitignored if you prefer not to track compiled PDFs, or attach directly to GitHub Releases).
