# SBA Technical Papers (LaTeX / arXiv Preprint Edition)

English arXiv-style single-column LaTeX editions of SBA's two technical reports (corresponding to `v2.0.0`, decisions D1–D106).

## Files

- `main.tex` / `main.pdf` — AlphaZero Ultimate Tic-Tac-Toe search algorithms & training recipe ablation paper (`references.bib`, `figures/fig1.pdf`–`fig8.pdf`).
- `vulkan.tex` / `vulkan.pdf` — Native Vulkan compute backend & Cooperative Matrix inference paper (`vulkan_refs.bib`, `figures/vk_fig1.pdf`–`vk_fig3.pdf`).

## Build

Using [Tectonic](https://tectonic-typesetting.github.io/) (recommended):

```bash
cd docs/latex
tectonic main.tex
tectonic vulkan.tex
```

Or with standard TeX Live (`latexmk`):

```bash
cd docs/latex
latexmk -pdf main.tex
latexmk -pdf vulkan.tex
```
