# Research paper (IEEE format)

An IEEE journal-style manuscript of this project, grounded in the de-risk results
and figures.

- [`main.tex`](main.tex) - the paper (`IEEEtran`, two-column journal format).
- [`references.bib`](references.bib) - bibliography.
- [`figures/`](figures/) - the four result figures, bundled here so the paper is
  self-contained and the `\graphicspath` resolves both locally and on Overleaf.
  (They are copies of the canonical figures in
  `../experiments/260605_phase5_probe_derisk/figures/`, kept as a fallback path.)

## Title

> Probing the Channel Between Agents: Sparse Autoencoders, Linear Probes, and
> Causal Interventions for Cross-Agent Deception Detection in Multi-Agent RAG
> Pipelines

## Build

### Option A - Overleaf (no local install)

1. Upload the **entire `paper/` folder** (it already contains `main.tex`,
   `references.bib`, and the `figures/` subfolder). The easiest way is to zip
   `paper/` and use Overleaf's "New Project -> Upload Project".
2. Set the compiler to **pdfLaTeX** and compile (Overleaf runs BibTeX
   automatically). No path edits are needed - the figures resolve from
   `figures/`.

### Option B - Local TeX Live / MiKTeX

```bash
cd paper
latexmk -pdf main.tex
# or, manually:
#   pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`latexmk` resolves the `../experiments/...` figure paths automatically when run
from this `paper/` directory.

## Notes

- Format: standard two-column `\documentclass[journal]{IEEEtran}`. A one-column,
  12 pt draft variant is provided as a commented alternative at the top of
  `main.tex`.
- Length target: ~6 pages in the two-column journal format (including figures and
  references).
- The manuscript is framed honestly as a **de-risk study**: CPU-proxy results
  bound the method, not the phenomenon, and the representation backend swaps to
  Gemma 2-2B + Gemma Scope SAEs via a single configuration flag.
