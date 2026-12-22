---
title: When Is a Wiggle a Loop?
emoji: 🌀
colorFrom: green
colorTo: indigo
sdk: static
pinned: false
license: mit
short_description: How TopPT separates periodic loops from trends.
tags:
  - explainer
  - topological-data-analysis
  - persistent-homology
  - periodicity-detection
  - neurips-2026
---

# When Is a Wiggle a Loop?

A single-page interactive explainer for **[Topological Periodicity Test (TopPT) via Confidence Bound of Time-Delay Embeddings](https://arxiv.org/abs/2512.06324v4)** (NeurIPS 2026).

Companion full reproduction Space (code, 4,200-replicate Table 1 data, logs, verdict, and agent trace):
https://huggingface.co/spaces/Fulmen-Draco/toppt-2512-06324-table1-repro

## Why I chose this concept

Two things in TopPT genuinely surprised and confused me when reading and reproducing the paper:

1. **Why classic spectral tests fail so badly on simple trends.** In Table 1, standard periodicity tests (Generalized Lomb–Scargle, Fisher's *g*-test, and permutation periodograms) reject a straight line, a parabola (*h*<sub>2</sub>), and a drifting wiggle (*h*<sub>4</sub>) as "periodic" **100% of the time**, whereas TopPT rejects them **0% of the time**. Calling a parabola "periodic" sounds absurd until you remember that periodograms only test whether Fourier energy concentrates at *some* frequency—not whether the signal actually repeats in phase space.
2. **How the persistence rejection wedge works—and why a hidden 2× convention flips the test.** TopPT's rejection rule *R*(*r*<sub>α</sub>) = {(*b*, *d*) : *b* ≤ *r*<sub>α</sub>, *d* − *b* > 2*r*<sub>α</sub>} looks abstract on paper. Even more confusingly, when reproducing Table 1 from scratch I found that feeding raw `ripser` persistence diagrams into *R*(*r*<sub>α</sub>) reproduces Table 1, while dividing by 2 to match the paper's own radius-indexed Vietoris–Rips definition (Appendix B, Definition B.2, required for the stability theorem *d*<sub>B</sub> ≤ *d*<sub>H</sub>) causes periodic signal *f*<sub>2</sub> to collapse from `1.000` to `0.000` detection even with zero noise.

I wanted a single screen where a CS undergraduate can *see* the entire pipeline happen live—from a 1D wiggle to a 2D loop, to growing balls, to subsampling gaps, to the rejection wedge and the 2× scale flip—without having to parse algebraic topology notation first.

## How this Space explains it

The whole page is one synchronized three-panel scene—**1D Signal *y*(*t*)** on the left, **2D Delay Space (*y*(*t*), *y*(*t* + τ))** in the middle, and the **exact Persistence Diagram (*b*, *d*)** on the right—controlled by four stepped tabs at the top:

1. **Delay loop.** A sliding window [*t*, *t* + τ] moves along the 1D signal (draggable or animated) and plots the pair (*y*(*t*), *y*(*t* + τ)) in 2D. Switching between periodic signals (*f*<sub>1</sub>, *f*<sub>2</sub>) and non-periodic trends (*h*<sub>2</sub>, *h*<sub>4</sub>) shows immediately why a periodic wave closes into a circle *S*<sup>1</sup> while a trend stays an open path—even as the live Fisher *g*-test readout at the bottom rejects every signal as "periodic."
2. **Grow balls.** A radius slider *r* expands Euclidean disks around every embedded point and draws the exact 2D Alpha/Čech complex live. Quick-jump buttons (`Birth b`, `Mid-loop`, `Death d`) let you see the exact moment the disks close into a ring (*r* = *b*) and the moment they fill the interior shut (*r* = *d*), synced to a crosshair on the persistence diagram.
3. **Subsample band.** Clicking **Draw new subsample** selects a random subset *S*<sub>*b*</sub> of embedded points in amber and draws a red arrow showing the exact worst-case Hausdorff distance *d*<sub>H</sub>(*S*<sub>*n*</sub>, *S*<sub>*b*</sub>) from the farthest missed point to its nearest kept neighbor. Computing 150 Monte Carlo subsamples live in the browser gives *ĉ*<sub>α</sub> = 2 *q*<sub>0.95</sub>(*d*<sub>H</sub>), which carves out the diagonal confidence band and the green rejection wedge *R*(*r*<sub>α</sub>) on the diagram.
4. **Test & 2× trap.** You can drag the bounded noise slider σ, switch between **Raw *ĉ*<sub>α</sub>** and **Robust (*ĉ*<sub>α</sub> + 5ζ)** to see interpolation-error inflation shrink the wedge, and toggle **Radius (1×, Def. B.2)** vs. **Diameter (2×, raw `ripser`)** to watch the persistence point jump across the boundary—directly mirroring the 21D Table 1 reproduction numbers shown at the bottom.

## Simplifications

- **2D embedding (*m* = 1) instead of 21D (*m* = 20):** The paper's Table 1 embeds signals in ℝ<sup>21</sup> with *n* = 336, *b* = 120, *B* = 500. To make the geometry, growing balls, and Hausdorff gap directly visible at 60 fps in the browser, the interactive stage uses a 2D quarter-period embedding (*y*(*t*), *y*(*t* + τ)) with *n* = 163, *b* = 148 (≈ 0.91*n*, analogous to the high finite-sample subsample fraction used in Appendix A.3) and *B* = 150, while displaying our verified 21D Table 1 rates (4,200 replicates) alongside it in the readout strip.
- **Exact 2D Čech/Alpha persistence:** Because a 2D Alpha complex is homotopy-equivalent to the exact union of Euclidean balls (Čech filtration—the exact filtration used in TopPT's theorems), the browser computes exact *H*<sub>1</sub> persistence via Bowyer–Watson Delaunay triangulation and dual Union-Find (Alexander duality) with zero approximation.
- **Zero backend:** A single standalone `index.html` with no JS dependencies beyond optional Google Fonts (clean system-font fallback offline).
