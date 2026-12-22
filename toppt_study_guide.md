# Understanding TopPT (`arXiv:2512.06324v4`): Preliminaries, Theory, Our Inconclusive Verdict, and Experimental Caveats

**Paper:** *Topological Periodicity Test (TopPT) via Confidence Bound of Time-Delay Embeddings* — Donghyun Park, Junhyun An, Taehyoung Kim, Jisu Kim (NeurIPS 2026, https://arxiv.org/abs/2512.06324v4).  
**Our Companion Artifacts:**
- Full Reproducibility Space (4,200 replicates, code, logs, CSVs): https://huggingface.co/spaces/Fulmen-Draco/toppt-2512-06324-table1-repro
- Interactive Visual Explainer (*When Is a Wiggle a Loop?*): https://huggingface.co/spaces/Fulmen-Draco/toppt-2512-06324-explainer
- Agent Session Trace Dataset: https://huggingface.co/datasets/Fulmen-Draco/toppt-2512-06324-agent-trace

---

## 1. The Core Idea in Two Sentences

Classical periodicity tests (Generalized Lomb–Scargle, Fisher's $$g$$-test, permutation periodograms) ask whether a 1D time series has strong energy at *some* frequency, so they routinely flag smooth non-periodic trends (like a straight line or parabola) as "periodic" 100% of the time. **TopPT** instead embeds the 1D signal into a higher-dimensional phase space via **sliding-window (time-delay) embedding**, uses **persistent homology** to measure whether the resulting point cloud forms a 1D closed loop ($$S^1$$) rather than an open curve (an interval), and calibrates a statistical **subsampling confidence radius** to test periodicity with asymptotic Type I and Type II error control.

```mermaid
flowchart LR
    A["1D noisy observations<br/>Y_i = f(s_i) + xi_i"] --> B["Piecewise-linear<br/>interpolant f_hat"]
    B --> C["Sliding-window cloud<br/>SW_{m,tau} f_hat(T) in R^{m+1}"]
    C --> D["Vietoris-Rips H1<br/>persistence diagram P_1"]
    C --> E["Subsampling Hausdorff<br/>c_hat_alpha = 2 L^{-1}(alpha)"]
    E --> F["Optional noise inflation<br/>c_err = c_hat_alpha + 5 zeta"]
    D --> G{"Point (b, d) in R(r)?<br/>b <= r and d - b > 2r"}
    F --> G
    G -- Yes --> H["Reject H_0: Periodic loop"]
    G -- No --> I["Keep H_0: Non-periodic"]
```

---

## 2. Mathematical Preliminaries (From Scratch)

### 2.1 Time-Delay (Sliding-Window) Embedding
Given a continuous scalar signal $$f : \mathbb{R} \to \mathbb{R}$$, an integer embedding parameter $$m \ge 1$$, and a time lag $$\tau > 0$$, the **sliding-window embedding** maps each anchor time $$t$$ into $$\mathbb{R}^{m+1}$$:

$$SW_{m,\tau} f(t) = \bigl[f(t),\ f(t+\tau),\ f(t+2\tau),\ \dots,\ f(t+m\tau)\bigr]^\top \in \mathbb{R}^{m+1}.$$

- **Intuition:** Think of taking a snapshot of $$m+1$$ consecutive readings spaced by $$\tau$$. In 2D ($$m=1$$), you plot $$(f(t), f(t+\tau))$$.
  - If $$f(t) = \cos(\omega t)$$ and $$\tau$$ is a quarter period, then $$f(t+\tau) = -\sin(\omega t)$$, so $$(f(t), f(t+\tau))$$ traces a **circle** ($$S^1$$). Every time $$t$$ advances by one full period $$\Xi$$, the vector returns to the exact same point in $$\mathbb{R}^{m+1}$$.
  - If $$f(t)$$ is a monotone trend or non-repeating curve (like $$h_1(t) = (t-\pi)/\pi$$ or $$h_2(t) = ((t-\pi)/\pi)^2$$), the vector never closes back on itself, so its image is topologically an **open interval** (contractible, zero loops).
- **Domain extension:** Because evaluating $$SW_{m,\tau} f(t)$$ for $$t \in \mathbb{T} = [T_{\min}, T_{\max}]$$ accesses values up to $$t + m\tau$$, the signal must be observed on the extended interval $$J_{m,\tau} := [T_{\min}, T_{\max} + m\tau]$$.
- **Known-period lag rule:** When testing a known (or candidate) period $$\Xi$$, the paper sets $$\tau = \Xi / (m + 1)$$ so one window spans nearly a full period ($$m\tau = \frac{m}{m+1}\Xi$$), maximizing the roundness and diameter of the embedded loop (consistent with Perea & Harer 2015, *SW1PerS*).

### 2.2 Topology, Homology, and Betti Numbers
Algebraic topology classifies shapes up to continuous deformation (**homotopy equivalence**):
- **$$\beta_0$$** (0th Betti number): counts **connected components**.
- **$$\beta_1$$** (1st Betti number): counts **1-dimensional loops (holes)** that cannot be continuously shrunk to a point inside the shape.
  - A **circle** $$S^1$$ has $$\beta_0 = 1,\ \beta_1 = 1$$.
  - A **line segment / interval** $$[0, 1]$$ is **contractible** and has $$\beta_0 = 1,\ \beta_1 = 0$$.

### 2.3 Growing Balls: Čech vs. Vietoris–Rips Filtrations
We only observe a finite point cloud $$X = \{x_1, \dots, x_n\} \subset \mathbb{R}^{m+1}$$, which by itself is just $$n$$ disconnected dots ($$\beta_1 = 0$$). To recover the shape of the underlying curve $$M$$, we thicken $$X$$ by placing a Euclidean ball $$B(x_i, r)$$ of radius $$r \ge 0$$ around every point and watching the topology change as $$r$$ increases from $$0$$ to $$\infty$$.

1. **Čech complex $$\mathcal{C}(r)$$** (Appendix B, Definition B.1):
   $$\mathcal{C}(r) := \Bigl\{\sigma \subseteq X : \bigcap_{x \in \sigma} B(x, r) \neq \emptyset\Bigr\}.$$
   By the **Nerve Theorem**, $$\mathcal{C}(r)$$ has the *exact* same homotopy type as the union of Euclidean balls $$X^r = \bigcup_{x \in X} B(x, r)$$. However, checking multi-ball intersections in $$\mathbb{R}^{21}$$ is computationally expensive.

2. **Vietoris–Rips (VR) complex $$\mathcal{VR}(r)$$** (Appendix B, Definition B.2):
   $$\mathcal{VR}(r) := \bigl\{\sigma \subseteq X : d(x_i, x_j) < 2r\ \text{for all } x_i, x_j \in \sigma\bigr\}.$$
   It only requires pairwise distances (a triangle enters as soon as all three edges exist), and tightly interleaves with the Čech filtration:
   $$\mathcal{C}(r) \subseteq \mathcal{VR}(r) \subseteq \mathcal{C}\!\left(\sqrt{\frac{2D}{D+1}}\, r\right) \subseteq \mathcal{C}(2r).$$

> [!IMPORTANT]
> **Notice the factor of 2 in Definition B.2 (`d < 2r`)!** Under this **radius-indexed** convention, an edge of length $$d(x_i, x_j)$$ enters at filtration value $$r = d(x_i, x_j) / 2$$. Standard TDA libraries like `ripser` and `gudhi` instead use the **diameter-indexed** convention where that same edge enters at $$\epsilon = d(x_i, x_j) = 2r$$. That factor of 2 is the exact root cause of our inconclusive verdict (Section 4).

### 2.4 Persistent Homology & Persistence Diagrams
As the scale $$r$$ grows:
- A 1D loop is **born** at scale $$b$$ when neighboring balls connect to close a ring.
- That loop **dies** at scale $$d > b$$ when the balls swell across the interior and fill the hole shut.

Collecting every feature as a point $$(b, d)$$ above the diagonal $$\Delta = \{(x, x) : x \in \mathbb{R}\}$$ produces the **1D persistence diagram** $$\mathcal{P}_1(X)$$:
- **Persistence** $$d - b$$ measures how prominent the loop is (its $$L_\infty$$ distance to the diagonal is $$(d - b)/2$$).
- Real geometric loops sit **high above the diagonal** (small $$b$$, large $$d$$).
- Sampling noise creates short-lived features **close to the diagonal** ($$d - b \approx 0$$).

### 2.5 Hausdorff Distance, Bottleneck Distance, and the Stability Theorem
How much can a persistence diagram move when a point cloud is perturbed?

- **Hausdorff distance $$d_H(X, Y)$$** measures the worst-case distance from any point in one set to its nearest neighbor in the other:
  $$d_H(X, Y) = \max\Bigl\{\sup_{x \in X}\inf_{y \in Y}\|x - y\|_2,\ \sup_{y \in Y}\inf_{x \in X}\|x - y\|_2\Bigr\}.$$
  When $$S_b \subseteq S_n$$ is a subsample of $$S_n$$, every point of $$S_b$$ has distance 0 to $$S_n$$, so $$d_H(S_n, S_b)$$ simplifies to the **worst missed point** in $$S_n$$:
  $$d_H(S_n, S_b) = \max_{x \in S_n} \min_{y \in S_b} \|x - y\|_2.$$

- **Bottleneck distance $$d_B(\mathcal{P}(X), \mathcal{P}(Y))$$** is the minimax $$L_\infty$$ matching cost between two diagrams (allowing unmatched points to match to the diagonal $$\Delta$$):
  $$d_B(\mathcal{P}(X), \mathcal{P}(Y)) = \inf_{\gamma} \sup_{p \in \mathcal{P}(X)} \|p - \gamma(p)\|_\infty.$$

- **Stability Theorem** (Chazal et al. 2012; Paper Appendix B): For **radius-indexed** Čech or VR filtrations,
  $$d_B(\mathcal{P}_k(X), \mathcal{P}_k(Y)) \le d_H(X, Y).$$
  For **diameter-indexed** VR (`ripser` default, where every birth and death is multiplied by 2), the exact stability bound is:
  $$d_B(\mathcal{P}_k^{\mathrm{diam}}(X), \mathcal{P}_k^{\mathrm{diam}}(Y)) \le 2\, d_H(X, Y).$$

### 2.6 Manifold Reach and Fasy et al. (2014) Subsampling Confidence Bounds
- **Reach:** The *reach* of a curve $$M \subset \mathbb{R}^D$$ is the largest radius $$R$$ such that every point within distance $$R$$ of $$M$$ has a *unique* closest point on $$M$$ (it combines local curvature and global self-closeness). Positive reach guarantees that thickening $$M$$ by any $$r < \mathrm{reach}(M)$$ does not change its topology (deformation retraction).
- **Subsampling confidence bound (Fasy et al. 2014, Theorem 3):** Given i.i.d. points $$S_n = \{X_1, \dots, X_n\}$$ sampled from a regular distribution supported on $$M$$, draw subsamples $$S_{b,n}^{(j)}$$ of size $$b = o(n / \log n)$$ without replacement and compute the empirical tail of Hausdorff distances:
  $$\bar L(t) = \frac{1}{B} \sum_{j=1}^B \mathbb{I}\bigl(d_H(S_n, S_{b,n}^{(j)}) > t\bigr), \qquad c_\alpha = 2\,\bar L^{-1}(\alpha),$$
  where $$\bar L^{-1}(\alpha) = \inf\{t \ge 0 : \bar L(t) \le \alpha\}$$ is the upper $$\alpha$$-quantile (i.e. $$(1-\alpha)$$-quantile). Then asymptotically,
  $$\mathbb{P}\bigl(d_B(\mathcal{P}(S_n), \mathcal{P}(M)) > c_\alpha\bigr) \le \alpha + O\bigl((b/n)^{1/4}\bigr).$$
  *(Why the factor of 2 in $$c_\alpha = 2 L^{-1}(\alpha)$$? It comes from Fasy et al.'s subsampling concentration proof for radius-indexed distance/Čech persistence — it is NOT a diameter conversion!)*

---

## 3. How the TopPT Paper Puts This Together

### 3.1 Quantitative Periodicity vs. Non-Periodicity (Section 3)
A naive binary split ("periodic vs. not periodic") is statistically untestable because a non-periodic curve can get arbitrarily close to a periodic one (and constant functions have ill-posed periods and collapse to a single point). TopPT therefore separates the two hypotheses quantitatively in the **phase plane** $$\Phi_f(t) = (f(t), f'(t))$$:

- **$$(\Xi, d, \epsilon)$$-periodic ($$H_1$$):** $$f$$ is $$\Xi$$-periodic, and whenever two times are at least $$d$$ apart modulo $$\Xi$$ ($$\min_{k \in \mathbb{Z}}|t_1 - t_2 + k\Xi| \ge d$$),
  $$|f(t_1) - f(t_2)| \ge \epsilon \quad \text{or} \quad |f'(t_1) - f'(t_2)| \ge \epsilon.$$
- **$$(d, \epsilon)$$-non-periodic on $$J_{m,\tau}$$ ($$H_0$$):** Whenever $$t_1, t_2 \in J_{m,\tau}$$ satisfy $$|t_1 - t_2| \ge d$$,
  $$|f(t_1) - f(t_2)| \ge \epsilon \quad \text{or} \quad |f'(t_1) - f'(t_2)| \ge \epsilon.$$

**What this deliberately excludes:** constant/near-constant signals, quasi-periodic signals, and signals with **partial recurrence** (like phase-drifting chirps $$g_1$$ or amplitude-modulated sinusoids $$g_2$$, which form loop-like trajectories and therefore sit *outside* the clean topological null $$H_0$$).

### 3.2 Support-Level Topological Separation (Section 4)
Under $$C^{2,1}$$ smoothness and derivative non-flattening assumptions (Appendix A), Theorems 4.1 & 4.2 prove a positive reach lower bound $$a_{m,\tau} > 0$$ for the true sliding-window curve $$M_{m,\tau} = SW_{m,\tau} f(\mathbb{T})$$ when $$m\tau$$ is sufficiently large and $$\tau$$ is sufficiently small:
- **Under $$H_0$$ (Corollary 4.1):** $$M_{m,\tau}$$ is homeomorphic to an interval, so its Čech 1D persistence diagram has **no feature born before $$a_{m,\tau}$$**:
  $$\mathcal{P}_1(M_{m,\tau}) \cap \bigl([0, a_{m,\tau}) \times \mathbb{R}\bigr) = \emptyset.$$
- **Under $$H_1$$ (Corollary 4.2):** $$M_{m,\tau}$$ is homeomorphic to $$S^1$$, so its Čech 1D persistence diagram has **exactly one early-born loop**:
  $$\mathcal{P}_1(M_{m,\tau}) \cap \bigl([0, a_{m,\tau}) \times \mathbb{R}\bigr) = \{(0, D)\} \quad \text{with } D \ge a_{m,\tau}.$$

### 3.3 Bounded-Error Linear Interpolation (Section 5.2 & Appendix E)
In practice, we do not observe exact delayed vectors $$SW_{m,\tau} f(t_j)$$. Instead we observe noisy scalars $$Y_i = f(s_i) + \xi_i$$ with $$|\xi_i| \le \sigma_N$$ on a grid $$s_0 < \dots < s_N$$ with maximum spacing $$\Delta_N = \max_i (s_{i+1} - s_i)$$, and form a piecewise-linear interpolant $$\hat f_N$$. Assuming $$|f''(t)| \le L_{\mathrm{int}}$$, Taylor's theorem bounds the scalar error by:

$$\eta_N := \sigma_N + \frac{\Delta_N^2}{8} L_{\mathrm{int}}, \qquad \zeta_{m,N} := \sqrt{m+1}\,\eta_N.$$

Then every embedded vector shifts by at most $$\zeta_{m,N}$$ in $$\ell_2$$ norm, so $$d_H(\hat X_{m,\tau}, X_{m,\tau}) \le \zeta_{m,N}$$ and:
1. By stability (with constant 1, radius-indexed!), $$d_B(\mathcal{P}(\hat X), \mathcal{P}(X)) \le \zeta_{m,N}$$ (Lemma E.1).
2. By the triangle inequality on subsamples, each subsample Hausdorff distance shifts by at most $$2\zeta_{m,N}$$, so $$|c_\alpha - \hat c_\alpha| \le 4\zeta_{m,N}$$ (Lemma E.2).
3. Combining both gives the **robust error-inflated confidence radius** (Theorem 5.2):
   $$\hat c_\alpha^{\mathrm{err}} := \hat c_\alpha + 5\,\zeta_{m,N}, \qquad \mathbb{P}\bigl(d_B(\mathcal{P}(\hat X_{m,\tau}), \mathcal{P}(M_{m,\tau})) > \hat c_\alpha^{\mathrm{err}}\bigr) \le \alpha + O\bigl((b/n)^{1/4}\bigr).$$

### 3.4 The TopPT Rejection Rule & Error Control (Section 6)
Given an observed delay cloud $$Y$$ and confidence radius $$r_\alpha$$ ($$\hat c_\alpha$$ for **raw TopPT**, $$\hat c_\alpha^{\mathrm{err}}$$ for **robust TopPT**), define the **rejection wedge**:

$$R(r_\alpha) := \bigl\{(b, d) \in \mathbb{R}^2 : b \le r_\alpha \ \text{ and }\ d - b > 2 r_\alpha\bigr\}.$$

TopPT rejects $$H_0$$ (declares periodicity, $$\psi(Y) = 1$$) if and only if $$\mathcal{P}_1(Y) \cap R(r_\alpha) \neq \emptyset$$.

**Why those exact inequalities?** On the high-probability event $$E_\alpha = \{d_B(\mathcal{P}_1(Y), \mathcal{P}_1(M_{m,\tau})) \le r_\alpha\}$$ and the separation event $$A_\alpha^r = \{a_{m,\tau} > 4 r_\alpha\}$$:
- **Under $$H_0$$:** No point in $$\mathcal{P}_1(M)$$ has birth $$< a_{m,\tau} > 4 r_\alpha$$, so any empirical point with $$b_p \le r_\alpha$$ is farther than $$3 r_\alpha$$ from every off-diagonal true point and farther than $$r_\alpha$$ from the diagonal (since $$(d_p - b_p)/2 > r_\alpha$$) — contradiction! Thus Type I error $$\le \alpha + O((b/n)^{1/4})$$.
- **Under $$H_1$$:** The true point $$(0, D)$$ with $$D \ge a_{m,\tau} > 4 r_\alpha$$ must match an empirical point with $$b_p \le r_\alpha$$ and $$d_p \ge D - r_\alpha$$, so $$d_p - b_p \ge D - 2r_\alpha > 2r_\alpha$$ — guaranteed to land inside $$R(r_\alpha)$$! Thus Type II error $$\le \alpha + O((b/n)^{1/4})$$.

---

## 4. Why We Found Table 1 **Inconclusive** (The Core Discovery)

Because no official author code (`simulation/run_synthetic.py`) was published, we implemented the entire pipeline from the paper's LaTeX specification and ran the **full paper scale** (6 signals × 7 bounded-error settings × 100 paired seeds = **4,200 replicates**).

### 4.1 The Factor-of-2 Vietoris–Rips Scale Mismatch
We uncovered a direct mathematical contradiction between **the paper's written theory** and **what reproduces Table 1 (and Appendix Table 3)**:

| Convention | Filtration Definition | Stability Constant | Exact Rejection Threshold on Raw `ripser` Output $$(b_{\mathrm{diam}}, d_{\mathrm{diam}})$$ | Matches Paper's Theory? | Matches Paper's Table 1 & Table 3? |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **Convention A: Diameter VR** (raw `ripser` plugged directly into $$R(r_\alpha)$$) | Edge enters at $$\epsilon = d(x_i, x_j)$$ | $$d_B \le 2\,d_H$$ | $$b_{\mathrm{diam}} \le r_\alpha,\quad d_{\mathrm{diam}} - b_{\mathrm{diam}} > 2 r_\alpha$$ | **No** (halves the certified confidence radius!) | **Yes — all 30/30 Table 1 cells + Table 3** |
| **Convention B: Radius VR** (`ripser / 2`, matching Appendix B, Def. B.2) | Edge enters at $$r = d(x_i, x_j)/2$$ | $$d_B \le 1\cdot d_H$$ | $$b_{\mathrm{diam}} \le 2 r_\alpha,\quad d_{\mathrm{diam}} - b_{\mathrm{diam}} > 4 r_\alpha$$ | **Yes** (Theorems 5.1, 5.2, 6.2) | **No — $$f_2$$ collapses to `0.000` even at $$\sigma=0$$!** |

### 4.2 Executable Numerical Proof of the Stability Constant (`verify_theory.py`)
To verify the factor-of-2 constant beyond any doubt, we tested two regular 20-gons in $$\mathbb{R}^2$$ of radius $$R = 1.0$$ and $$R = 1.2$$ (exact Hausdorff distance $$d_H(X, Y) = 0.200000$$):
- **Raw `ripser` (diameter VR):** $$H_1(X) = (0.3129, 1.7820)$$, $$H_1(Y) = (0.3754, 2.1384)$$ $$\implies$$ $$d_B = 0.356403$$, ratio **$$d_B / d_H = 1.7820 > 1$$** (violates the paper's Stability Theorem $$d_B \le d_H$$!).
- **`ripser / 2` (radius VR, Def. B.2):** $$H_1(X) = (0.1564, 0.8910)$$, $$H_1(Y) = (0.1877, 1.0692)$$ $$\implies$$ $$d_B = 0.178201$$, ratio **$$d_B / d_H = 0.8910 \le 1$$** (satisfies $$d_B \le d_H$$!).

### 4.3 Why Radius VR Breaks on $$f_2$$ at Table 1's Sample Size
At Table 1's parameters ($$N=400,\ n=336,\ m=20,\ b=120,\ B=500,\ \alpha=0.05$$), even at **zero noise** ($$\sigma = 0$$):
- $$f_2$$'s dominant $$H_1$$ loop has diameter persistence $$p_{\mathrm{diam}} = 7.183$$, so its **radius persistence** is $$p_{\mathrm{rad}} = 7.183 / 2 = \mathbf{3.592}$$.
- Meanwhile, the subsampling confidence radius is $$\hat c_\alpha = 2\bar L^{-1}(0.05) = 2.481$$, so the required persistence threshold is $$2\hat c_\alpha = \mathbf{4.962}$$.
- Because $$3.592 < 4.962$$ (a negative margin of $$-1.37$$ in radius units, or $$-2.74$$ in diameter units), **even raw TopPT at zero noise detects $$f_2$$ in 0/100 seeds** under the theory-faithful convention!
- Comparing raw `ripser` directly to $$r_\alpha$$ without halving the diagram (or doubling $$r_\alpha$$) effectively **halves the certified confidence radius** (from $$2\bar L^{-1}(\alpha)$$ to $$\bar L^{-1}(\alpha)$$ and from $$5\zeta_{m,N}$$ to $$2.5\zeta_{m,N}$$ in radius units), which brings $$f_2$$ above threshold ($$7.183 > 4.962$$) and reproduces all of Table 1 and Appendix Table 3.

**Why the strict verdict is `inconclusive`:**
1. Under the recovered empirical implementation (diameter VR), the Table 1 claim is **verified** across all 30 cells.
2. Under the paper's own written theoretical definition (radius VR, Def. B.2), the Table 1 claim is **falsified** at $$N=400, n=336, b=120$$ ($$f_2$$ raw and robust both drop to `0.000`).
3. Without official author code (`simulation/run_synthetic.py`), we cannot definitively audit whether the authors plugged raw `ripser` into $$R(r_\alpha)$$ by oversight or used an undocumented scaling/filtration choice — hence **inconclusive**. *(Note: asymptotically as $$n, b \to \infty$$, Corollary 6.3 still holds under Radius VR because $$\hat c_\alpha \to 0$$; the failure is a finite-sample failure at Table 1's $$N=400, b=120$$.)*

---

## 5. Complete Experimental Results (4,200 Paired Replicates)

### 5.1 Experimental Configuration Recovered from Appendix A.1
- **Six Table 1 signals on $$[0, 2\pi]$$:**
  - Periodic ($$\Xi = 2\pi/5$$): $$f_1(t) = \frac{3}{2 - \cos(5t)}$$ ($$\widehat L_{\mathrm{int}} = 75.00$$), $$f_2(t) = 5\log(\sin(10t) + 5) + \exp(\cos(5t))$$ ($$\widehat L_{\mathrm{int}} = 140.00$$).
  - Clean topological nulls: $$h_1(t) = (t-\pi)/\pi$$, $$h_2(t) = ((t-\pi)/\pi)^2$$, $$h_3(t) = \{1 + \exp[-5(t-\pi)/\pi]\}^{-1} - 1/2$$, $$h_4(t) = 0.45(t-\pi)/\pi + 0.35\sin(1.7t + 0.2)$$.
- **Parameters:** $$m=20$$ ($$\mathbb{R}^{21}$$), $$\tau = (2\pi/5)/21 = 2\pi/105$$, $$T_{\mathrm{end}} = 2\pi + 20\tau = 50\pi/21$$, $$N=400$$ scalar observations on `np.linspace(0, T_end, 400, endpoint=False)`, yielding **exact** $$n = 336$$ anchors in $$[0, 2\pi)$$ (since $$\frac{2\pi}{50\pi/21} = 0.84$$ and $$0.84 \times 400 = 336$$, with $$s_{335} + 20\tau = s_{399}$$ — zero extrapolation!), $$\delta_N = 0.01870$$, $$b = 120$$, $$B = 500$$ subsamples, $$\alpha = 0.05$$.
- **Seven bounded-error settings (100 seeds each = 700 replicates/signal):** noiseless ($$\sigma = 0$$), $$\mathrm{Unif}[-\sigma, \sigma]$$ for $$\sigma \in \{0.02, 0.05, 0.10\}$$, and truncated Gaussian on $$[-\sigma, \sigma]$$ (parent std $$\sigma/2$$, truncated at $$\pm 2\text{ SD}$$) for $$\sigma \in \{0.02, 0.05, 0.10\}$$.
- **Paired scalar spectral baselines:** Generalized Lomb–Scargle (`astropy.timeseries.LombScargle`, floating mean, Baluev FAP), exact Fisher's $$g$$-test (log-gamma stabilized alternating sum), and permutation max-periodogram ($$R = 200$$ permutations), all run on the identical noisy scalar observations $$Y_0, \dots, Y_{399}$$.
- **Wall-clock compute:** 1,427.2 s (~23.8 min) on 2 CPU cores for all 4,200 exact `ripser(thresh=inf)` replicates, plus 735.3 s for the two 50-seed sensitivity/calibration suites.

### 5.2 Combined Table 1 Matrix (Paper vs. Diameter VR vs. Radius VR)

| Signal | Role | Paper Raw / Rob | **Ours: Raw (Diam VR)** | **Ours: Rob (Diam VR)** | **Ours: Raw (Rad VR, Def. B.2)** | **Ours: Rob (Rad VR, Def. B.2)** | Baselines (GLS / Fisher $$g$$ / Perm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $$f_1$$ | periodic (detection) | `1.000` / `0.699` | **1.000** (700/700) `[0.995, 1.000]` | **0.714** (500/700) `[0.680, 0.747]` | **0.867** (607/700) `[0.840, 0.890]` | **0.143** (100/700) `[0.119, 0.171]` | `1.000` / `1.000` / `1.000` |
| $$f_2$$ | periodic (detection) | `1.000` / `0.457` | **1.000** (700/700) `[0.995, 1.000]` | **0.429** (300/700) `[0.392, 0.466]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | `1.000` / `1.000` / `1.000` |
| $$h_1$$ | clean null (false rej.) | `0.000` / `0.000` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | `1.000` / `1.000` / `1.000` |
| $$h_2$$ | clean null (false rej.) | `0.000` / `0.000` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | `1.000` / `1.000` / `1.000` |
| $$h_3$$ | clean null (false rej.) | `0.000` / `0.000` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | `1.000` / `1.000` / `1.000` |
| $$h_4$$ | clean null (false rej.) | `0.000` / `0.000` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | **0.000** (0/700) `[0.000, 0.005]` | `1.000` / `1.000` / `1.000` |

### 5.3 Per-Noise-Setting Breakdown & Paired-Arm Effects
- **Sharp threshold behavior in robust Diam VR:**
  - $$f_1$$ passes `100/100` at $$\sigma \in \{0, 0.02, 0.05\}$$ (5 settings = `500/700 = 0.714`) and fails `0/100` at $$\sigma = 0.10$$ (where $$2\hat c_\alpha^{\mathrm{err}} \approx 7.14\text{--}7.28 > p_{\mathrm{diam}} \approx 4.92\text{--}5.01$$).
  - $$f_2$$ passes `100/100` at $$\sigma \in \{0, 0.02\}$$ (3 settings = `300/700 = 0.429`) and fails `0/100` at $$\sigma \in \{0.05, 0.10\}$$ (where $$2\hat c_\alpha^{\mathrm{err}} \approx 7.54\text{--}7.57 > p_{\mathrm{diam}} \approx 7.02\text{--}7.06$$).
- **Exact paired-arm McNemar tests (retaining seed-level pairing):**
  - Interpolation-error inflation (`Raw(Diam) - Rob(Diam)`): $$\Delta = +0.2857$$ on $$f_1$$ ($$n_{10}=200, n_{01}=0, p = 1.25 \times 10^{-60}$$); $$\Delta = +0.5714$$ on $$f_2$$ ($$n_{10}=400, n_{01}=0, p = 7.75 \times 10^{-121}$$).
  - VR convention shift (`Raw(Diam) - Raw(Rad)`): $$\Delta = +0.1329$$ on $$f_1$$ ($$n_{10}=93, n_{01}=0, p = 2.02 \times 10^{-28}$$); $$\Delta = +1.0000$$ on $$f_2$$ ($$n_{10}=700, n_{01}=0, p = 3.80 \times 10^{-211}$$).
  - Clean-null gap (`GLS - Raw(Diam)`): $$\Delta = +1.0000$$ on each of $$h_1\text{--}h_4$$ ($$n_{10}=700, n_{01}=0, p = 3.80 \times 10^{-211}$$).
- **Why scalar baselines reject $$h_1\text{--}h_4$$ at 100%:** Even at the highest noise level ($$\sigma = 0.10$$), the deterministic low-frequency trend/arch concentrates huge variance into the lowest Fourier bins ($$g \in [0.55, 0.91]$$), giving GLS and Fisher $$g$$ $$p$$-values $$< 10^{-60}$$ and permutation $$p = 0.005 \le 0.05$$ in every single replicate.

---

## 6. Critical Caveats, Ablations & Hidden Sensitivities

Every one of these caveats came directly out of our experimental diagnostics and should be understood before relying on TopPT in practice:

### Caveat 1: Grid-Period Aliasing (`endpoint=True` vs. `endpoint=False`)
Both `np.linspace(0, T_end, 400, endpoint=False)` and `np.linspace(0, T_end, 400, endpoint=True)` produce **exact** $$N = 400$$ and $$n = 336$$ anchors, yet behave dramatically differently!
- With `endpoint=False` ($$\Delta = T_{\mathrm{end}}/400$$): $$\Xi / \Delta = 67.200$$ grid steps per period. The fractional offset $$0.2$$ evenly interleaves all 5 periods at phases $$0.0, 0.2, 0.4, 0.6, 0.8$$ around the loop.
- With `endpoint=True` ($$\Delta = T_{\mathrm{end}}/399$$): $$\Xi / \Delta = 67.032$$ — **almost an exact integer!** All 5 periods bunch into 67 tight 5-point clumps separated by large empty gaps (`NN1..5 <= 0.093`, `NN6 = 0.678` on $$f_2$$!). When a size-120 subsample happens to miss two adjacent clumps, $$d_H$$ jumps discontinuously from `0.82` to `1.40` right at the 95th percentile!
- **Measured impact (50-seed ablation):** Even under Diameter VR, switching to `endpoint=True` causes $$f_2$$ robust detection to plunge from **`0.429`** to **`0.194`** (`68/350`, 95% CI `[0.156, 0.239]`), while $$f_1$$ robust remains `0.709` (`248/350`).

### Caveat 2: Random (i.i.d. Uniform) Timestamps Break the Robust Bound
Section 3's theory assumes i.i.d. timestamps $$t_1, \dots, t_n \sim Q$$, yet the Table 1 experiment *must* have used a regular scalar grid:
- For $$N = 400$$ i.i.d. uniform timestamps on $$[0, 7.48]$$, the expected maximum gap is $$\delta_N \approx \frac{7.48 \ln 400}{400} \approx 0.146$$ (nearly $$8\times$$ larger than the regular grid's `0.0187`).
- Because interpolation error scales as $$\delta_N^2$$ ($$64\times$$ larger!), $$2\hat c_\alpha^{\mathrm{err}}$$ explodes to `11.78` for $$f_1$$ and `22.86` for $$f_2$$ **even at $$\sigma = 0$$**, yielding **`0.000` robust detection** for both periodic signals!

### Caveat 3: Conservatism of $$5\zeta_{m,N}$$ and Non-Certified $$\widehat L_{\mathrm{int}}$$
- The robust term $$5\zeta_{m,N} = 5\sqrt{m+1}(\sigma_N + \widehat L_{\mathrm{int}}\delta_N^2/8)$$ grows as $$\sqrt{m+1}$$ with embedding dimension and multiplies $$\sigma_N$$ by $$5\sqrt{21} \approx 22.9$$ (so $$2\cdot 5\zeta_{m,N} \approx 4.58$$ at $$\sigma = 0.10$$). That is why robust TopPT loses all power at $$\sigma = 0.10$$ on $$f_1$$ and at $$\sigma \ge 0.05$$ on $$f_2$$.
- In addition, Appendix A.1 notes that the simulation uses a **dense-grid numerical estimate** $$\widehat L_{\mathrm{int}}$$ of $$\sup |f''|$$ rather than a separately certified analytic bound — and on real data (Table 2, PhysioNet Fantasia/BIDMC), neither $$\sigma_N$$ nor $$L_{\mathrm{int}}$$ is known, so only **raw TopPT** is usable.

### Caveat 4: Out-of-Table Stress Signals (Appendix Table 3: $$g_1, g_2$$)
We ran a 50-seed calibration check on the two nonstationary oscillatory stress cases — phase drift $$g_1(t) = \sin(5t + 0.18t^2)$$ and amplitude modulation $$g_2(t) = (1 + 0.18\cos(0.5t) + 0.08t)\sin(5t)$$ — keeping them **strictly separate** from Table 1's clean null rates:
- **Under Diameter VR (`ep_false`):** $$g_1$$ gives Raw `0.737` / Robust `0.129` (paper Table 3: `0.791` / `0.137`); $$g_2$$ gives Raw `1.000` / Robust `0.714` (paper Table 3: `1.000` / `0.714`).
- **Under Radius VR:** $$g_1$$ collapses to `0.000` / `0.000`, and $$g_2$$ robust collapses to `0.143`.
- **Two takeaways:** (1) This independently authenticates that the paper's code ran diameter-indexed VR without halving `ripser` output. (2) TopPT detects *geometric loopiness*, not strict constant-period stationarity — near-periodic signals with drifting phase or amplitude still form large loops and trigger rejection, which is why the paper places them outside $$H_0$$.

### Caveat 5: Known-Period Oracle vs. Adaptive Period Search
- Table 1 uses the **oracle known-period delay** $$\tau = (2\pi/5)/(m+1)$$. On real data (Table 2), candidate periods are estimated from autocorrelation/Welch peaks on the *same* data being tested, and the paper uses $$b = 0.99n$$ (outside Theorem 5.1's asymptotic regime $$b = o(n/\log n)$$) with a post-hoc Bonferroni correction over realized candidates.

### Caveat 6: What Remains Unverified
1. **Minor residual gaps in Diameter VR robust rates:** Our `ep_false` run produced exact step fractions (`5/7 = 0.714` for $$f_1$$, `3/7 = 0.429` for $$f_2$$), whereas the paper reported `0.699` ($$\approx 489/700$$) and `0.457` ($$\approx 320/700$$), and `0.791` vs our `0.737` on $$g_1$$ raw. Without `simulation/run_synthetic.py`, the exact source of those ~1.5–5% boundary differences (e.g., truncated-Gaussian parent variance, exact timestamp/interpolation tie-breaking, or subsampling quantile interpolation) remains unverified.
2. **Real-data experiment (Table 2):** PhysioNet Fantasia and BIDMC respiratory waveform experiments were outside our Table 1 reproduction scope and were not re-executed.
3. **Theory vs. Čech surrogate:** All formal theorems in Sections 4–6 are proved for **distance / Čech** persistence, whereas all experiments substitute **Vietoris–Rips** persistence (introducing up to a $$\sqrt{2D/(D+1)} \approx \sqrt{2}$$ geometric interleaving factor in addition to the $$2\times$$ diameter-vs-radius indexing mismatch).

---

## 7. Quick-Reference Cheat Sheet

| Symbol / Term | Meaning | Table 1 Value / Formula |
| :--- | :--- | :--- |
| $$SW_{m,\tau} f(t)$$ | Sliding-window delay vector in $$\mathbb{R}^{m+1}$$ | $$m=20$$ ($$\mathbb{R}^{21}$$), $$\tau = \frac{2\pi/5}{21}$$ |
| $$N,\ n,\ b,\ B,\ \alpha$$ | Scalar samples, delay anchors, subsample size, MC draws, level | $$400,\ 336,\ 120,\ 500,\ 0.05$$ |
| $$d_H(S_n, S_b)$$ | Subsample Hausdorff distance | $$\max_{x \in S_n} \min_{y \in S_b} \|x - y\|_2$$ |
| $$\hat c_\alpha$$ | Raw TopPT confidence radius | $$2 \bar L_{m,\tau}^{-1}(\alpha)$$ ($$2 \times$$ 95th pct of $$d_H$$) |
| $$\eta_N,\ \zeta_{m,N}$$ | Scalar and $$\mathbb{R}^{m+1}$$ linear-interpolation error bounds | $$\sigma_N + \widehat L_{\mathrm{int}}\delta_N^2/8$$, $$\sqrt{m+1}\,\eta_N$$ |
| $$\hat c_\alpha^{\mathrm{err}}$$ | Robust TopPT confidence radius | $$\hat c_\alpha + 5\zeta_{m,N}$$ |
| $$R(r_\alpha)$$ | TopPT rejection wedge in persistence diagram | $$\{(b, d) : b \le r_\alpha,\ d - b > 2 r_\alpha\}$$ |
| **Root cause of `inconclusive`** | `ripser` uses diameter ($$2\times$$) while Def. B.2 & Thms 5.1–6.2 use radius ($$1\times$$) | Diam VR matches Table 1 (`30/30`); Rad VR collapses $$f_2$$ to `0.000` |
