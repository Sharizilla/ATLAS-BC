# ATLAS-BC: Formal Theoretical Foundations and Complete Proofs

> **Paper Title**: *Adjoint Transport via Locally Regularized Atlas for Streaming Backward-Compatible Image Retrieval* (`ATLAS-BC`)
> **1:1 Code Alignment**: Every symbol, operator, ridge scaling, and bound below matches `core/atlas_transport.py` (`HierarchicalNonRigidAtlas`, `full_polar_conditioned`, `newton_schulz_polar`) and is numerically checked by `scripts/verify_theorems.py`.

---

## Preliminaries and Notation

Let $`\mathbb{S}^{d-1} = \{u \in \mathbb{R}^d : \|u\|_2 = 1\}`$ ($`d \ge 2`$) denote the unit hypersphere. Let $`\phi_0: \mathcal{X} \to \mathbb{S}^{d-1}`$ be the frozen legacy encoder that generated a stored index $`G_0 = \{g_j^{(0)}\}_{j=1}^{N_G} \subset \mathbb{S}^{d-1}`$, and let $`\phi_t: \mathcal{X} \to \mathbb{S}^{d-1}`$ be the online-adapting encoder at streaming step $`t`$. At each step, dual-state switching yields strictly paired embeddings $`\{(z_i^{(0)}, z_i^{(t)})\}_{i=1}^B \subset \mathbb{S}^{d-1} \times \mathbb{S}^{d-1}`$ from the identical batch.

Let $`\Pi_{\mathbb{S}^{d-1}}(x) = x / \|x\|_2`$ denote radial projection onto $`\mathbb{S}^{d-1}`$ for $`x \neq 0`$, $`\|\cdot\|_2`$ the Euclidean vector norm or matrix spectral norm, and $`\|\cdot\|_F`$ the Frobenius norm. For any matrix $`W \in \mathbb{R}^{d\times d}`$ with SVD $`W = U_{\mathrm{svd}} \Sigma V_{\mathrm{svd}}^\top`$, its **Full Polar Decomposition** is

```math
W = U P, \qquad U = U_{\mathrm{svd}} V_{\mathrm{svd}}^\top \in O(d), \qquad P = V_{\mathrm{svd}} \Sigma V_{\mathrm{svd}}^\top \succeq 0.
```

In **ATLAS-BC**:

**1. Stage 1 (Residual Ridge + Conditioned Full Polar Anchor).**
With debiased EMA statistics $`\hat{C}_{t0}, \hat{G}_{00}, \hat{G}_{tt}`$ and $`\rho_g = \lambda_g / d > 0`$:

```math
W_{\mathrm{raw}}^{(0\to t)} = I_d + \Big((\hat{G}_{00} + \rho_g I_d)^{-1}(\hat{C}_{t0}^\top - \hat{G}_{00})\Big)^\top, \qquad W_{\mathrm{raw}}^{(t\to 0)} = I_d + \Big((\hat{G}_{tt} + \rho_g I_d)^{-1}(\hat{C}_{t0} - \hat{G}_{tt})\Big)^\top.
```

Given exponent $`\gamma \in [0, 1]`$ and spectral condition cap $`\kappa_{\max} \ge 1`$, the conditioned full polar factor is

```math
W_{\mathrm{glob}}^{(0\to t)} = U_{\mathrm{glob}}\, P_{\mathrm{glob}}^{(\gamma, \kappa_{\max})}, \qquad P_{\mathrm{glob}}^{(\gamma, \kappa_{\max})} = V_{\mathrm{svd}}\,\mathrm{diag}(\hat{s})\,V_{\mathrm{svd}}^\top,
```

where $`s_{i,\varepsilon} = \max(s_i, \varepsilon)`$ ($`\varepsilon = 10^{-8}`$), $`s_{\mathrm{med}} = \mathrm{med}(s_\varepsilon^\gamma)`$, $`\tilde{s}_i = \mathrm{clip}\!\big(s_{i,\varepsilon}^{\gamma},\, s_{\mathrm{med}}/\sqrt{\kappa_{\max}},\, s_{\mathrm{med}}\sqrt{\kappa_{\max}}\big)`$, and $`\hat{s}_i = \tilde{s}_i / \max(\mathrm{med}(\tilde{s}), \varepsilon)`$, ensuring $`\kappa(P_{\mathrm{glob}}^{(\gamma,\kappa_{\max})}) = \hat{s}_{\max}/\hat{s}_{\min} \le \kappa_{\max}`$. In `full_polar_conditioned`, homogeneous pre-scaling (`raw_amax > 1e6` or `0 < raw_amax < 1e-4`) prevents FP32 SVD singular-value overflow and subnormal collapse, $`\|W_{\mathrm{raw}} - I_d\|_F < 10^{-7}`$ or non-finite/zero inputs return exact `(I_d, I_d, I_d, 1.0)`, and $`\gamma \le 0`$ or $`\kappa_{\max} \le 1 + 10^{-6}`$ reduces strictly to rigid `(U_{\mathrm{pol}}, U_{\mathrm{pol}}, I_d, 1.0)`. Input normalization `_l2_normalize` (`@torch.jit.script`) masks non-finite rows to zero and pre-scales extreme magnitudes (`amax > 1e15` or `0 < amax < 1e-4`) in input floating precision before casting to FP32 so finite vectors across FP32 $`[10^{-44}, 3.4\times 10^{38}]`$ and FP64 $`[10^{-300}, 10^{300}]`$ project cleanly onto $`\mathbb{S}^{d-1}`$, while `spherical_kmeans_pp` filters non-finite/zero warm-up rows with a deterministic unit-sphere fallback.

**2. Stage 2 (Frozen-Space Smooth Local Polar Atlas).**
With fixed unit anchors $`\{c_m\}_{m=1}^M \subset \mathbb{S}^{d-1}`$ initialized in $`\phi_0`$, define uncentered von Mises-Fisher (vMF) weights $`w_m(u) = \mathrm{softmax}_m(\tau c_m^\top u)`$ and cone-centered weights $`w_m^{\mathrm{cc}}(u) := w_m(\hat{u})`$ where $`\hat{u} = \Pi_{\mathbb{S}^{d-1}}(u - \mu_{\mathrm{cone}})`$ (`center_cone = true`), $`\mu_{\mathrm{cone}} = \Pi_{\mathbb{B}_{0.99}}(\bar{g}_0)`$ is computed once from static frozen gallery/warm-up features $`G_0`$ ($`\|\mu_{\mathrm{cone}}\|_2 \le 0.99`$), and $`\tau > 0`$. In the globally de-stretched residual frame $`\tilde{u}_{s,i}^{(0\to s)} = \Pi_{\mathbb{S}^{d-1}}(W_{\mathrm{glob}}^{(0\to s)} z_{s,i}^{(0)})`$, accumulate bias-corrected soft-weighted residual cross-covariances $`\hat{M}_m^{(0\to t)} := M_m^{(0\to t)} / b_t`$ ($`b_t = 1 - \beta^t`$) and solve

```math
Q_m^{(0\to t)} = \mathrm{Polar}\!\Big(\hat{M}_m^{(0\to t)} + \big(\rho_l + \rho_{\mathrm{rel}}\,\hat{\sigma}_{\max}(\hat{M}_m^{(0\to t)})\big) I_d\Big) \in O(d),
```

with $`\rho_l = \lambda_l / (M d) > 0`$ and relative spectral stabilizer $`\rho_{\mathrm{rel}} = 2\times 10^{-3}`$ (with a `1.02` upper-bound multiplier atop a 5-probe heuristic scale-normalized power-iteration initializer). `newton_schulz_polar` decouples true-zero detection (`raw_amax == 0` and `ridge <= 0`) from `scale` normalization so both extreme large inputs ($`10^{38} I_d`$) and valid tiny scales ($`10^{-38} R, 10^{-20} M`$) preserve exact scale-normalized polar recovery, and enforces a joint Cholesky PSD and Frobenius orthogonality guard triggering batched-SVD fallback whenever non-convergence $`\|Y^\top Y - I_d\|_F > 10^{-5}`$ or a Cholesky non-PSD failure on $`\frac{1}{2}(Y^\top X_s + X_s^\top Y) + 10^{-4} I_d`$ occurs (allowing up to $`10^{-4}`$ FP32 numerical rounding slack on the `scale`-normalized matrix $`X_s`$ while catching genuine $`-1`$-eigenvalue reflections).

In `HierarchicalNonRigidAtlas.update()`, a cumulative vector-norm zero-drift short-circuit ($`\max_i \|u_i^{(t)} - u_i^{(0)}\|_2 < 10^{-7}`$ across all observed unit-normalized pairs) enforces exact floating-point identity $`W_{\mathrm{glob}} = I_d, Q_m = I_d`$ when $`\phi_t = \phi_0`$ without suffering $`O(1/d)`$ covariance-entry dilution in high dimensions ($`d \ge 512`$); once any batch exhibits non-zero drift ($`\ge 10^{-7}`$), subsequent recovery toward $`\phi_0`$ decays smoothly back toward $`I_d`$ at the EMA rate $`\beta^{t-s}`$. Meanwhile, `rel_ridge = 2e-3` keeps 20-step Newton-Schulz embedding mappings accurate within `<5e-6` on small-residual symmetric PSD updates and vanishes identically when $`\hat{M}_m = 0`$. On scale-extreme ($`10^{38} I_d`$, $`10^{-38} R`$), non-finite, ill-conditioned symmetric PSD, or general non-symmetric rank-1 batches ($`B=1, \eta \neq 0`$), true-magnitude pre-scaling plus the joint $`10^{-5}`$ Frobenius orthogonality and Cholesky PSD guard maintains FP32 orthogonal primitives within $`\|Q_m^\top Q_m - I_d\|_F < 10^{-5}`$ ($`<10^{-4}`$ end-to-end across long streams, with two-step Newton-Schulz orthogonal polish in `full_polar_conditioned`).

**3. Deployment Operators.**
- **Forward (`0 -> t`)**: $`\mathcal{T}_{0\to t}(g_0) = \Pi_{\mathbb{S}^{d-1}}\!\big(\sum_{m=1}^M w_m^{\mathrm{cc}}(g_0) Q_m^{(0\to t)} \Pi_{\mathbb{S}^{d-1}}(W_{\mathrm{glob}}^{(0\to t)} g_0)\big)`$.
- **Adjoint Query Transport (`adj t -> 0`, zero re-indexing of $`G_0`$):**

```math
q_{\mathrm{adj}}(z_t) = \Pi_{\mathbb{S}^{d-1}}\!\left(\big(W_{\mathrm{glob}}^{(0\to t)}\big)^\top \sum_{m=1}^M w_m^{\mathrm{cc}}(\tilde{z}_t)\big(Q_m^{(0\to t)}\big)^\top z_t\right), \qquad \tilde{z}_t = \Pi_{\mathbb{S}^{d-1}}\!\big(W_{\mathrm{glob}}^{(t\to 0)} z_t\big).
```

*Boundary on Stage 2 Adjoint ($`M > 1`$):* Theorem 1(b)--(c) applies strictly to Stage 1 ($`M=1`$). In Stage 2 ($`M > 1`$), the convex adjoint blend $`\bar{Q}_{\mathrm{loc}}(z_t) = \sum_m w_m^{\mathrm{cc}}(\tilde{z}_t) \big(Q_m^{(0\to t)}\big)^\top`$ obeys $`\|\bar{Q}_{\mathrm{loc}}(z_t)\|_2 \le 1`$, but routing weights $`w_m^{\mathrm{cc}}(\tilde{z}_t)`$ can differ slightly from $`w_m^{\mathrm{cc}}(g_0)`$ and worst-case chart spectral deviation $`\delta_Q = \max_m \|Q_m - I_d\|_2`$ can reach $`\ge 1`$ under strong drift (e.g., $`\delta_Q = 1.031`$ on DomainNet despite low per-dimension RMS deviation $`0.138`$). Thus Stage 2 does not inherit a universal worst-case ratio cap $`\kappa_{\max}/(1-\delta_Q)`$, acting instead as a low-RMS local rotational refinement atop Stage 1.

- **Canonical Pullback (`t -> 0`, cross-modal frozen text bank $`T_0`$ & multi-version stream):**

```math
\mathcal{T}_{t\to 0}(z_t) = \Pi_{\mathbb{S}^{d-1}}\!\left(\sum_{m=1}^M w_m^{\mathrm{cc}}(\tilde{z}_t) Q_m^{(t\to 0)} \tilde{z}_t\right).
```

---

## Proposition 1 (Exact $`\eta=0`$ Identity, Rigid Reduction, and $`O(1)`$ Horizon Stability)

**Statement.**

**1. *(Exact Static Identity)*** Whenever $`\phi_t = \phi_0`$ (i.e., $`z_i^{(t)} = z_i^{(0)}`$ for all streamed samples, even for rank-1 single-sample batches $`B=1`$), all three ATLAS-BC operators satisfy

```math
\mathcal{T}_{0\to t}(u) = \mathcal{T}_{t\to 0}(u) = q_{\mathrm{adj}}(u) = u \qquad \forall u \in \mathbb{S}^{d-1}.
```

**2. *(Exact Rigid Reduction)*** When $`\gamma = 0`$ (or $`\kappa_{\max} = 1`$) and $`M = 1`$, $`P_{\mathrm{glob}} = I_d`$ and the composed forward operator reduces strictly to a single global orthogonal rotation $`R_{\mathrm{eff}} = Q_1^{(0\to t)} U_{\mathrm{glob}} \in O(d)`$, whose adjoint coincides with its exact orthogonal inverse: $`q_{\mathrm{adj}}(z_t) = R_{\mathrm{eff}}^\top z_t = R_{\mathrm{eff}}^{-1} z_t`$.

**3. *(Horizon-Independent $`O(1)`$ Variance & Non-Stationary Trade-Off)*** Because every Stage-1 paired statistic $`(\hat{C}_{t0}, \hat{G}_{00}, \hat{G}_{tt})`$ is estimated directly in a single hop between $`\phi_0`$ and $`\phi_t`$ without chained matrix products, under stationary independent batches the effective sample window $`N_{\mathrm{eff}}(t) = B / \sum_{s=1}^t \alpha_{t,s}^2`$ increases monotonically to $`N_{\mathrm{eff}} = \frac{1+\beta}{1-\beta}B`$, uniformly bounding Stage-1 moment estimator variance by $`O(1/N_{\mathrm{eff}}(t)) = O(1)`$ (and, because $`\mathrm{med}(\cdot)`$ and $`\mathrm{clip}(\cdot)`$ are globally $`1`$-Lipschitz piecewise-smooth maps on ordered singular values, Stage-1 anchor variance away from polar cut loci where $`\sigma_{\min}(W_{\mathrm{raw}}) > 0`$ and singular-value ties/clamping thresholds) independently of horizon $`T`$. For Stage 2, during continuous non-stationary TTA ($`\eta > 0`$), historical summands mix evolving global anchor frames $`\tilde{u}_{s,i}^{(0\to s)}`$; nevertheless, unit-normalized inputs and $`\tilde{\rho}_l > 0`$ keep $`\|\hat{M}_m\|_F \le 1`$ uniformly $`O(1)`$ regardless of $`T`$ and recover $`O(1/N_{\mathrm{eff}})`$ asymptotic variance (away from cut loci with $`\mu_m > 0`$) once $`W_{\mathrm{glob}}^{(0\to s)}`$ stabilizes, while $`\beta`$ governs the standard variance vs. tracking-lag bias trade-off.

**Proof.**

1. When $`z_i^{(t)} = z_i^{(0)}`$ for every $`i`$, we have $`\hat{C}_{t0} = \hat{G}_{00} = \hat{G}_{tt} \succeq 0`$. Since $`\rho_g > 0`$, $`\hat{G}_{00} + \rho_g I_d \succ 0`$ is strictly positive definite and invertible, and $`\hat{C}_{t0}^\top - \hat{G}_{00} = 0`$, giving $`W_{\mathrm{raw}}^{(0\to t)} = W_{\mathrm{raw}}^{(t\to 0)} = I_d`$ regardless of $`\mathrm{rank}(\hat{G}_{00})`$. Its singular values are identically $`s_i = 1`$, so $`U_{\mathrm{glob}} = P_{\mathrm{glob}}^{(\gamma,\kappa_{\max})} = I_d`$. Consequently $`\tilde{u}_{s,i}^{(0\to s)} = z_{s,i}^{(0)}`$, hence $`\hat{M}_m^{(0\to t)} = \sum_{s=1}^t \alpha_{t,s} \frac{1}{B}\sum_{i=1}^B w_m^{\mathrm{cc}}(z_{s,i}^{(0)}) z_{s,i}^{(0)}(z_{s,i}^{(0)})^\top \succeq 0`$ is symmetric positive semidefinite. Adding $`\tilde{\rho}_l I_d = (\rho_l + \rho_{\mathrm{rel}}\hat{\sigma}_{\max}(\hat{M}_m^{(0\to t)})) I_d \succ 0`$ renders $`A_m = \hat{M}_m^{(0\to t)} + \tilde{\rho}_l I_d`$ strictly symmetric positive definite; its unique orthogonal polar factor is $`\mathrm{Polar}(A_m) = A_m (A_m^\top A_m)^{-1/2} = A_m A_m^{-1} = I_d`$. The same holds for $`Q_m^{(t\to 0)} = I_d`$. Since $`\sum_m w_m^{\mathrm{cc}}(u) = 1`$, all three maps evaluate to $`\Pi_{\mathbb{S}^{d-1}}(u) = u`$.
2. Setting $`\gamma = 0`$ (or $`\kappa_{\max} = 1`$) yields $`\hat{s}_i = 1`$ for all $`i`$, hence $`P_{\mathrm{glob}} = I_d`$ and $`W_{\mathrm{glob}} = U_{\mathrm{glob}} \in O(d)`$. With $`M=1`$, $`w_1^{\mathrm{cc}} \equiv 1`$ and $`Q_1^{(0\to t)} \in O(d)`$, so $`R_{\mathrm{eff}} = Q_1^{(0\to t)} U_{\mathrm{glob}} \in O(d)`$ is orthogonal and $`q_{\mathrm{adj}}(z_t) = U_{\mathrm{glob}}^\top (Q_1^{(0\to t)})^\top z_t = R_{\mathrm{eff}}^\top z_t = R_{\mathrm{eff}}^{-1} z_t`$.
3. At any step $`t`$, the EMA weights $`\alpha_{t,s} = \frac{(1-\beta)\beta^{t-s}}{1-\beta^t}`$ sum to $`1`$ and satisfy $`\sum_{s=1}^t \alpha_{t,s}^2 = \frac{1-\beta}{1+\beta}\frac{1+\beta^t}{1-\beta^t} \le 1`$, so $`N_{\mathrm{eff}}(t) = B / \sum_{s=1}^t \alpha_{t,s}^2`$ rises monotonically to $`\frac{1+\beta}{1-\beta}B`$. For Stage 1, each summand uses independent paired batches, directly bounding moment variance by $`O(1/N_{\mathrm{eff}}(t)) = O(1)`$; for Stage 2, since Stage-1 anchor variance vanishes to the stationary $`O(1/N_{\mathrm{eff}})`$ floor and unit-normalized vectors $`\tilde{u}_{s,i}`$ remain uniformly bounded in $`\mathbb{S}^{d-1}`$, the Stage-2 covariance and polar factors (away from polar cut loci under $`\rho_g, \tilde{\rho}_l > 0`$) likewise remain bounded by $`O(1)`$ independently of $`T`$, while non-stationary shifts with bounded per-step drift $`\|W_s^* - W_{s-1}^*\|_F \le \delta_{\mathrm{step}}`$ incur a closed-form EMA tracking-lag bias bounded by $`\sum_{s=1}^t \alpha_{t,s}(t-s)\delta_{\mathrm{step}} \le \frac{\beta}{1-\beta}\delta_{\mathrm{step}}`$. $`\blacksquare`$

---

## Theorem 1 (The Inverse Pullback Paradox, Non-Isometric Cone Distortion, and Metric-Preserving Adjoint Duality)

Let a non-isometric forward upgrade from legacy encoder $`\phi_0`$ to an improved adapted encoder $`\phi_t`$ be modeled locally or globally by an invertible linear map $`W \in GL(d)`$ with Full Polar Decomposition $`W = U P`$ ($`U \in O(d), P \succ 0`$, singular values $`0 < s_{\min} \le s_i \le s_{\max}`$, condition number $`\kappa(P) = s_{\max}/s_{\min}`$), so that $`z_t = \Pi_{\mathbb{S}^{d-1}}(W z_0)`$ for every input with legacy representation $`z_0 \in \mathbb{S}^{d-1}`$.

**Statement.**

**(a) The Inverse Pullback Paradox (Why `Drift-Adapter` / `QDC` Erase TTA Gains).**
Suppose an inverse pullback adapter recovers $`W^{-1} = P^{-1} U^\top`$ and maps the adapted query $`z_t`$ back into $`\phi_0`$ via $`q_{\mathrm{inv}} = \Pi_{\mathbb{S}^{d-1}}(W^{-1} z_t)`$. Then for every legacy gallery item $`g_0 \in G_0`$:

```math
q_{\mathrm{inv}} = z_0, \qquad \langle q_{\mathrm{inv}},\, g_0 \rangle = \langle z_0,\, g_0 \rangle.
```

Thus, under this invertible linear non-isometric model, recovering $`W^{-1}`$ collapses $`\phi_t \to \phi_0`$ and erases $`\phi_t`$'s linear metric gain back to $`\phi_0`$'s rankings. *(Scope note: this linear model isolates invertible metric stretching. When an online inverse adapter fails to recover $`W^{-1}`$ cleanly, for example under gradient optimization lag or cross-modal nonlinear denoising toward clean prototypes, both `Drift-MLP` and canonical pullback $`\mathcal{T}_{t\to 0}`$ can diverge from exact Source accuracy, explaining why $`\mathcal{T}_{t\to 0}`$ outperforms Source on cross-modal I2T and corrupted I2I while `Drift-MLP` and `QDC` degrade strongly under constructive adaptation.)*

**(b) Exact Metric-Preserving Adjoint Duality & Orthogonal Degeneracy.**
Define the Adjoint Query $`q_{\mathrm{adj}} = \Pi_{\mathbb{S}^{d-1}}(W^\top z_t) = \Pi_{\mathbb{S}^{d-1}}(P U^\top z_t)`$ acting against the unmodified frozen legacy index $`G_0`$. Then:

* *(Exact Metric Transfer)* For every $`g_0 \in G_0`$,

```math
\langle W^\top z_t,\, g_0 \rangle \;=\; \langle z_t,\, W g_0 \rangle \;=\; \frac{z_0^\top P^2 g_0}{\|P z_0\|_2},
```

which preserves the adapted bilinear form $`z_0^\top P^2 g_0`$ of $`\phi_t`$ up to a query-constant scale $`\|W^\top z_t\|_2^{-1}`$ and the per-gallery norm factor $`\|P g_0\|_2`$ tightly bounded in Part (c), without modifying a single vector in $`G_0`$.

* *(Orthogonal Blindness & Cone-Expansion Floor)* For any purely orthogonal map $`R \in O(d)`$ ($`P = I_d`$), inverse and adjoint degenerate identically ($`R^{-1} \equiv R^\top`$) and $`\langle R^\top z_t, R^\top z_t' \rangle \equiv \langle z_t, z_t' \rangle`$. While preserving internal cosine geometry of $`\phi_t`$, any rigid $`R \in O(d)`$ cannot fit non-isometric stretching $`P \neq I_d`$; whenever TTA alters pairwise cosine geometry by $`\Delta_{\mathrm{cone}} = \big|\mathbb{E}\langle z_t, z_t'\rangle - \mathbb{E}\langle z_0, z_0'\rangle\big| > 0`$ (e.g., narrow-cone expansion under uniformity/entropy TTA), every $`R \in O(d)`$ satisfies

```math
\mathbb{E}\!\Big[\big|\langle R^\top z_t, R^\top z_t'\rangle - \langle z_0, z_0'\rangle\big|\Big] \;\ge\; \Delta_{\mathrm{cone}},
```

breaking the preserved-dot-product premise of global Procrustes bounds (Maystre et al., ICLR 2026).

**(c) Gallery-Norm Warp Bound Explaining Spectral Conditioning ($`\gamma, \kappa_{\max}`$).**
Suppose Stage-1 spectral conditioning $`P = P_{\mathrm{glob}}^{(\gamma, \kappa_{\max})}`$ enforces $`\kappa(P) \le \kappa_{\max}`$. Let $`s_{\mathrm{fwd}}(g_0) = \langle z_t, \Pi_{\mathbb{S}^{d-1}}(W g_0) \rangle = \frac{\langle z_t, W g_0\rangle}{\|P g_0\|_2}`$ be the exact forward (`0 -> t`) cosine score and let $`s_{\mathrm{adj}}(g_0) = \langle q_{\mathrm{adj}}, g_0\rangle = \frac{\langle z_t, W g_0\rangle}{\|W^\top z_t\|_2}`$ be the zero-reindexing adjoint cosine score on unmodified $`G_0`$. After optimal scalar rescaling $`\alpha^* = \frac{2\|W^\top z_t\|_2}{s_{\max}+s_{\min}}`$, the score distortion is tightly bounded globally (with no division-by-zero singularity at $`s_{\mathrm{fwd}}(g_0)=0`$) by

```math
\big|\alpha^* s_{\mathrm{adj}}(g_0) - s_{\mathrm{fwd}}(g_0)\big| \;\le\; \frac{\kappa(P) - 1}{\kappa(P) + 1}\,\big|s_{\mathrm{fwd}}(g_0)\big| \;\le\; \frac{\kappa_{\max} - 1}{\kappa_{\max} + 1}\,\big|s_{\mathrm{fwd}}(g_0)\big| \qquad \forall g_0 \in \mathbb{S}^{d-1},
```

where the first equality is attained whenever $`s_{\mathrm{fwd}}(g_0) \neq 0`$ and $`g_0`$ aligns with the extreme eigenvectors of $`P`$, and the second equality holds additionally when the spectral cap saturates ($`\kappa(P) = \kappa_{\max}`$). As an immediate positive-score corollary, for any two gallery items $`g_1, g_2 \in G_0`$ with $`s_{\mathrm{fwd}}(g_1), s_{\mathrm{fwd}}(g_2) > 0`$, the global norm-ratio interval $`\|P g_0\|_2 \in [\sigma_{\min}(P), \sigma_{\max}(P)]`$ yields the pairwise ratio bound

```math
\frac{1}{\kappa(P)}\,\frac{s_{\mathrm{fwd}}(g_1)}{s_{\mathrm{fwd}}(g_2)} \;\le\; \frac{s_{\mathrm{adj}}(g_1)}{s_{\mathrm{adj}}(g_2)} \;\le\; \kappa(P)\,\frac{s_{\mathrm{fwd}}(g_1)}{s_{\mathrm{fwd}}(g_2)}.
```
In particular, **spectral power-clamping $`P^{(\gamma, \kappa_{\max})}`$** creates a smooth continuum between rigid orthogonal ($`\gamma=0, \kappa_{\max}=1`$, zero warp but zero metric gain) and unclamped affine ($`\gamma=1, \kappa_{\max}=\infty`$, full metric gain but unbounded gallery-norm warp), explaining why intermediate conditioning ($`\gamma=0.65, \kappa_{\max}=3.0`$) strictly outperforms both extremes on real retrieval benchmarks. *(Note: Eq. (14) bounds Stage-1 adjoint alignment relative to the Stage-1 forward linear transport $`\Pi_{\mathbb{S}^{d-1}}(W_{\mathrm{glob}} g_0)`$; any remaining gap between $`\Pi_{\mathbb{S}^{d-1}}(W_{\mathrm{glob}} g_0)`$ and the full re-encoded Oracle $`\phi_t(x_j)`$ reflects nonlinear encoder residual beyond a single linear map, which motivates Stage 2.)*

**Proof.**

- **Part (a)**: Since $`z_t = W z_0 / \|W z_0\|_2`$, applying $`W^{-1}`$ yields $`W^{-1} z_t = z_0 / \|W z_0\|_2`$. Because $`\|W z_0\|_2 > 0`$ is a positive scalar and $`\|z_0\|_2 = 1`$, radial normalization gives $`q_{\mathrm{inv}} = \Pi_{\mathbb{S}^{d-1}}(z_0 / \|W z_0\|_2) = z_0`$. Hence $`\langle q_{\mathrm{inv}}, g_0 \rangle = \langle z_0, g_0 \rangle`$ for all $`g_0 \in G_0`$, restoring the unadapted ranking of $`\phi_0`$ identically.
- **Part (b)**: By definition of the Euclidean adjoint, $`\langle W^\top z_t, g_0 \rangle = \langle z_t, W g_0 \rangle`$. Substituting $`z_t = W z_0 / \|W z_0\|_2`$ and $`W^\top W = P^\top U^\top U P = P^2`$ (with $`\|W z_0\|_2 = \|U P z_0\|_2 = \|P z_0\|_2`$ since $`U \in O(d)`$) gives $`\langle W^\top z_t, g_0 \rangle = z_0^\top P^2 g_0 / \|P z_0\|_2`$. For any $`R \in O(d)`$, $`\langle R^\top z_t, R^\top z_t'\rangle = \langle z_t, z_t'\rangle`$, so by Jensen's inequality $`\mathbb{E}|\langle z_t, z_t'\rangle - \langle z_0, z_0'\rangle| \ge |\mathbb{E}\langle z_t, z_t'\rangle - \mathbb{E}\langle z_0, z_0'\rangle| = \Delta_{\mathrm{cone}}`$.
- **Part (c)**: Observe that $`\|W g_0\|_2 = \|U P g_0\|_2 = \|P g_0\|_2 \in [s_{\min}, s_{\max}]`$ for all $`g_0 \in \mathbb{S}^{d-1}`$. If $`s_{\mathrm{fwd}}(g_0) = 0`$, then $`s_{\mathrm{adj}}(g_0) = 0`$ and the bound holds trivially ($`0 \le 0`$). Otherwise,

```math
\frac{s_{\mathrm{adj}}(g_0)}{s_{\mathrm{fwd}}(g_0)} = \frac{\|P g_0\|_2}{\|W^\top z_t\|_2} \in \left[\frac{s_{\min}}{\|W^\top z_t\|_2},\; \frac{s_{\max}}{\|W^\top z_t\|_2}\right].
```

Taking ratios for any $`g_1, g_2 \in G_0`$ cancels $`\|W^\top z_t\|_2`$ and yields bounds $`[s_{\min}/s_{\max}, s_{\max}/s_{\min}] = [1/\kappa(P), \kappa(P)]`$. Choosing $`\alpha^* = \frac{2\|W^\top z_t\|_2}{s_{\max} + s_{\min}}`$ centers the interval around $`1`$ with half-width $`\frac{s_{\max} - s_{\min}}{s_{\max} + s_{\min}} = \frac{\kappa(P) - 1}{\kappa(P) + 1} \le \frac{\kappa_{\max} - 1}{\kappa_{\max} + 1}`$, proving $`|\alpha^* s_{\mathrm{adj}}(g_0) - s_{\mathrm{fwd}}(g_0)| \le \frac{\kappa(P)-1}{\kappa(P)+1}|s_{\mathrm{fwd}}(g_0)|`$. $`\blacksquare`$

---

## Theorem 2 (Irreducible Non-Rigid Folding Floor for Unnormalized Global Linear Maps)

Suppose after Stage-1 global de-stretching ($`\tilde{u} = \Pi_{\mathbb{S}^{d-1}}(W_{\mathrm{glob}} z_0)`$), the data distribution $`\mathcal{D}`$ on $`\mathbb{S}^{d-1}`$ partitions into $`M`$ disjoint regions $`\{\mathcal{U}_m\}_{m=1}^M`$ with masses $`p_m = \mathbb{P}(\tilde{u} \in \mathcal{U}_m) > 0`$, conditional second moments $`\Sigma_m = \mathbb{E}[\tilde{u}\tilde{u}^\top \mid \tilde{u} \in \mathcal{U}_m]`$, and local drift $`z_t = Q_m^* \tilde{u} + \xi \in \mathbb{S}^{d-1}`$ ($`Q_m^* \in O(d)`$) with arbitrary spherical residual $`\xi`$ of RMS energy $`\sigma_{\mathrm{loc}} := (\mathbb{E}[\|\xi\|_2^2])^{1/2} \ge 0`$. Define the noiseless piecewise-isometric folding floor:

```math
E_{\mathrm{fold}} \;:=\; \inf_{W \in \mathbb{R}^{d\times d}} \sum_{m=1}^M p_m\,\mathrm{tr}\!\big((W - Q_m^*)\Sigma_m (W - Q_m^*)^\top\big).
```

**Statement.**
For any unnormalized single global linear operator $`W \in \mathbb{R}^{d\times d}`$ (in particular any $`R \in O(d)`$, where $`\|R \tilde{u}\|_2 \equiv 1`$):

1. **(Piecewise-Isometric Limit, $`\xi = 0`$)** $`\inf_{W \in \mathbb{R}^{d\times d}} \mathbb{E}\big[\|W \tilde{u} - Q_m^*\tilde{u}\|_2^2\big] = E_{\mathrm{fold}}`$ (exact even on rank-deficient narrow cones where $`\lambda_{\min}(\Sigma_m) = 0`$), which reduces whenever $`\Sigma_m \succeq c_{\min} I_d`$ ($`c_{\min} > 0`$) to

```math
E_{\mathrm{fold}} \;\ge\; c_{\min} \sum_{m=1}^M p_m \big\|Q_m^* - \bar{Q}\big\|_F^2, \qquad \bar{Q} = \sum_{m=1}^M p_m Q_m^*.
```

2. **(General Spherical Residual, Arbitrary $`\xi \in \mathbb{R}^d`$)** Without any unphysical orthogonality assumption on $`\mathbb{S}^{d-1}`$, the $`L^2`$ reverse triangle inequality yields the non-orthogonal lower bound

```math
\inf_{W \in \mathbb{R}^{d\times d}} \mathbb{E}\big[\|W \tilde{u} - z_t\|_2^2\big] \;\ge\; \big(\sqrt{E_{\mathrm{fold}}} - \sigma_{\mathrm{loc}}\big)_+^2, \qquad (a)_+ := \max(a, 0).
```

*(Scope & degeneration note: this bound strictly characterizes unnormalized linear maps $`W\tilde{u}`$; adding a nonlinear post-normalization $`\Pi_{\mathbb{S}^{d-1}}(W\tilde{u})`$ can reduce spherical MSE below $`E_{\mathrm{fold}}`$, and the closed-form proxy in (1) / Minkowski floor in (2) trivially vanish when $`c_{\min} \to 0`$ on rank-deficient narrow cones or when $`\sigma_{\mathrm{loc}} \ge \sqrt{E_{\mathrm{fold}}}`$.)*

**Proof.**
Define $`y^*(\tilde{u}) := Q_m^*\tilde{u}`$ for $`\tilde{u} \in \mathcal{U}_m`$, so $`z_t = y^*(\tilde{u}) + \xi`$. For any $`W \in \mathbb{R}^{d\times d}`$ and $`\Delta_m := W - Q_m^*`$, conditioning on $`\mathcal{U}_m`$ yields $`\mathbb{E}[\|W\tilde{u} - y^*(\tilde{u})\|_2^2] = \sum_{m=1}^M p_m \mathbb{E}[\|\Delta_m \tilde{u}\|_2^2 \mid \tilde{u}\in\mathcal{U}_m] = \sum_{m=1}^M p_m \mathrm{tr}(\Delta_m \Sigma_m \Delta_m^\top)`$, whose infimum over $`W \in \mathbb{R}^{d\times d}`$ is $`E_{\mathrm{fold}}`$ regardless of whether $`\Sigma_m`$ is rank-deficient. When $`\Sigma_m \succeq c_{\min} I_d`$, $`\mathrm{tr}(\Delta_m \Sigma_m \Delta_m^\top) \ge c_{\min} \|W - Q_m^*\|_F^2`$, and minimizing over $`W`$ produces the weighted Euclidean barycenter $`\bar{Q} = \sum_m p_m Q_m^*`$. Finally, for arbitrary residual $`\xi = z_t - y^*(\tilde{u})`$ on $`\mathbb{S}^{d-1}`$, the $`L^2(\mathcal{D})`$ Minkowski reverse triangle inequality gives $`\|W\tilde{u} - z_t\|_{L^2} \ge \big(\|W\tilde{u} - y^*(\tilde{u})\|_{L^2} - \|\xi\|_{L^2}\big)_+ \ge \big(\sqrt{E_{\mathrm{fold}}} - \sigma_{\mathrm{loc}}\big)_+`$; squaring both sides yields the stated bound without requiring residual orthogonality. $`\blacksquare`$

---

## Theorem 3 (Stage-2 Smooth Atlas Regularity: Boundary Lipschitz, Bayesian Contraction, and Small-Residual Cosine Preservation)

Consider the Stage-2 unnormalized smooth local atlas layer $`F(u) = \sum_{m=1}^M w_m(u) Q_m u`$ in the globally de-stretched frame on $`\mathbb{S}^{d-1}`$, where $`Q_m \in O(d)`$ and uncentered weights $`w_m(u) = \frac{\exp(\tau c_m^\top u)}{\sum_j \exp(\tau c_j^\top u)}`$ with unit anchors $`c_m \in \mathbb{S}^{d-1}`$ and $`\tau > 0`$. Define chart dispersion $`D_Q := \max_{1\le m, m'\le M} \|Q_m - Q_{m'}\|_2`$ and maximum local deviation $`\delta_Q := \max_{1\le m\le M} \|Q_m - I_d\|_2`$.

**Statement.**

**(a) Exact Dimension-Independent Boundary Lipschitz Bound.**
For every $`u \in \mathbb{S}^{d-1}`$ ($`d \ge 2`$) and every unit tangent vector $`h \in T_u \mathbb{S}^{d-1}`$ ($`\|h\|_2 = 1`$), the displacement field $`G(u) = F(u) - u`$ obeys $`\|D G(u)[h]\|_2 \le \delta_Q + \frac{\tau}{2}\, D_Q`$. When cone-centered weights $`w_m^{\mathrm{cc}}(u) := w_m(\hat{u})`$ with $`\hat{u} = \Pi_{\mathbb{S}^{d-1}}(u - \mu_{\mathrm{cone}})`$ ($`\|\mu_{\mathrm{cone}}\|_2 < 1`$, $`\inf_u \|u - \mu_{\mathrm{cone}}\|_2 = 1 - \|\mu_{\mathrm{cone}}\|_2 > 0`$) are enabled, the differential of $`G_{\mathrm{cc}}(u) = \sum_m w_m^{\mathrm{cc}}(u) Q_m u - u`$ with respect to $`u \in \mathbb{S}^{d-1}`$ satisfies

```math
\big\|D G_{\mathrm{cc}}(u)[h]\big\|_2 \;\le\; \delta_Q \;+\; \frac{\tau}{2\,\inf_{u\in\mathbb{S}^{d-1}}\|u - \mu_{\mathrm{cone}}\|_2}\, D_Q.
```

*(Scope note: Eq. (15) bounds the unnormalized Stage-2 blending displacement $`G_{\mathrm{cc}}(u)`$ on fixed $`u \in \mathbb{S}^{d-1}`$, reported as `local_displacement_lipschitz_upper_bound` in `HierarchicalNonRigidAtlas.diagnostics()`, while `local_lipschitz_upper_bound` reports $`1 + \|DG_{\mathrm{cc}}\|_2`$ for $`F_{\mathrm{cc}}(u) = u + G_{\mathrm{cc}}(u)`$. For the composed orthogonal-chart operators ($`Q_m \in O(d)`$, `local_affine = False`) strictly under the small-residual regime $`\delta_Q < 1`$ so radial norms remain bounded below by $`1 - \delta_Q > 0`$ and the normalized global stretch $`\tilde{g}_0 = \Pi_{\mathbb{S}^{d-1}}(W_{\mathrm{glob}}^{(0\to t)} g_0)`$ has spherical differential bounded by $`\|D\tilde{g}_0\|_2 \le \kappa(W_{\mathrm{glob}}^{(0\to t)}) \le \kappa_{\max}`$ (resp.\ $`\kappa_{\mathrm{pb}}`$ for pullback routing): (i) forward $`\mathcal{T}_{0\to t}(g_0)`$ obeys $`\|D\mathcal{T}_{0\to t}(g_0)[h]\|_2 \le \frac{1}{1-\delta_Q}\big(\kappa_{\max} + \frac{\tau D_Q}{2\inf_u\|u - \mu_{\mathrm{cone}}\|_2}\big)`$; (ii) default adjoint $`q_{\mathrm{adj}}(z_t) = \Pi_{\mathbb{S}^{d-1}}((W_{\mathrm{glob}}^{(0\to t)})^\top \bar{q}_t)`$ obeys $`\|D q_{\mathrm{adj}}(z_t)[h]\|_2 \le \frac{\kappa_{\max}}{1-\delta_Q}\big(1 + \frac{\tau \kappa_{\mathrm{pb}} D_Q}{2(1-\|\mu_{\mathrm{cone}}\|_2)}\big)`$; and (iii) canonical pullback $`\mathcal{T}_{t\to 0}(z_t)`$ obeys $`\|D\mathcal{T}_{t\to 0}(z_t)[h]\|_2 \le \frac{\kappa_{\mathrm{pb}}}{1-\delta_{Q,t\to 0}}\big(1 + \frac{\tau D_{Q,t\to 0}}{2(1-\|\mu_{\mathrm{cone}}\|_2)}\big)`$ when $`\delta_{Q,t\to 0} < 1`$. In `diagnostics()`, the live measured condition numbers $`\kappa(W_{\mathrm{glob}}) \le \kappa_{\max}`$ are evaluated and `None` is returned whenever $`\delta_Q \ge 1 - 10^{-6}`$ or `local_affine = True`.)*

- *Implication for Naive Piecewise*: Hard routing corresponds to $`\tau \to \infty`$, driving the boundary Lipschitz constant to $`\infty`$ (**Boundary Tearing**).

**(b) Sylvester-Integral Bayesian Shrinkage Contraction (Sparse-Chart Protection).**
Applied to either forward ($`(0\to t)`$) or pullback ($`(t\to 0)`$) residual covariances, let $`Q_m = \mathrm{Polar}(\hat{M}_m + \tilde{\rho}_l I_d)`$ be the exact polar factor (matched to $`<10^{-5}`$ additive tolerance by 20-step Newton-Schulz with $`10^{-5}`$ Frobenius orthogonality + Cholesky PSD guard and SVD fallback), where $`\tilde{\rho}_l = \rho_l + \rho_{\mathrm{rel}}\hat{\sigma}_{\max}(\hat{M}_m) > 0`$ ($`\rho_l = \lambda_l/(Md)`$). Under the explicit positivity condition $`\lambda_{\min}\!\big(\frac{1}{2}(\hat{M}_m + \hat{M}_m^\top)\big) > -\tilde{\rho}_l`$, i.e., $`H_m := \frac{1}{2}(\hat{M}_m + \hat{M}_m^\top) + \tilde{\rho}_l I_d \succeq \mu_m I_d`$ with $`\mu_m > 0`$ (which holds automatically when $`\|\hat{M}_m\|_2 < \rho_l`$ on sparse tail charts, though anti-parallel drift can violate $`\mu_m > 0`$), the Sylvester polar integral identity (Li, 1995) yields

```math
\|Q_m - I_d\|_2 \;\le\; \frac{\|\hat{M}_m - \hat{M}_m^\top\|_2}{2\mu_m} \;\le\; \frac{\|\hat{M}_m\|_2}{\mu_m}.
```

In particular, on any sparse or empty tail cluster (EMA cluster routing mass $`\bar{w}_m \to 0 \implies \|\hat{M}_m\|_2 \to 0`$), $`\|Q_m - I_d\|_2 \to 0`$ smoothly, eliminating sparse-chart overfitting.

**(c) Small-Residual Local Cosine Preservation.**
In the small-residual regime where $`\delta_Q < 1`$ (ensuring $`\langle F(u), u\rangle \ge 1 - \frac{1}{2}\delta_Q^2 > \frac{1}{2}`$ and non-trivial across the entire $`\delta_Q < 1`$ domain since cosine difference is at most $`2`$), the normalized chart layer $`\mathcal{F}(u) = \Pi_{\mathbb{S}^{d-1}}(F(u))`$ obeys

```math
\big|\langle \mathcal{F}(u),\, \mathcal{F}(v)\rangle - \langle u,\, v\rangle\big| \;\le\; 2\,\delta_Q \qquad \forall u, v \in \mathbb{S}^{d-1}.
```

*(Empirical scope & large-residual localization note: Theorem 3(a) composed bounds and Theorem 3(c) govern the small-residual / fine-grained regime such as CUB-200-C ($`\delta_Q = 0.49 < 1`$, where $`2\delta_Q = 0.98 < 2`$ is strictly non-vacuous). Under strong multi-domain DomainNet adaptation, worst-case global deviation across all charts reaches $`\delta_Q \approx 1.031 \ge 1`$, rendering global worst-case $`1/(1-\delta_Q)`$ and $`2\delta_Q`$ bounds vacuous, and query-side routing $`w_m^{\mathrm{cc}}(\tilde{z}_t)`$ differs from gallery routing $`w_m^{\mathrm{cc}}(g_0)`$ by $`\|w^{\mathrm{cc}}(\tilde{z}_t) - w^{\mathrm{cc}}(g_0)\|_1 \le \frac{\tau}{1-\|\mu_{\mathrm{cone}}\|_2}\|\tilde{z}_t - g_0\|_2`$ (since $`\sup_{\|z\|_\infty\le 1}\|(\mathrm{diag}(w)-ww^\top)z\|_1 \le 1`$). Empirically, high-$`\tau`$ vMF localization ($`\tau = 12`$) concentrates each query's weight onto 1--2 nearby charts around its dominant chart $`m^*(u)`$ where relative inter-chart dispersion $`\sum_m w_m^{\mathrm{cc}}(u)\|Q_m - Q_{m^*(u)}\|_2 \ll 1`$ and per-dimension RMS deviation stays small ($`0.138`$), preventing destructive cancellation on active local neighborhoods even when antipodal charts rotate by $`\delta_Q > 1`$ relative to $`I_d`$.)*

**Proof.**

**Part (a).** Differentiating $`G(u) = \sum_m w_m(u)(Q_m - I_d)u`$ along a unit tangent direction $`h \in T_u\mathbb{S}^{d-1}`$ gives

```math
DG(u)[h] = \underbrace{\sum_{m=1}^M w_m(u)(Q_m - I_d)h}_{T_1} + \underbrace{\sum_{m=1}^M \big(\nabla w_m(u)^\top h\big)\, Q_m u}_{T_2}.
```

For $`T_1`$, triangle inequality and $`\sum_m w_m = 1`$ give $`\|T_1\|_2 \le \sum_m w_m \|Q_m - I_d\|_2 \|h\|_2 \le \delta_Q`$. For $`T_2`$, the softmax gradient is $`\nabla w_m(u)^\top h = \tau w_m(u)(c_m^\top h - \bar{c}^\top h)`$ where $`\bar{c} = \sum_j w_j c_j`$. Projecting $`T_2`$ onto any fixed unit direction $`q \in \mathbb{S}^{d-1}`$ gives $`\langle T_2, q\rangle = \tau\,\mathrm{Cov}_w(\alpha, \beta)`$ for scalar random variables $`\alpha_m = c_m^\top h \in [-1, 1]`$ (range $`\le 2`$) and $`\beta_m = (Q_m u)^\top q`$ (whose range satisfies $`|\beta_m - \beta_{m'}| = |((Q_m - Q_{m'})u)^\top q| \le \|Q_m - Q_{m'}\|_2 \le D_Q`$). Applying 1D Popoviciu's variance inequality to both scalars yields $`\mathrm{Var}_w(\alpha) \le \frac{1}{4}(2)^2 = 1`$ and $`\mathrm{Var}_w(\beta) \le \frac{1}{4}D_Q^2`$, hence Cauchy-Schwarz gives $`|\langle T_2, q\rangle| \le \tau\sqrt{\mathrm{Var}_w(\alpha)\mathrm{Var}_w(\beta)} \le \frac{\tau}{2}D_Q`$; taking the supremum over $`q \in \mathbb{S}^{d-1}`$ yields the tight bound $`\|T_2\|_2 \le \frac{\tau}{2} D_Q`$ for all $`M \ge 2`$ (attained at $`M=2`$ with $`w_1 = w_2 = \frac{1}{2}`$, $`c_1 = -c_2 = h`$). With cone-centering $`\hat{u} = \Pi_{\mathbb{S}^{d-1}}(u - \mu_{\mathrm{cone}})`$, $`\|D\hat{u}(u)\|_2 \le 1/\|u - \mu_{\mathrm{cone}}\|_2`$, scaling $`T_2`$ by at most $`1/\inf_u \|u - \mu_{\mathrm{cone}}\|_2`$.

**Part (b).** Write $`A_m = \hat{M}_m + \tilde{\rho}_l I_d = H_m + K_m = Q_m S_m`$ where $`H_m = \frac{1}{2}(A_m + A_m^\top) \succeq \mu_m I_d \succ 0`$, $`K_m = \frac{1}{2}(\hat{M}_m - \hat{M}_m^\top)`$ is skew-symmetric, $`Q_m \in O(d)`$, and $`S_m \succ 0`$. Since $`x^\top A_m x = x^\top H_m x \ge \mu_m \|x\|_2^2`$, $`\lambda_{\min}(S_m) = \sigma_{\min}(A_m) \ge \mu_m`$. From $`Q_m^\top A_m = S_m`$ and $`A_m^\top Q_m = S_m`$, the Sylvester identity $`S_m(I_d - Q_m^\top) + (I_d - Q_m^\top)H_m = (Q_m^\top + I_d)K_m`$ solves uniquely via $`I_d - Q_m^\top = \int_0^\infty e^{-t S_m}(Q_m^\top + I_d)K_m e^{-t H_m}\,dt`$. Taking spectral norms yields $`\|Q_m - I_d\|_2 \le \frac{\|K_m\|_2}{\mu_m} = \frac{\|\hat{M}_m - \hat{M}_m^\top\|_2}{2\mu_m} \le \frac{\|\hat{M}_m\|_2}{\mu_m}`$.

**Part (c).** For each $`y_m = Q_m u \in \mathbb{S}^{d-1}`$, $`\|y_m - u\|_2^2 = 2 - 2\langle y_m, u\rangle \le \delta_Q^2`$ implies $`\langle y_m, u\rangle \ge 1 - \frac{1}{2}\delta_Q^2`$. Taking the convex combination $`F(u) = \sum_{m=1}^M w_m y_m`$ yields $`\langle F(u), u\rangle \ge 1 - \frac{1}{2}\delta_Q^2 > \frac{1}{2} > 0`$ (for $`\delta_Q < 1`$) while triangle inequality gives $`0 < \|F(u)\|_2 \le \sum_m w_m \|y_m\|_2 = 1`$. Dividing by $`\|F(u)\|_2 \le 1`$ preserves the lower bound inside the spherical cone: $`\langle \mathcal{F}(u), u\rangle = \langle F(u), u\rangle / \|F(u)\|_2 \ge \langle F(u), u\rangle \ge 1 - \frac{1}{2}\delta_Q^2`$, hence $`\|\mathcal{F}(u) - u\|_2 = \sqrt{2 - 2\langle \mathcal{F}(u), u\rangle} \le \delta_Q`$. Therefore $`|\langle \mathcal{F}(u), \mathcal{F}(v)\rangle - \langle u, v\rangle| \le \|\mathcal{F}(u)-u\|_2 + \|\mathcal{F}(v)-v\|_2 \le 2\delta_Q`$. $`\blacksquare`$
