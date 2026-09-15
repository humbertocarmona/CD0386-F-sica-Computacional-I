# Gauss-Newton method and Levenberg-Marquardt optimization

*Project conversation — last updated 2026-08-14*
*Source: https://claude.ai/chat/a2e73b8a-92aa-422b-bd79-6492935f2c20*

---

**Human:**

explain the in detail gauss-newton method for least square and the Levenberg-Marquardt fix

---

**Assistant:**

# Nonlinear Least Squares: the setup

You have a model that depends on parameters $\mathbf{x} \in \mathbb{R}^n$, and $m$ residuals $r_i(\mathbf{x})$ measuring the mismatch between model and data (typically $m \ge n$). You want to minimize

$$S(\mathbf{x}) = \tfrac{1}{2}\sum_{i=1}^m r_i(\mathbf{x})^2 = \tfrac{1}{2}\,\|\mathbf{r}(\mathbf{x})\|^2 .$$

The factor $\tfrac12$ is just cosmetic — it cancels the 2 when you differentiate. The whole story of Gauss–Newton and Levenberg–Marquardt comes from exploiting the *special structure* of this objective: it's a sum of squares, and that gives you a cheap, good approximation to the Hessian.

# Gradient and Hessian

Let $J$ be the Jacobian of the residual vector, $J_{ij} = \partial r_i / \partial x_j$ (an $m \times n$ matrix). Then

$$\nabla S(\mathbf{x}) = \sum_i r_i \nabla r_i = J^\top \mathbf{r},$$

$$\nabla^2 S(\mathbf{x}) = J^\top J + \underbrace{\sum_i r_i \,\nabla^2 r_i}_{Q}.$$

The Hessian splits into two pieces. The first, $J^\top J$, uses only **first** derivatives of the residuals — cheap, since you already need $J$ for the gradient. The second, $Q$, needs the **second** derivatives $\nabla^2 r_i$ of every residual — expensive to form and store.

# Newton's method (the baseline)

Pure Newton solves $\nabla^2 S \,\mathbf{p} = -\nabla S$ at each iteration:

$$(J^\top J + Q)\,\mathbf{p} = -J^\top \mathbf{r}.$$

It converges quadratically near a solution, but the cost of $Q$ makes it unattractive for least squares. This is exactly the pain point Gauss–Newton removes.

# The Gauss–Newton method

**The idea in one line:** throw away $Q$.

$$\boxed{\;J^\top J \,\mathbf{p}_{GN} = -J^\top \mathbf{r}\;}$$

so $\mathbf{p}_{GN} = -(J^\top J)^{-1} J^\top \mathbf{r}$.

There are two equivalent ways to see why this is sensible.

**View 1 — dropping a term from the Hessian.** $Q = \sum_i r_i \nabla^2 r_i$ is small whenever either the residuals $r_i$ are small (you're near a good fit) or the model is nearly linear (small $\nabla^2 r_i$). In both regimes $J^\top J$ *is* essentially the Hessian, and Gauss–Newton is nearly Newton — hence nearly quadratic convergence.

**View 2 — linearize, then solve linear least squares.** Take a first-order expansion of the residual vector around the current point,

$$\mathbf{r}(\mathbf{x} + \mathbf{p}) \approx \mathbf{r}(\mathbf{x}) + J\mathbf{p},$$

and minimize the resulting *linear* least squares problem $\tfrac12\|\mathbf{r} + J\mathbf{p}\|^2$ over $\mathbf{p}$. Setting its gradient to zero gives precisely the normal equations $J^\top J \mathbf{p} = -J^\top \mathbf{r}$. So each Gauss–Newton step is: replace the curved residual surface by its tangent plane and jump to the minimum of that plane.

**Why it's attractive:**
- No second derivatives — you reuse $J$.
- $J^\top J$ is symmetric positive semidefinite, so $\mathbf{p}_{GN}$ is a descent direction whenever $J^\top \mathbf{r} \neq 0$ and $J$ has full column rank.
- Fast (near-quadratic) convergence on small-residual problems.

In practice you don't form $J^\top J$ explicitly (it squares the condition number). You solve the least squares problem $\min_\mathbf{p}\|J\mathbf{p}+\mathbf{r}\|$ directly via a QR or SVD factorization of $J$.

# Where Gauss–Newton breaks

1. **Rank deficiency / ill-conditioning.** If $J$ is rank-deficient or nearly so, $J^\top J$ is singular or close to it. The step is undefined or explosively large.
2. **Overshoot far from the solution.** The linearization is only good locally. Far out, the full step $\mathbf{p}_{GN}$ can land somewhere the objective is *higher* — the iteration can diverge or oscillate.
3. **Large-residual problems.** When the $r_i$ stay large at the solution, dropping $Q$ is a genuinely bad approximation; convergence slows dramatically or stalls.
4. **No step control.** Vanilla Gauss–Newton takes the full step, no questions asked.

A partial patch is a line search — "damped Gauss–Newton," taking $\mathbf{x} + \alpha \mathbf{p}_{GN}$ with $\alpha \in (0,1]$ chosen to decrease $S$. That tames overshoot but does nothing for singular $J^\top J$. Levenberg–Marquardt fixes both at once.

# The Levenberg–Marquardt fix

Add a **damping** term $\lambda I$ ($\lambda \ge 0$) to the normal equations:

$$\boxed{\;(J^\top J + \lambda I)\,\mathbf{p} = -J^\top \mathbf{r}\;}$$

Two things happen simultaneously:

**It fixes conditioning.** For any $\lambda > 0$, $J^\top J + \lambda I$ is positive *definite* (its eigenvalues are those of $J^\top J$ shifted up by $\lambda$), hence invertible — even when $J$ is rank-deficient. The step is always well defined.

**It interpolates between two algorithms.** Look at the two extremes:

- $\lambda \to 0$: you recover the **Gauss–Newton** step. Fast, use it near the solution where the linear model is trustworthy.
- $\lambda \to \infty$: $\mathbf{p} \approx -\tfrac{1}{\lambda} J^\top \mathbf{r} = -\tfrac{1}{\lambda}\nabla S$, a short step in the **steepest-descent** direction. Slow but robust, use it far away where you only trust that "downhill is down."

So $\lambda$ is a dial between an aggressive second-order method and a cautious first-order one. Small $\lambda$ = trust the model = big confident steps; large $\lambda$ = distrust the model = small safe steps.

# Marquardt's refinement of Levenberg's version

Levenberg's original used $\lambda I$. Marquardt observed a flaw: when $\lambda$ is large, $\lambda I$ swamps $J^\top J$ and you take *uniform* tiny steps in every direction — ignoring that some parameter directions have far more curvature than others, and that the whole thing is sensitive to how you scaled the parameters. His fix replaces $I$ with the diagonal of $J^\top J$:

$$(J^\top J + \lambda \,\mathrm{diag}(J^\top J))\,\mathbf{p} = -J^\top \mathbf{r}.$$

This makes the method invariant to rescaling of the parameters, and it lets the iteration move farther along low-curvature (flat) directions and more cautiously along high-curvature ones. Geometrically it turns the spherical trust region into an ellipsoid aligned with the problem's natural scaling. This diagonal-scaled form is what most people mean by "Levenberg–Marquardt" today.

# The trust-region interpretation

There's a cleaner way to understand the damping. Consider minimizing the *linearized* objective subject to a step-size limit:

$$\min_{\mathbf{p}} \ \tfrac12\|\mathbf{r} + J\mathbf{p}\|^2 \quad \text{subject to} \quad \|\mathbf{p}\| \le \Delta.$$

By Lagrange multipliers, the solution satisfies $(J^\top J + \lambda I)\mathbf{p} = -J^\top \mathbf{r}$ for some $\lambda \ge 0$, with a monotone correspondence between the trust radius $\Delta$ and the multiplier $\lambda$: a **small trust region** ($\Delta$ small) forces a **large** $\lambda$, and vice versa. So Levenberg–Marquardt is exactly a trust-region method for nonlinear least squares, and adjusting $\lambda$ is adjusting how far you trust the linear model — which motivates the update rule below.

# The adaptive $\lambda$ loop

The parameter $\lambda$ isn't fixed; it's adjusted every iteration based on how well the linear model predicted the actual decrease. A clean way to decide is the **gain ratio**

$$\rho = \frac{\text{actual reduction}}{\text{predicted reduction}} = \frac{S(\mathbf{x}) - S(\mathbf{x}+\mathbf{p})}{\tfrac12\,\mathbf{p}^\top(\lambda \mathbf{p} - J^\top\mathbf{r})}.$$

If $\rho$ is close to 1, the model was accurate — trust it more (shrink $\lambda$). If $\rho$ is small or negative, the model lied — distrust it (grow $\lambda$, which shrinks and rotates the step toward gradient descent). The skeleton:

1. Initialize $\mathbf{x}$ and $\lambda$ (a common start is $\lambda = 10^{-3}\cdot\max_i (J^\top J)_{ii}$).
2. Solve $(J^\top J + \lambda D)\mathbf{p} = -J^\top \mathbf{r}$, where $D = I$ or $\mathrm{diag}(J^\top J)$.
3. Compute $\rho$.
4. If $\rho > 0$ (step improves the fit): **accept**, set $\mathbf{x} \leftarrow \mathbf{x} + \mathbf{p}$, and **decrease** $\lambda$ (e.g. $\lambda \leftarrow \lambda \cdot \max(\tfrac13,\,1-(2\rho-1)^3)$, or simply $\lambda \leftarrow \lambda/10$).
5. If $\rho \le 0$ (step worsens the fit): **reject** the step, keep $\mathbf{x}$, **increase** $\lambda$ (e.g. $\lambda \leftarrow 10\lambda$), and re-solve.
6. Stop when the gradient $\|J^\top \mathbf{r}\|$, the step $\|\mathbf{p}\|$, or the relative change in $S$ falls below tolerance.

Because a rejected step just re-solves with a larger $\lambda$ — cheap, since $J$ and $J^\top J$ don't change — the method can always retreat toward the safe gradient direction until it finds a step that actually decreases the objective. That guaranteed progress is what makes LM so much more robust than plain Gauss–Newton, while still collapsing to fast Gauss–Newton behavior once it's near the solution and $\lambda$ has been driven small.

# Summary of the relationship

Newton uses the full Hessian $J^\top J + Q$. Gauss–Newton drops $Q$ to avoid second derivatives, giving cheap fast steps that can blow up or diverge. Levenberg–Marquardt adds $\lambda D$ to $J^\top J$: this guarantees an invertible, positive-definite system and continuously blends Gauss–Newton (small $\lambda$) with gradient descent (large $\lambda$), with $\lambda$ tuned adaptively via a trust-region gain ratio. You get Gauss–Newton's speed near the solution and gradient descent's reliability far from it, in one algorithm.

If it would help, I can work through a small concrete example (say fitting $y = a\,e^{bx}$) step by step, or show a compact implementation.

---

**Human:**

what is p and why you want to solve this?

---

**Assistant:**

That's the **Newton step** equation, and $\mathbf{p}$ is the *step*: the vector you add to your current parameter guess to get the next one, $\mathbf{x}_{\text{new}} = \mathbf{x} + \mathbf{p}$. So $\mathbf{p} \in \mathbb{R}^n$ points from where you are now to where you want to go next.

Here's where the equation comes from and why you'd want to solve it.

**Build a local quadratic model.** Around your current point $\mathbf{x}$, approximate the objective $S$ by its second-order Taylor expansion in the step $\mathbf{p}$:

$$S(\mathbf{x} + \mathbf{p}) \approx S(\mathbf{x}) + \nabla S^\top \mathbf{p} + \tfrac12\,\mathbf{p}^\top \nabla^2 S\,\mathbf{p} \; =: \; m(\mathbf{p}).$$

The true function $S$ is complicated and curved; this quadratic $m(\mathbf{p})$ is a simple stand-in that's accurate near $\mathbf{p} = 0$. The gradient $\nabla S$ tells you the local slope, and the Hessian $\nabla^2 S$ tells you the local curvature.

**Minimize the model.** You don't want just *any* step — you want the one that minimizes this quadratic approximation. So take the derivative of $m(\mathbf{p})$ with respect to $\mathbf{p}$ and set it to zero:

$$\nabla_\mathbf{p}\, m(\mathbf{p}) = \nabla S + \nabla^2 S\,\mathbf{p} = 0.$$

Rearranging gives exactly

$$\nabla^2 S\,\mathbf{p} = -\nabla S.$$

So **$\mathbf{p}$ is the step that jumps straight to the bottom of the local quadratic bowl.** That's why you solve this system: it's the best move you can make if you trust the quadratic picture of the landscape around you.

**Reading the two sides intuitively.** The right-hand side $-\nabla S$ is the downhill direction (the negative gradient). The left-hand side multiplies the step by the curvature $\nabla^2 S$. If you had *no* curvature information you'd just step downhill along $-\nabla S$ — that's plain gradient descent. Multiplying by $(\nabla^2 S)^{-1}$ *reshapes and rescales* that downhill direction using curvature: it takes long steps along flat, gently-sloping directions and short steps along steep, sharply-curved ones. That curvature correction is what makes Newton's method converge so fast near a minimum — solving this system is the whole reason Newton beats gradient descent locally.

**Tying it back to the least-squares thread.** In our problem $\nabla S = J^\top \mathbf{r}$ and $\nabla^2 S = J^\top J + Q$. Substituting into $\nabla^2 S\,\mathbf{p} = -\nabla S$ gives the full Newton step $(J^\top J + Q)\mathbf{p} = -J^\top\mathbf{r}$. Gauss–Newton drops $Q$ and solves $J^\top J\,\mathbf{p} = -J^\top\mathbf{r}$; Levenberg–Marquardt solves $(J^\top J + \lambda D)\mathbf{p} = -J^\top\mathbf{r}$. All three are the *same* equation you uploaded — "find the step $\mathbf{p}$ that minimizes a local model of $S$" — just with different choices of what matrix stands in for the curvature on the left-hand side. So $\mathbf{p}$ always means the same thing throughout: your next move.
