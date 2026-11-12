# PF-ERI: Method, Mathematical Claims and Proofs

This is the canonical mathematical companion requested by the owner on 2026-10-28. It records the proposed contribution, exact algorithm, proofs, counterexamples and evidence needed for scientific claims. The [project PRD](pferi.md) remains authoritative for the research question, scientific definitions, R1-R6, protocols, budgets and authorization. The [result record](../results/002_m3_pair_benchmark.md) owns closed empirical conclusions. This document is neither a second PRD nor a progress log.

## 1. The contribution we are investigating

**Selected computer-method strategy.** Develop ambiguity-aware partial region correspondence: fix a cost-plausible set of partial alignments independently of the evidence query, then compute lower and upper support for the regions actually being assessed. The [precise optimization, solver and proofs](#9-selected-algorithm-support-bounds-under-correspondence-ambiguity) define the primary computational mechanism. It is selected for sustained development under the unchanged fixed-M, two-risk research question. We do not reopen direction selection while completing the stated mathematical/software scope; a demonstrated contradiction or infeasibility can still require repair.

**Current execution boundary.** The saved-pair interval-mechanism comparison closed without advantage, and the later geometry screen retained ordinary affine transfer as a reused control. The [first assisted-region E condition](pferi.md#first-assisted-region-e-condition) now specifies the next conditional learned baseline and its admission gaps. It does not reactivate the failed condition, establish factorization benefit or silently replace the primary hypothesis with a proven contribution. Source agreement, independently checked evidence and fixed-M utility remain separate outcomes.

**Primary scientific hypothesis.** At matched geometry costs, region queries, supervision, upstream information and resources, evidence-support bounds across plausible alignments identify unreliable comparisons better than the support of a single cost-optimal alignment, improving independently checked evidence and useful fixed-M selective coverage. This is a falsifiable finite-resource hypothesis, not an established priority or performance claim.

**Supporting baseline.** The implemented region-conditioned heads and the six baseline propositions below retain their role as a development baseline and information-access constraints. Restricting unary predictions at a fixed region remains useful design discipline, but its proof alone is not the primary algorithmic novelty. Existing concept supervision, transport, rejection, robust optimization and staged fitting are reused machinery. The proposed contribution is their precise use to assess region-bound evidence across alignment ambiguity, and its measured benefit.

**Scope of the computational commitment.** The first implementation is the numerical support-bound kernel, not a marking segmentation/overlay system, an automatic anatomical teacher or a replacement matcher. Existing partial component judgments remain bound to their actual regions. They do not become dense correspondences, per-token readability labels or a calibrated ambiguity budget. Costs and reference-region queries remain distinct, and the pattern-overlay comparator stays deferred. The original goal and R1-R6 remain authoritative in the PRD.

## 2. Input, target and availability definitions

Let an admitted pair be

$$
X=(I_a,R_a,I_b,R_b),\qquad
R_j\in\mathcal R\cup\{\bot\}.
$$

Here, each `I_j` is the delivered native RGB body-bounding-rectangle crop in the declared dataset-mask-assisted condition. `R_j=(x_0,y_0,x_1,y_1)` is a valid normalized rectangle in that crop's frame, or is absent (`\bot`). For width `W` and height `H`, its exact integer crop uses

$$
b(I,R)=(\lfloor Wx_0\rfloor,\lfloor Hy_0\rfloor,
          \lceil Wx_1\rceil,\lceil Hy_1\rceil),
$$

with exclusive upper bounds. Native sampling precedes encoder resizing. In the implemented condition, same-image context is the admitted native body crop; no additional pose, source, identity or partner-derived context is supplied. A future context `Omega_j` must be declared explicitly and included in the local projection.

The six categorical targets are

$$
C=(V_a,D_a,V_b,D_b,S,O),\qquad
C_k\in\{\mathrm{YES},\mathrm{NO},\mathrm{UNKNOWN}\}.
$$

`V` denotes visibility, `D` readable detail at the assessed region, `S` same-side evidence and `O` conditional common anatomical extent under the existing rubric. These names do not redefine the [component contract](pferi.md#component-supervision-and-input-contract). In particular, the side target does not acquire a both-visible prerequisite, and an opposite-side structural NO does not become a conditional extent-NO example.

Keep two masks distinct. `m_ik` means an observed target is admissible for its image, region, source role and reference-defined eligibility. `a_ik` means the forward actually computed that output. Loss requires `m_ik <= a_ik`. A computed output creates no target. Missing or unadjudicated references have `m_ik=0`; an applicable explicit UNKNOWN has `m_ik=1` and its own categorical class. The current forward computes visibility and side for valid image inputs, detail when its supplied region exists, and extent when both supplied regions exist. Uncomputed logits have NaN storage and must not be decoded. Malformed inputs and runtime failures are separate technical outcomes.

## 3. Implemented baseline: supplied-region forward and objective

Let `T` be the pinned deterministic MiewID processor and `F_psi` its frozen embedding network, with `d=2152`. Define

$$
z_j=F_\psi(T(I_j)),\qquad
u_j=[F_\psi(T(\operatorname{crop}(I_j,R_j))),R_j]
\quad\text{when }R_j\ne\bot.
$$

Coordinates remain in `u_j`: identical-texture patches at different body positions must not automatically become the same region representation. Define the symmetric feature map

$$
\phi(x,y)=[(x+y)/2,\lvert x-y\rvert].
$$

The categorical distributions are softmaxes of the following logits:

$$
\begin{aligned}
\ell_{V_j}&=W_vz_j+b_v,\\
\ell_{D_j}&=h_d([z_j,u_j]),\\
\ell_S&=h_s(\phi(z_a,z_b)),\\
\ell_O&=h_o(\phi([z_a,u_a],[z_b,u_b])).
\end{aligned}
$$

Each `h` is a two-layer ReLU MLP with an explicit hidden width `h` and three output logits. Visibility and detail weights are shared across image slots. Head input dimensions are `d`, `2d+4`, `2d` and `4d+8`, respectively. Their total trainable parameter count, excluding the frozen encoder, is

$$
P_{\mathrm{heads}}=3d+12+h(8d+24).
$$

This count describes capacity; it does not choose a run width or establish fairness by itself. The current encoder is a reused input representation, not the proposed scientific novelty. Its frozen status does not certify that its features retain the required markings.

```text
Input: freshly bound source-development samples; frozen processor/encoder;
       head parameters theta; complete logical-batch targets and masks.
1. Validate native image and supplied-region contracts.
2. Embed each whole native image in frozen evaluation mode without encoder gradients.
3. Predict visibility from each image's own embedding and side from symmetric context.
4. Sample each supplied region from native pixels, then process/embed it.
5. Predict detail from its own context, patch and coordinates.
6. Predict extent only where both supplied regions exist, using symmetric joint features.
7. Return logits and computation availability; reject observed targets without inputs.
8. Backpropagate additive chunk losses with the complete logical-batch denominators.
   A prospective trainer updates the heads once after all chunks have accumulated.
Output: evidence logits on supplied regions; no identity decision or automatic region.
```

This is the [implemented supplied-region condition](../src/pferi/evidence.py), `RegionFactorizedEvidence`, using the [canonical sampling and tensor interfaces](../src/pferi/matcher.py). It has no automatic selector, localization loss or trained checkpoint. E receives no identity-error gradient in this condition. A complete system subsequently needs separately produced E predictions and a separately fitted/calibrated policy under the PRD roles.

## 4. Structural results

### Proposition 1: fixed-region locality is a factorization property

On the domain of valid technically executable inputs, define projections

$$
\pi_j^V(X)=I_j,\qquad \pi_j^D(X)=(I_j,R_j).
$$

For either projection `pi`, set `X ~ X'` exactly when `pi(X)=pi(X')`. A deterministic predictor `g` is constant on these equivalence classes if and only if there exists a function `bar_g` on the image of `pi` such that

$$
g=\bar g\circ\pi.
$$

**Proof.** If the factorization holds, equal projections give equal outputs by substitution. Conversely, for any projected input `u`, choose an `X` with `pi(X)=u` and define `bar_g(u)=g(X)`. Constancy on the equivalence class makes this definition independent of the choice of `X`. Therefore `bar_g(pi(X))=g(X)` for every valid input. This is a set-theoretic statement on admissible inputs, not a claim of statistical independence or a measurable-function theorem on arbitrary spaces. QED.

The implemented unary routes have this property when preprocessing and embedding are deterministic per image at fixed parameters. Visibility also excludes region coordinates and region availability. Shared trained weights do not invalidate the fixed-parameter result. Pair-dependent preprocessing, training-mode batch statistics or a partner-conditioned region change can invalidate the corresponding end-to-end premise.

**Boundary.** If `R_j=G_j(I_a,I_b)` changes with the partner, two resulting inputs need not lie in the same detail equivalence class. The theorem does not force their detail outputs to agree. Thus swapping two images, holding an image fixed and holding its assessed region fixed are different checks.

### Proposition 2: unary equivariance and pair invariance

Let `s` exchange the input image/region slots, and let `P` permute output slots as `(V_b,D_b,V_a,D_a,S,O)`. Under the same upstream assumptions,

$$
E_\theta(sX)=P E_\theta(X),\qquad a(sX)=P a(X).
$$

**Proof.** Shared unary functions exchange their arguments and hence their slots. Since `phi(x,y)=phi(y,x)`, the pair heads retain identical inputs. Availability follows the corresponding supplied-region existence conditions. Equalities apply to computed slots, with matching unavailable slots, rather than numerical equality of NaNs. QED.

**Counterexample to a stronger claim.** Symmetry does not make `phi` information preserving. The unordered pairs `((0,0),(1,1))` and `((0,1),(1,0))` both give mean `(1/2,1/2)` and absolute difference `(1,1)`. The feature map loses distinctions beyond pair order. Consequently, the unrestricted evidence control must retain this same pair map and pair-head routes when testing the unary restriction; otherwise a difference in pair expressivity confounds attribution.

### Proposition 3: masked objective and exact chunk additivity

For each component let `D_k=sum_i m_ik>0`, and define

$$
\mathcal L(\theta)=\frac16\sum_{k=1}^6
 \frac{\sum_i m_{ik}\,\mathrm{CE}(C_{ik},p_{ik}(\theta))}{D_k}.
$$

For a disjoint partition into chunks `B_c`, define

$$
\mathcal L_c(\theta)=\frac16\sum_{k=1}^6
 \frac{\sum_{i\in B_c}m_{ik}\,\mathrm{CE}(C_{ik},p_{ik}(\theta))}{D_k}.
$$

Then `L=sum_c L_c`, and their parameter gradients sum wherever derivatives exist. With the same computational subgradient convention, gradient accumulation is the corresponding implementation at ReLU boundaries.

**Proof.** Exchange the two finite sums. Denominators are the same positive constants in every chunk. Differentiate the resulting equality at fixed parameters. A masked-out logit contributes no term, so its derivative is zero. An observed UNKNOWN contributes ordinary categorical CE. QED.

The result requires equivalent per-sample forward computations across chunking, unchanged parameters throughout accumulation and one subsequent update. Averaging separately normalized minibatch losses generally changes the objective. A component may be absent in a chunk but not in the complete logical batch. Missing global support is an error, not permission to remove the head. This proves software weighting, not that repeated assessor observations are independent or that observed-label risk equals population evidence risk.

## 5. Statistical rationale, with explicit failure conditions

### Proposition 4: partner-shift robustness and the information lost by restriction

Let `U` be the full admitted local information for one unary target, including its fixed region for detail. Suppose an independently defined categorical target `T_c` has law `q(t|u)` unchanged by any admissible partner `b` in `B(u)`. For a predictive distribution `p(t|u,b)`, its conditional expected logarithmic loss is

$$
L(u,b)=H(q(\cdot|u))+
 D_{\mathrm{KL}}(q(\cdot|u)\Vert p(\cdot|u,b)).
$$

Therefore, over arbitrary partner-assignment distributions supported on `B(u)`, including point masses or arbitrarily concentrated assignments,

$$
\sup_Q\mathbb E_{b\sim Q}[L(u,b)]
=H(q(\cdot|u))+\sup_{b\in B(u)}D_{\mathrm{KL}}(q\Vert p_b).
$$

**Proof.** Add and subtract `-sum_t q_t log q_t` in CE. An average is at most the supremum of its integrand; point masses or an approximating sequence attain its supremum value. The result permits infinite KL if a prediction assigns zero probability to a state with positive target mass. QED.

An invariant predictor makes this conditional loss independent of the partner assignment. It can still have arbitrarily poor KL. If the model can represent `q` at every partner, `p=q` attains the entropy lower bound; imposing invariance alone does not establish that representation or fit. The implemented loss is observed masked CE, not optimization of this supremum.

There is an important converse. Under any fixed joint target distribution, the unrestricted Bayes log-loss improvement from observing a partner is

$$
H(T_c|U)-H(T_c|U,B)=I(T_c;B|U)\ge0.
$$

**Proof.** Conditional CE is minimized by the corresponding conditional target distribution, with minimum conditional entropy. Their entropy difference is the definition of conditional mutual information. QED.

Thus restriction cannot improve an unrestricted population oracle; it may improve finite-data estimation or robustness. Even `I(T_c;B|U)=0` need not imply `I(T_c;B|f(U))=0` for a lossy frozen embedding. For example, take a fair binary `U`, let `T_c=U` and `B=U`, and set `f(U)=0`. The first mutual information is zero, while the second is one bit. Independent local reference semantics and adequate local representations are empirical requirements. Pair-page source judgments do not by themselves certify either premise, and architectural invariance is not a causal identification result.

### Proposition 5: an exact finite-sample variance-versus-omitted-signal boundary

This is a classical linear-Gaussian explanatory surrogate, not a theorem about the PF-ERI classifier. It exposes a condition under which restriction helps and a condition under which it hurts. Related least-squares bias/variance and omitted-feature analyses appear in [Hastie et al., sections 2.1-2.4 and 5.1](https://arxiv.org/html/1903.08560v5); the finite-sample calculation used here is given explicitly below. Their latent-mean risk and our fresh noisy-target risk use different noise conventions.

Assume `N` independent fitting examples and a fresh independent test example, with no fitted intercept and mutually independent

$$
z\sim\mathcal N(0,I_d),\quad n\sim\mathcal N(0,I_r),\quad
\epsilon\sim\mathcal N(0,\sigma^2),\quad
y=\beta^\top z+\gamma^\top n+\epsilon.
$$

Fit ordinary unregularized least squares either on `z` alone (restricted) or on `(z,n)` (unrestricted). Let `N>d+r+1` and let risk mean expected squared prediction error against the fresh **noisy** `y`, averaging over both fitting and test randomness. Then

$$
R_F=(\sigma^2+\lVert\gamma\rVert^2)\frac{N-1}{N-d-1},\qquad
R_U=\sigma^2\frac{N-1}{N-d-r-1}.
$$

For `r>0`, the restriction is strictly better exactly when

$$
\boxed{\lVert\gamma\rVert^2<\frac{\sigma^2 r}{N-d-r-1}}.
$$

If `gamma=0`, its risk reduction is

$$
R_U-R_F=\frac{\sigma^2 r(N-1)}{(N-d-r-1)(N-d-1)}.
$$

**Proof.** For a correctly specified `p`-feature Gaussian design matrix `A`, conditional OLS coefficient covariance is `v(A^T A)^{-1}`, where `v` is residual noise variance. Independent standard-Gaussian test features turn coefficient error into `v E[tr((A^T A)^{-1})]`. To compute this expectation, condition on all columns except column `j`. By the Schur complement,

$$
[(A^\top A)^{-1}]_{jj}
=\frac1{a_j^\top(I-P_{-j})a_j}.
$$

`P_-j` projects onto the other `p-1` columns and has that rank almost surely. The independent Gaussian residual has `N-p+1` degrees of freedom, so the denominator is chi-squared with that degree. For `Q~chi^2_nu`, integrating its Gamma density gives `E[1/Q]=1/(nu-2)` when `nu>2`. Hence the expected trace is `p/(N-p-1)`. Adding fresh residual variance gives `v[1+p/(N-p-1)]`.

The unrestricted fit has `p=d+r` and `v=sigma^2`. In the restricted fit, the omitted term is independent of `z` and has variance `v=sigma^2+||gamma||^2`, with `p=d`. Substitute and simplify using positive denominators to obtain the inequality and zero-omitted-signal difference. QED.

If `r=0`, the fits coincide. If `sigma^2=0`, restriction is never strictly better under these assumptions. If omitted signal exceeds the displayed boundary, restriction is worse. This boundary is not a PF-ERI hyperparameter, sample-size prescription, neural-network effective-dimension formula or evidence of a gain. Correlated features, ridge penalties, categorical targets, non-independent pairs and learned representations require different analyses. No PF-ERI values for the surrogate's coefficients or noise have been established.

## 6. The identity objective and its information limit

Let `Y=1` mean provider-reference SAME. The fixed matcher proposes `h_M=1[s_M>=tau_M]`. A policy accepts its proposal or abstains; it does not relabel it. Let `A_S` and `A_D` denote acceptance of SAME and DIFFERENT. Let `P_w` be the probability law of the frozen weighted benchmark mixture, with expectation `E_w`. Under that same target law, the PRD objective is

$$
\max\ C=\mathbb E_w[A_S+A_D],\qquad
\frac{\mathbb E_w[A_S\mathbf1(Y=0)]}{\mathbb E_w[A_S]}\le\epsilon_{\mathrm{FM}},\qquad
\frac{\mathbb E_w[A_D\mathbf1(Y=1)]}{\mathbb E_w[A_D]}\le\epsilon_{\mathrm{FS}}.
$$

Zero accepted support makes a risk unsupported. The PRD also requires class support, true-class coverage, failure accounting and dependence-aware uncertainty; these are not relaxed here. Component usability is neither SAME nor an M-error probability. The policy must use separately produced predictions, with fitting/calibration roles and policy-visible fields declared in the PRD.

### Proposition 6: no new inference information or guaranteed identity gain

Condition on fixed trained parameters and the same admitted inference information `X`. Assume the feasible families being compared are nonempty; otherwise report no supported operating point. If `E=e(X)`, every policy `a(s_M,h_M,E(X))` is also a function of `X`. Therefore its family of feasible acceptance rules is contained in the unrestricted full-input family, and

$$
\mathcal A_E\subseteq\mathcal A_X,\qquad C_E^*\le C_X^*.
$$

**Proof.** Compose any E policy with `e`. It has the identical acceptance event, risk numerators, denominators and support on every input. Thus every feasible E rule has a feasible full-input counterpart of equal coverage; taking suprema yields the inequality. Both families must use the same reference/input condition, permitted randomization and operating constraints. QED.

This is a population-oracle bound, not a claim that a finite learned risk control attains that oracle. It also does not make the current mean/absolute-difference pair representation universal. The defensible hypothesis is finite-resource learning benefit. Even perfect evidence can fail to separate M errors; better concept prediction alone does not establish better two-risk coverage.

### 6.1 Fixed-matcher error supervision and proper probability learning

The following is classical statistical support for the proposed direct-risk verifier, not the algorithmic novelty. [Franc, Prusa and Voracek, JMLR 2023](https://jmlr.org/papers/v24/21-0048.html), Sections 2.2-2.4 and 3.3, characterize conditional-risk selection and loss regression for a fixed classifier. The logarithmic-loss argument below is a specialization of [proper scoring rules](https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf). Every statement conditions on fixed trained parameters and the declared population; none establishes its premises for PF-ERI.

Let `H=h_M(X)` and `Z=1[H!=Y]`. For an admitted proposal class `c` with positive probability, write `E_c[.] = E_w[. | H=c]` and `Pr_c(.) = Pr_w(. | H=c)` for conditional expectation and probability under that target law. Let `F` contain the information available to the verifier and define

$$
\eta_c(F)=\Pr_w(Z=1\mid F,H=c).
$$

A randomized acceptance function `a(F)` lies in `[0,1]`; its randomizer is independent of `Z` given `F,H`. Its class coverage is `kappa=E_c[a]>0`, and its accepted-label risk is

$$
R_c(a)=\frac{\mathbb E_c[Za]}{\kappa}
      =\frac{\mathbb E_c[\eta_c a]}{\kappa}.
$$

Thus eligible identity labels and the frozen M proposal define the error target directly. They do not define visibility, detail, anatomical side or extent. The theorem concerns provider-reference identity error; correctness of that reference is an additional scientific premise. Technical failures and their raw-population coverage remain separately accounted under the PRD.

For a probability predictor `r(F)`, population Bernoulli cross-entropy satisfies

$$
\mathcal L_c(r)=H(Z\mid F,H=c)
+\mathbb E_c\!\left[\mathrm{KL}(\mathrm{Ber}(\eta_c)\Vert\mathrm{Ber}(r))\right].
$$

**Proof.** Condition on `F,H=c`, add and subtract the Bernoulli entropy, then integrate. Nonnegative KL establishes that the unrestricted population minimizer is `r=eta_c` almost surely. Endpoint probabilities use the usual continuous/infinite-loss conventions. QED.

This supports BCE as a probability-learning baseline, not a finite-sample superiority claim for BCE, a particular network, or its empirical training loss. Hard-negative mining or outcome balancing can change the sampled conditional error probability. The displayed target remains the evaluation-population posterior only with an appropriate sampling relation; an unknown sampling process cannot be repaired by an invented class weight. Calibration needs its separately declared population and roles.

**Proposed fixed-offset linear diagnostic.** The [score-anchored relation-screen proposal](pferi.md#proposed-score-anchored-relation-screen) keeps the original fixed-M error target. Within one training fold, let `o_i` be its score-only risk logit fitted exclusively on the same inner-FIT role and then frozen; let `phi_i` be its endpoint-symmetric relation vector with fold-weighted FIT-only moments. For proposal `c_i`, fit only `beta_c` with no residual intercept:

$$
z_i=o_i+\beta_{c_i}^{\mathsf T}\phi_i,\qquad
J(\beta)=\frac{1}{W}\sum_i w_i\left[\log(1+e^{z_i})-Z_i z_i\right]
+\frac{\lambda}{2}\sum_{c=0}^1\lVert\beta_c\rVert_2^2,
\quad W=\sum_i w_i,\quad\lambda=10^{-3}.
$$

The implementation must evaluate this loss stably with the existing BCE-with-logits primitive. With fixed finite offsets/features and positive weights, its Hessian is a positive-semidefinite weighted logistic Hessian plus `lambda * I`, so the correction objective is lambda-strongly convex and coercive, with a unique minimizer even when coordinates are redundant. At `beta=0` it exactly reproduces the anchor, and its added penalty is zero. Thus an exact minimizer's unregularized training BCE cannot exceed the anchor's training BCE; **no analogous held-out risk/BCE inequality follows**. The anchor itself has unpenalized intercepts, so this strong-convexity statement applies to the fixed-offset correction only. The proposal's finite stationarity/iteration checks are numerical diagnostics, not exact LP certificates or a statistical guarantee.

For a check fold/proposal with mass `W_k,c`, the fixed coverage rule accepts expected mass `q*W_k,c`. Summing its expected error mass across folds gives `sum_k E_k / sum_k(q*W_k,c)`. This compares the same within-fold coverage across separately fitted fold models without assuming their raw logits are comparable. It evaluates a grouped training procedure on exposed development data; selecting no hyperparameter on these predictions avoids one selection-reuse problem but does not turn them into an independent confirmation sample. The jointly changed representation and decoder do not identify the cause of the earlier neural failure, add Bayes information to the common inputs, or establish evidence semantics.

### 6.2 Optimal selection under the two accepted-label risks

At any fixed class coverage `0<kappa<=1`, choose `t` such that

$$
\Pr_c(\eta_c<t)\le\kappa\le\Pr_c(\eta_c\le t).
$$

The optimal rule accepts below `t`, rejects above `t`, and accepts fraction `gamma` on the atom at `t`, where `gamma` supplies exactly the remaining coverage. If there is no atom, the boundary fraction is immaterial. Let `a_*` denote this rule. For every competing `a` with `E_c[a]=kappa`,

$$
\mathbb E_c[\eta_c(a-a_*)]
=\mathbb E_c[(\eta_c-t)(a-a_*)]\ge0.
$$

**Proof.** Below `t`, `a-a_*<=0` and `eta_c-t<0`; above `t`, both factors are nonnegative; the product is zero at equality. The constant term cancels because both rules have equal coverage. QED.

If `Q_c` is the generalized quantile of `eta_c`, the minimum selective risk is therefore

$$
R_c^*(\kappa)=\frac1\kappa\int_0^\kappa Q_c(u)\,du.
$$

This lower-tail average is nondecreasing in `kappa`. The class-wise maximum feasible coverage is the supremum of positive `kappa` satisfying `R_c^*(kappa)<=epsilon_c`; if that set is empty, there is no supported positive-coverage operating point. Risk at zero accepted support is undefined, not zero.

If both classes admit positive feasible support and the displayed two risks are the only constraints, SAME and DIFFERENT can be optimized separately, and total accepted coverage is `sum_c Pr_w(H=c) kappa_c`. If either class lacks positive feasible support, the required joint operating point is unsupported. Extra subgroup or coverage constraints may change the optimal rule. This is a stratum-wise application of classical reject-option theory, not proof that a learned score knows the posterior or that either class has sufficient calibration support.

For a descriptive curve under a finite weighted empirical mixture, the same boundary randomizer permits comparison at a common class coverage without ordering equal scores by their labels. Let adjacent whole-score-group endpoints have coverages `a<b` and accepted error masses `N_a,N_b`, measured relative to the class's total weight. For `a<kappa<=b`, independently accept the boundary group with probability `gamma=(kappa-a)/(b-a)`. Then

$$
R_c(\kappa)=\frac{N_a+\gamma(N_b-N_a)}{\kappa}.
$$

**Justification.** Linearity of expectation gives accepted mass `a+gamma(b-a)=kappa` and error mass `N_a+gamma(N_b-N_a)`. Their ratio is the conditional error under the empirical mixture and independent randomizer. At the origin use `N_0=0`; its risk remains undefined. For one completely tied group, risk is constant at the class's empirical error rate at every positive coverage. The formula is not the expectation of a finite realized error ratio and supplies no confidence bound or deployment calibration. An average over a nominated finite coverage grid is a development selection rule, not optimality over all coverages or proof of benefit at a specified pair of risk limits.

### 6.3 How probability error can affect selective risk

Let `a_r` minimize `E_c[r a]` at fixed coverage `kappa`, with fractional ties allowed, and let `a_*` be the true-posterior optimum at the same coverage. Define the **class-conditional population** excess BCE in natural-log units,

$$
D_c=\mathbb E_c[\mathrm{KL}(\mathrm{Ber}(\eta_c)\Vert\mathrm{Ber}(r))]<\infty.
$$

Then

$$
0\le R_c(a_r)-R_c^*(\kappa)\le\sqrt{D_c/\kappa}.
$$

**Proof.** Estimated-score optimality gives `E_c[r(a_r-a_*)]<=0`. For Bernoulli KL, its second derivative with respect to the first probability is `1/[p(1-p)]>=4`, while its value and first derivative vanish at `p=r`; hence `KL(Ber(p)||Ber(r))>=2(p-r)^2`, with endpoints by continuity. By Cauchy-Schwarz and `(a_r-a_*)^2<=a_r+a_*`,

$$
\begin{aligned}
\mathbb E_c[\eta_c(a_r-a_*)]
&\le\mathbb E_c[(\eta_c-r)(a_r-a_*)]\\
&\le\sqrt{(D_c/2)(2\kappa)}=\sqrt{D_c\kappa}.
\end{aligned}
$$

Divide by the common positive coverage. QED. If an independently justified bound `ess sup |eta_c-r|<=e_c` is available, the same decomposition instead gives regret at most `2e_c`.

These are population fixed-coverage bounds, not confidence intervals or maximum-coverage guarantees. Empirical BCE does not supply `D_c`. Even a known pooled population excess `D` only implies `D_c<=D/Pr_w(H=c)`, potentially a loose bound for a rare proposal class; a good pooled average need not establish useful class-specific accuracy. Useful constrained coverage also requires slack relative to the risk frontier. For example, if every input has true risk `epsilon_c` but its estimated risk is `epsilon_c+e_c`, an arbitrarily small positive estimation error changes the estimated feasible positive-coverage set from all inputs to none when no slack is allowed.

### 6.4 Additional information is not an operating-point gain

For baseline features `V` and added local information `T`, applying Proposition 4's conditional-entropy identity to `Z` gives the unrestricted Bayes BCE reduction

$$
\inf_r\mathcal L_c(r(V))-\inf_r\mathcal L_c(r(V,T))
=I(Z;T\mid V,H=c)\ge0.
$$

A richer oracle can always ignore `T`, so its feasible coverage cannot decrease under identical constraints. Strictly positive information, however, need not improve coverage at the chosen error limit. Within one proposal class, let `V` groups have masses `(1/2,1/4,1/4)` and error posteriors `(0,1/5,4/5)`. Let `T` refine only the last group into equally likely posteriors `7/10` and `9/10`. Strict concavity of binary entropy gives positive conditional information. At `epsilon_c=1/20`, both oracles accept the first group and mass `1/6` of the second: coverage is exactly `2/3` and risk `1/20`. The refined high-risk group remains above the operating boundary, so it creates no coverage gain.

Even lower BCE between two estimated models need not improve their score ordering. For two equally likely inputs with true risks `(0.4,0.6)`, estimated scores `(0.1,0.9)` have BCE approximately `0.98425` nats and the correct order. Scores `(0.59,0.41)` improve BCE to approximately `0.74601` but reverse that order. At risk limit `0.45`, lower-score thresholding of the first score permits coverage `2/3`; no positive threshold-prefix coverage of the second is feasible. These are mathematical examples, not PF-ERI observations or claims about a separately recalibrated score.

Finally, if the proposed ambiguity summary `B=f(F)` is deterministic at fixed upstream parameters, `I(Z;B|F,H=c)=0`. Proposition 6 already proves the corresponding oracle policy-family inclusion. An advantage over a matched full-input risk network must therefore be a finite-data, finite-capacity, optimization or computation benefit. The summary cannot be credited with new information that its full-input comparator already possesses. Nor does this argument permit replacing a geometry cost by an identity-trained matching cost while continuing to interpret it as anatomy.

### 6.5 Finite calibration and the remaining uncertainty

For a simple sufficient calibration construction, freeze a finite family of candidate acceptance rules **independently of** a calibration sample drawn i.i.d. from the same target mixture `P_w`, with independent per-example randomizers if a rule is randomized. For each class/rule with positive accepted support, use its accepted calibration decisions to form a one-sided binomial upper confidence bound for its conditional error. Give all `K` class/rule tests error allocation `delta/K`. A union bound then makes every reported upper bound valid simultaneously with probability at least `1-delta`; selecting only rules whose bounds satisfy their respective `epsilon_c` preserves that joint statement. A missing positive-support rule for either class yields no supported joint operating point.

**Justification.** For a fixed rule under the stated sampling assumptions, accepted errors conditional on their count have the binomial law with that rule's accepted-label error probability. Each exact upper bound fails with probability at most its allocated error. The probability that any of the finite fixed family fails is at most the sum of those allocations. Adaptive threshold families require a separately justified construction, rather than counting the thresholds tried after seeing calibration outcomes. [Learn then Test](https://arxiv.org/html/2110.01052v5), Sections 1.1, 2.1-2.4 and 3.2, provides more general selection-aware procedures; this elementary construction is not a new calibration algorithm.

This does not admit PF-ERI calibration today. Reused images, identities and encounters do not become independent trials by enumerating pair edges. Weighted or stratified rows sampled from another law are not automatically i.i.d. draws from `P_w`; fractional weighted counts cannot be inserted into the binomial construction. Sampling/deployment shift, incorrect identity references, insufficient accepted error support and unqualified anatomical costs remain separate premises. The existing binomial planning examples in the [PRD](pferi.md#how-many-pairs-are-actually-required) are conditional calculations, not measured effective sample sizes. Exact LP support endpoints certify a supplied optimization problem; their anatomical interpretation still requires the true-plan membership premises in Proposition 7. Neither numerical tightness nor calibration vocabulary supplies those premises.

### 6.6 Factorized annotation units and pair-incidence weighting

This is a proposed supervision-accounting condition, not a result of a new fit. The six outputs retain their current definitions. Visibility is image-local; detail is local to one image and its fixed assessed region. A qualified observation may therefore be stored once at its image/input/channel/rubric key, with a region/version key added for detail, then referenced by multiple pairs. This does not merge conflicting assessors, different image versions, different rectangles or unresolved source judgments. Pair-page judgments are not automatically certified as partner-independent references.

With `n` distinct images, `m` nominated pairs, and one fixed reference region per image, the four unary answer positions in every pair number `4m`, whereas the visibility/detail keys number at most `2n`. For the existing 288-image / 3,840-pair scale, these are 15,360 positions versus at most 576 keys: a factor of `80/3` in repeated positions. This is arithmetic under the fixed-region condition, not a new annotation allocation, 576 qualified labels, an annotation-time saving, or permission to reuse TUNE for fitting. Region annotation, side and pairwise extent still have separate costs. Conditional detail may have fewer eligible keys.

**Exact incidence identity.** Let `U` be the distinct observed unary keys, `I` their occurrences in a training pair table, and `d(u)>0` the number of occurrences of key `u`. At fixed parameters with the same deterministic local input and target, write its loss as `ell(u)`. Then

$$
\frac{1}{|U|}\sum_{i\in I}\frac{\ell(u_i)}{d(u_i)}
=\frac{1}{|U|}\sum_{u\in U}\ell(u).
$$

**Proof.** Group occurrences by `u`; its `d(u)` summands each contribute `ell(u)/d(u)`. Differentiation gives the same identity for gradients when the losses are differentiable. With independently sampled augmentation/dropout, only the expectation has this form, and only under the same local augmentation law. Partner-dependent regions or batch statistics invalidate the fixed-local-loss premise. A mini-batch implementation must also respect its sampling probabilities; normalizing inverse-degree weights afresh inside arbitrary mini-batches does not generally implement the displayed full-table objective. QED.

An unweighted pair average instead weights keys by graph degree. For losses `ell(a)=0`, `ell(b)=1` repeated respectively ten times and once, the unweighted pair-occurrence mean is `1/11`; the unique-key mean and incidence-corrected expression are `1/2`. Changing pair enumeration can therefore change unary training weight without creating a new annotation. Computing unary means directly over unique-key batches avoids that bookkeeping. The proposed full-E condition would use means over unique visibility and detail keys and over eligible side/extent relation keys, with type weights `(2,2,1,1)/6` when all types are supported. This preserves the aggregate unary-versus-pair type weights of six equally weighted slots, but generally changes the old pair-incidence objective. It must be elected as a new condition; the prior three-head and relation-screen runs and objectives remain unchanged. Supervision-matched controls must receive the same auxiliary information and weighting opportunity. Zero required-type support still blocks the declared complete condition.

Only justified relations may be composed. Two known, definition-compatible anatomical side labels `L/R` determine equal/opposite side, with source lineage retained. Missing or ambiguous absolute side does not determine the pair state: a relative side relation can still be identifiable jointly. Likewise, independently justified visible-support bounds can give sufficient extent witnesses as already specified in the PRD; sparse landmarks, a fitted mesh or a model's own bounds do not create independent photographic truth. Keep direct pair references for relations not established by valid composition. A nonempty intersection alone does not establish comparable broad extent.

These identities concern annotation reuse and a declared training objective. They neither create independent animals/pairs nor prove improved E accuracy, useful coverage or a finite-sample risk guarantee. Calibration and confirmation retain their separate sampling, reference and multiplicity requirements.

### 6.7 Auxiliary objectives do not identify evidence semantics

The accepted tensor cores supply training objectives, not an evidence reference. Two exact properties determine the next integration gate.

**Ranking offset.** For best-to-worst score rows, the implemented RankIQA loss is

$$
L_r(s)=\frac{1}{GL}\sum_{g=1}^{G}\sum_{i<j}[m-(s_{gi}-s_{gj})]_+.
$$

In real arithmetic, for any common offset `b`, `L_r(s+b)=L_r(s)`: the offset cancels from every difference. Floating-point rounding need not preserve equality for every representable offset. Thus this unbounded-score objective alone cannot determine an absolute threshold for a categorical detail state. The statement concerns this ranking constraint, not a jointly supervised/calibrated model. In particular, UNKNOWN is not an intermediate rank between YES and NO. The fixed tensor example `[[1,0,-2],[2,1.5,1]]`, margin 1, gives loss `1/6` both before and after adding 100 to every score (float32 evaluation: 0.1666666716337204).

**Bipath non-uniqueness on a common domain.** Write pixel mappings as `A(x)=x+f(x)` and `B(y)=y+g(y)`. W-bipath supervision constrains `B(A(x))` to the known synthetic mapping `W(x)`; direct supervision separately constrains the direct predictor to `W`. On a fixed region where every mapping is in view, an identity `W` has both solutions

$$
(f,g)=(0,0),\qquad (f,g)=(c,-c),
$$

for any admissible constant translation `c`. Both composed displacements are zero. In a 4-by-6 grid, take the identical 20-pixel domain consisting of columns 0 through 4 and all four rows, and `c=(1,0)`. Both paths stay in view on this 20-pixel domain, both direct predictions can be zero, and both direct and bipath squared-error losses are zero on exactly the same mask. This is not an effect of dropping different pixels. It shows that a fixed-triplet flow-consistency constraint does not uniquely identify the intermediate physical correspondence. It does not establish degeneracy of every shared image-conditioned model across random warps or refute WarpC's empirical results; image/data/model constraints can add information not supplied by this algebra alone.

These properties were checked using the accepted public tensor API and fixed synthetic tensors, without a model, real images, annotation or fit. Their role is to require distinct validation of relative quality, calibrated detail, point correspondence, broad anatomical extent and identity utility. Low auxiliary loss, pretrained benchmark performance and numerical transport certificates are not interchangeable evidence for those claims. A geometric same-scene matcher or a human-MOS predictor must be assessed against its own source task before transfer to cross-individual lynx anatomy or local marking readability. The PRD owns any subsequent bounded empirical election.

## 7. What constitutes proof of the proposed contribution

| Claim | Available support | Evidence still required |
|---|---|---|
| The selected partial-correspondence kernel computes the declared support interval | [Section 9](#9-selected-algorithm-support-bounds-under-correspondence-ambiguity), [kernel](../src/pferi/correspondence.py), and [analytical numerical tests](../tests/test_correspondence.py) | Qualified geometry costs and actual-region queries, independent aggregate references, and matched single-plan/strong-risk utility results |
| The supplied-region predictor obeys its stated information routes | Propositions 1-2; `RegionFactorizedEvidence`; [forward tests](../tests/test_evidence_model.py) | Real checkpoint/runtime and preprocessing verification in the admitted environment; learned semantic validity is separate |
| Partial targets, UNKNOWN and chunk weighting are handled correctly | Proposition 3; [target/loss code](../src/pferi/evidence.py); source-bound [saved development check](../outputs/m2/evidence_development/check.json) and tests | Qualified independent references, state/group support and an admitted fit; computation creates no new supervision |
| Restriction has a coherent statistical rationale | Proposition 4's conditional robustness and Proposition 5's exact surrogate boundary | Whether the relevant premises and useful benefit hold for actual evidence, representations and dependent pairs |
| The method is a distinct algorithmic contribution | Explicit region-conditioned claim and the closest-work comparison below | Scoped prior-art/implementation comparison and a useful distinction; priority is not established |
| Factorization improves evidence learning | No accepted PF-ERI performance result | Matched unrestricted evidence model, exact common regions and pair routes, independent component references and uncertainty |
| Evidence improves selective identity decisions | No accepted positive E utility result | Strong visual-risk and evidence-supervision-matched controls at both risk constraints, with declared costs and uncertainty |

The [PRD comparison contract](pferi.md#algorithm-contract-and-evidence-required-for-its-claims) owns the discriminating tests and advance/repair/stop criteria. A benefit over direct risk without a benefit over matched unrestricted evidence does not establish a factorization benefit. A component gain without useful coverage does not establish identity utility. Gains explained by extra visual inputs, labels, regularization opportunity or compute must be attributed accordingly. Insufficient state/group/error support is inconclusive; it is not repaired by counting reversed pairs or tuning until positive.

## 8. Closest work and the remaining distinction

This is a targeted comparison, not a systematic review or priority certificate. A publication's empirical claims remain scoped to its own tasks. Mathematical lemmas in this note do not distinguish PF-ERI from every method that could satisfy them.

| Primary work and inspected scope | Established overlap or counterevidence | Distinction PF-ERI must substantiate |
|---|---|---|
| [Relational Concept Bottleneck Models, NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/file/8deff86036ee6a73cda883dc7d2d6b07-Paper-Conference.pdf), sections 3.1-3.4, 4 and appendix A.1 | Relational concepts and subset-supervised atoms; image-pair Rock-Paper-Scissors uses unary hand-sign concepts for a pair outcome | This is a direct precedent for unary concepts feeding pair decisions. PF-ERI must substantiate the fixed-assessed-region input restriction, evidence semantics and separately checked fixed-M utility; unary/pair decomposition alone is insufficient |
| [DOT-CBM, CVPR 2025](https://arxiv.org/html/2505.07209), sections 3.1-3.5 and 4.1-4.3 | Optimal transport links visual patches and concepts, with region localization from concept-patch assignments | Region-linked concepts alone are insufficient. PF-ERI must support its actual-region target binding and two-photo evidence/decision distinction |
| [PAIR-X, arXiv v2, 2025](https://arxiv.org/html/2503.22881v2), abstract/introduction and indexed method/evaluation extracts | Intermediate-feature matching and relevance-based local explanations include animal re-identification pairs | Pairwise local explanations are prior art. The narrower PF-ERI question concerns separately supervised evidence validity and selective fixed-M decisions. Full method/PDF comparison remains incomplete |
| [Co-Attention for Conditioned Image Matching, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Wiles_Co-Attention_for_Conditioned_Image_Matching_CVPR_2021_paper.pdf), abstract and indexed sections 3.1-3.2 | Descriptors deliberately use the partner image; reverse processing and per-location distinctiveness are established | Partner context can be useful for correspondence. Restricting unary evidence at a fixed assessed region must be justified for that different target. The full official PDF was not accessible in this check |
| [SuperGlue, CVPR 2020 / arXiv v2](https://arxiv.org/html/1911.11763v2), sections 3.1-3.3; [official implementation](https://github.com/magicleap/SuperGluePretrainedNetwork) | Graph attention predicts a partial assignment using optimal transport and a dustbin for unmatched points; supervision uses transformations/depth/poses or homographies | Partial correspondence and a no-match mechanism are not new. PF-ERI's current component judgments are not point-correspondence targets, and different animals need anatomical rather than same-physical-point correspondence |
| [LightGlue, ICCV 2023 / arXiv v1](https://arxiv.org/html/2306.13643v1), sections 3.2-3.5; [official implementation and training interface](https://github.com/cvg/LightGlue) | Separates pair similarity from point matchability, predicts partial assignments and adapts computation; correspondence supervision uses two-view transformations | Combining similarity and matchability is not a distinguishing mechanism. Its matchability concerns corresponding physical points, not an independently established anatomical/readability state across different animals |
| [Concept Bottleneck Models, ICML 2020](https://proceedings.mlr.press/v119/koh20a/koh20a.pdf), concept supervision and independent/sequential/joint fitting | Supervised concepts and staged downstream prediction already exist | Actual-region semantics and component-specific admissible inputs must add useful evidence beyond a generic concept bottleneck |
| [KVM-MN, AAAI 2019](https://ojs.aaai.org/index.php/AAAI/article/view/4959/4832), multi-head co-attention | Learned local pair comparison already exists | The proposed unary constraint deliberately removes partner access at a fixed assessed region; its benefit requires a matched comparison |
| [Neural Motifs, CVPR 2018](https://arxiv.org/html/1711.06640), sections 2 and 4-6 | Objects/relations are decomposed, and global context helps on Visual Genome | Decomposition is not novel, and restrictions can discard useful context; PF-ERI must justify them from target semantics and evidence |
| [Hastie et al., arXiv v5 / Annals of Statistics](https://arxiv.org/html/1903.08560v5), sections 2.1-2.4 and 5.1 | Estimation variance and omitted-signal tradeoffs are standard | Proposition 5 is explanatory groundwork, not the proposed algorithmic novelty or a neural-classifier guarantee |

The additional closest-work retrieval inspected four original methods on 2026-10-28. Representative executed queries were `"relational concept bottleneck" model`, `concept bottleneck relational reasoning object relations pairwise` and `"pairwise" concept bottleneck verification similarity`; follow-up queries targeted the named methods and sections. DOT-CBM was read in arXiv v1 (2025-05-12), and PAIR-X in v2 (2025-08-04) with the limits below. R-CBM and DOT-CBM method sections were inspected; PAIR-X and conditioned-image-matching method details have the stated extraction/access limits. Related source records remain in [the existing research inventory](../sources/pferi_strategy_research.json). This is not an implementation-equivalence audit or an exhaustive search.

The selected claim should be described as: **we investigate support bounds over cost-plausible partial anatomical correspondences, and test whether accounting for alignment ambiguity improves region-bound evidence and fixed-matcher selective coverage under matched resources**. The unary information restriction remains a supporting design principle. Replace this conditional wording with a positive scientific claim only when the corresponding evidence exists.

## 9. Selected algorithm: support bounds under correspondence ambiguity

### 9.1 Research problem and mechanism

The computational question is whether a high evidence-support score is an artifact of selecting one convenient alignment when other almost equally plausible alignments support a different conclusion. The existing candidate method retains a set of cost-plausible partial correspondences and queries its minimum and maximum support for the actual regions. It therefore represents the dependence of the evidence assessment on the alignment choice.

The mechanism has three distinct objects: an estimated semantic/geometric cost matrix, a cost-plausible correspondence set with explicit unmatched capacity, and an evidence query on that set. Construct the set without optimizing it for the query, an identity label or M's error. This separation prevents query-specific selection from defining its own favorable alignment set; it does not certify that the underlying costs describe anatomy correctly.

This is a concrete algorithmic proposal, not a claim that partial matching or robust optimization is new. [SuperGlue, sections 3.2-3.3](https://arxiv.org/html/1911.11763v2), already uses partial assignment with unmatched points; [LightGlue, sections 3.2-3.4](https://arxiv.org/html/2306.13643v1), already separates similarity and matchability. [OT-DRO with trainable ambiguity sets, sections 4.1-4.2](https://arxiv.org/html/2509.12689v1), studies robust decisions over uncertain distributions and warns about excessive conservatism. Here the uncertainty set contains near-optimal spatial correspondence plans for a fixed image pair, and the queried quantity is region-bound evidence support. This distinguishes the proposed object and test from those inspected formulations; it is not an exhaustive novelty certificate or a general superiority claim.

### 9.2 Variables and partial correspondence objective

For `n` source cells and `m` target cells, let

$$
C\in\mathbb R_{\ge0}^{n\times m},\quad
W\in[0,1]^{n\times m},\quad
a\in\mathbb R_{\ge0}^{n},\quad b\in\mathbb R_{\ge0}^{m}.
$$

All values are finite, and matrix dimensions are nonempty. `C_ij` is an estimated cost of assigning the two cells; `W_ij` is the evidence-support query, not a training target or an identity similarity. `a,b` bound the support mass a cell can contribute. Their totals need not agree; no implicit renormalization is performed. Define

$$
\mathcal K=\{P\ge0:P\mathbf1\le a,\ P^\top\mathbf1\le b\},\quad
A=\mathbf1^\top a,\quad B=\mathbf1^\top b,\quad M=\min(A,B).
$$

For an explicit rejection cost `rho>0`, minimize

$$
J_C(P)=\langle C,P\rangle+
\rho\big(A+B-2\lVert P\rVert_1\big),\qquad
j_* =\min_{P\in\mathcal K}J_C(P).
$$

The unmatched source/target mass is charged separately. Moving one unit between cells avoids two units of rejection charge. Thus a pair cost of `2rho` is the break-even point, not a learned semantic-state threshold. With `D=C-2rho`, the first LP minimizes `<D,P>` over `K`; add `rho(A+B)` to obtain `j_*`.

**Rejection-price sanity boundary.** If `2rho<min(C)`, every reduced cost is positive and the zero plan is the unique optimum. If `2rho>max(C)` and every cell pair is available, every optimum has mass `M=min(A,B)`: any plan below `M` has a row and column with unused capacity, and augmenting their edge decreases cost. Equality can create ties. These are exact optimizer statements; a positive ambiguity budget can still admit plans with other masses. For the [saved one-pair costs](../outputs/m2/correspondence_input/report.json), the corresponding strict cutoffs are approximately `rho<0.2342899021` and `rho>0.9521123779`. Copying the synthetic examples' `rho=1` would therefore force maximum-mass optimal matching for these coefficients. No such control was selected or LP run in that report. The cutoffs diagnose the objective; they neither calibrate anatomy nor justify selecting a convenient price from this exposed pair. Stored float capacities are balanced only to rounding, so the precise maximum is `min(sum(a),sum(b))`, approximately one.

For a declared ambiguity budget `delta>=0`, define

$$
\mathcal U_\delta(C)=\{P\in\mathcal K:J_C(P)\le j_*+\delta\},
$$

and compute

$$
\boxed{L_\delta(W)=\min_{P\in\mathcal U_\delta(C)}\langle W,P\rangle,
\qquad U_\delta(W)=\max_{P\in\mathcal U_\delta(C)}\langle W,P\rangle.}
$$

An optimal geometry plan alone gives the baseline `s_*=<W,P_*>`. The proposed representation is the two endpoints and their gap, alongside the declared region/input condition. Cost ties can give different baseline scores even when `delta=0`. The interval describes all allowed plans rather than a solver's arbitrary tie choice.

### 9.3 Region queries and separation from readable detail

One concrete query is `W_ij=r_i^a r_j^b`, where `r` is the fixed membership of a cell in the region actually judged. It asks how much cost-plausible correspondence connects those two regions. Keep full-image cost construction independent of that query; the region does not retrospectively select a more favorable geometry hypothesis. Fractional cell membership can encode measured region/cell overlap when its computation is declared; the product remains a support query, not a probability or a specification of within-cell correspondence. Feature-grid support mass is not automatically physical skin area or an anatomical extent percentage.

**Coarse-cell mixing counterexample.** With one cell per image, `a=b=1`, `C=0`, `rho=1`, `delta=0` and both region fractions `1/2`, the unique coarse plan has mass one and the product query has the exact interval `[1/4,1/4]`. Splitting each cell into region/non-region capacities `(1/2,1/2)` instead permits couplings `Q=[[t,1/2-t],[1/2-t,t]]`, `0<=t<=1/2`, at the same inherited coarse cost. Their region-to-region mass spans `[0,1/2]`. Thus zero alignment uncertainty in the product score does not establish zero uncertainty about within-cell regional allocation. This is a limitation of interpretation and representation, not a violation of the declared product-query implementation. The saved real pair makes the issue relevant: A's raster ROI covers 7.8575% of its crop across four partial cells with no full cell; B covers 28.1060% across eight partial cells and one full cell. These are delivered pixel fractions, not physical or anatomical overlap measurements.

**Implemented allocation-aware numerical query.** Preserve the product score as its existing API. `screened_region_allocation_evidence` supplies a separate bound with flows `Q_ij^{uv}>=0`, where `u,v` denote region/non-region membership. Use capacities `a_i r_i^u` and `b_j r_j^v`, with `r_i^1=r_i`, `r_i^0=1-r_i`, and project `P_ij=sum_uv Q_ij^{uv}`. Keep the same coarse cost `C_ij` for all four flags and the same cost budget; query `sum_ij Q_ij^{11}`. Its companion `verify_screened_region_allocation_evidence` reuses the solver-free witness checks. This adds allocation uncertainty without claiming new visual information or fitting child costs from coarse labels; it does not replace existing product-query callers or admit a trained evidence head.

The projection is exactly `K`: every lifted flow projects to a feasible coarse plan; conversely every `P in K` has the feasible product lift `Q_ij^{uv}=P_ij r_i^u r_j^v`. Projection preserves cost, so the geometry optimum and its near-optimal coarse set are unchanged. The product lift's regional mass is precisely `<W,P>`, hence the lifted extrema enclose the mathematical product-score interval, subject to the float-weight distinction below. This is a standard coupling construction, not a priority or anatomical-validity claim. It only represents ignorance under inherited coarse costs. Actual anatomy, readable detail, capacity meaning and true-plan budget membership remain unproved; copied costs cannot recover lost spatial features. Synthetic one-/two-cell checks and the existing source-fixture connection exercise this interface without another encoder pass.

**Numerical contract for the admitted implementation.** Treat the validated float64 costs, capacities and fractions as exact rational coefficients. Form each child capacity as the rational product `a_i r_i` or `a_i(1-r_i)`, not a rounded float64 product; its two-child sum is then exactly `a_i`, even when the products need more precision than float64 can represent. The LP backend uses floating projections only to obtain candidates and multipliers. The existing rational feasibility and Lagrangian checks certify the exact split problem, with the cost gap and outward bounds retained. Child indices are cell-major, non-region then region; all four child edges inherit the same coarse cost. These exact-input coefficients still approximate the original integer-pixel ratios; the certificate does not erase upstream geometric rounding or validate anatomy.

The enclosure proof uses `W_exact,ij=r_i r_j` in rational arithmetic. If the old query instead supplies independently rounded `W_float=np.outer(r_a,r_b)`, its score differs from that exact product by at most `M max_ij |W_float,ij-W_exact,ij|` on every feasible plan, where `M=min(sum a,sum b)`. The same bound applies to its interval endpoints. Binary and exactly represented dyadic products need no such allowance. Do not claim bit-for-bit containment of arbitrary rounded product scores, or compare two loose outer certificates as if either were an exact endpoint. Zero/full regions, unequal marginal totals, rejected mass, partial-cell allocation and solver-free witness checks are executable acceptance cases; no photographic control is selected by them.

**Capacity-only control and sharp envelope.** Interval width alone cannot establish that visual correspondence identifies unreliable evidence. Write `A=sum_i a_i`, `B=sum_j b_j`, `R_a=sum_i a_i r_i` and `R_b=sum_j b_j r_j`. Ignore all costs and retain only upper marginal capacities and a feasible total transported-mass interval `0<=t_lo<=t_hi<=min(A,B)`. Over the full bipartite child graph the sharp regional-mass envelope is

$$
[L_{cap},U_{cap}]=[\max(0,t_{lo}-(A-R_a)-(B-R_b)),\ \min(t_{hi},R_a,R_b)].
$$

**Proof and attainability.** Fix total mass `t`. The matched regional marginals can range over `u in [max(0,t-(A-R_a)),min(t,R_a)]` and `v in [max(0,t-(B-R_b)),min(t,R_b)]`. Given `u,v`, a nonnegative two-by-two flag table with region-to-region entry `x` exists exactly when `max(0,u+v-t)<=x<=min(u,v)`. Choosing both marginal lower endpoints attains `max(0,t-(A-R_a)-(B-R_b))`; choosing both upper endpoints attains `min(t,R_a,R_b)`. Distribute each flag-table entry among its original cells proportionally to the corresponding flag capacities; zero-capacity groups have zero flow and need no division. This satisfies every original child capacity. Both endpoint expressions are nondecreasing in `t`, so their union over the feasible mass interval has the displayed endpoints, attained at `t_lo` and `t_hi`. Convexity supplies intermediate values. QED.

This standard marginal-capacity control requires no image, cost matrix, identity or categorical judgment. A mass range derived from the same geometry condition can preserve rejection information while removing spatial cost restrictions; if that range is only certified from outside, the resulting capacity envelope is itself an outer control. Actual exact geometry-constrained extrema lie inside the control when its mass interval covers the actual feasible masses; two reported outer certificates need not be nested. Matching the capacity envelope does not establish a useful visual mechanism, and narrowing it does not establish anatomical correctness. Evaluate both alternatives, along with the point-plan and learned-risk controls. This is a safeguard against size/rejection confounding, not an additional novelty claim or authorization for a real-cost parameter search.

**Reference target boundary.** PF-ERI's primary relation remains comparable anatomical surface/extent for the supplied regions, conditional on visibility and same side. It does not require the same marking to correspond across different individuals. Independently qualified region-pair judgments can test this relation; dense landmarks become necessary only for a separate claim about individual predicted matches. For comparison, [SCOT, Sections 3.3 and 4.1](https://conferences.computer.org/cvpr/pdfs/CVPR2020-1XMljIyuXWg2zC9bnL19Tw/716800e462/716800e462.pdf) selects representations on validation PCK and evaluates predicted against ground-truth keypoints. Its numerical settings and pointwise reference requirement do not automatically transfer to the regional PF-ERI target. Current retained rectangles and applicable YES observations neither supply independent negative extent examples nor certify a true-plan cost budget. Treat interval outputs as predictive features under a future qualified component evaluation; do not advertise a real-world anatomical guarantee from the optimization certificate.

A readability-weighted query would additionally require qualified per-cell readability estimates. Existing region-level detail answers do not label every cell, so the first kernel does not invent those values. Retain the existing image/region detail heads separately. A constant region-level readability factor would only scale this interval and add no spatial information. Likewise, `W=1` queries total matched mass: it cannot expose different alignments with the same mass. A meaningful region query is therefore essential when studying spatial ambiguity.

The intended aggregate extent classifier can use `[L,U,U-L]` and the prospectively admitted geometry/context features as internal evidence inputs, trained with the existing conditional component CE. No raw interval is silently added to the identity policy. No threshold on `L`, `U` or the gap is declared equivalent to extent YES/NO/UNKNOWN. The supplied-region baseline, source masks and categorical meanings remain intact.

### 9.4 Three-LP algorithm and computation

```text
Input: finite C>=0, W in [0,1], capacities a,b>=0, rho>0, delta>=0.
1. Validate dimensions, values and scalar controls; retain the supplied mass units.
2. Form D=C-2rho and the row/column capacity inequalities.
3. Solve min <D,P> on K, obtaining z_* and one optimizer P_*.
4. Append the inequality <D,P> <= z_*+delta.
5. Solve min <W,P> with that constraint, obtaining L and P_minus.
6. Solve min <-W,P> with that constraint, obtaining U and P_plus by negating value.
7. Return j_*=rho(A+B)+z_*, the baseline support, interval and endpoint plans.
   Propagate an unsuccessful LP solve; do not substitute a categorical answer.
```

Each LP has `nm` variables. The first has `n+m` marginal inequalities; each endpoint adds one budget inequality. Use the standard HiGHS backend through [SciPy linprog](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html), with sparse marginal constraints. This is an exact LP formulation evaluated to numerical solver tolerances, not an exact-arithmetic or large-scale real-time performance claim. The kernel explicitly uses the [HiGHS default primal feasibility tolerance](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html) of 1e-7. It rejects a positive ambiguity budget if adding it to the float64 optimum loses the increment or distorts it beyond that numerical allowance. This tolerance is a solver precision limit, not an anatomical threshold or experimental risk target. The implementation belongs in [the correspondence kernel](../src/pferi/correspondence.py), with [numerical contract tests](../tests/test_correspondence.py). There is no differentiable PyTorch transport layer or automatic anatomical frontend in this scope.

### 9.5 Guarantees and proofs

**Proposition 7: existence, bounds and conditional interpretation.** The ambiguity set is nonempty and compact, and both endpoints are attained. Every geometry minimizer `P_*` satisfies

$$
0\le L\le\langle W,P_*\rangle\le U\le M.
$$

**Proof.** Zero is feasible in `K`. Marginal constraints imply `sum(P)<=M`, so `K` is closed and bounded in finite dimension. A continuous linear objective attains its minimum. Its minimizer is in `U_delta` for `delta>=0`; this is a closed subset of compact `K`. Endpoint linear objectives therefore attain extrema. Nonnegative support, `W<=1`, and membership give the stated bounds. QED.

If an actual anatomical correspondence `P_true` is feasible and satisfies `J_C(P_true)<=j_*+delta`, then its queried support lies in `[L,U]` by membership. No probability level has been established for that premise: the bracket is conditional, not a statistical confidence interval. Incorrect costs or an unjustified budget can exclude the true plan. An interval of zero is not by itself a semantic NO or DIFFERENT.

**Proposition 8: swap and cost-unit consistency.** Transpose `C,W,P` and exchange `a,b`; the interval is unchanged. Multiplying `C,rho,delta` by the same `k>0` also preserves the interval and optimizer sets.

**Proof.** Transposition is a bijection preserving marginal inequalities, cost and support. Positive joint scaling multiplies all cost comparisons by `k` and leaves the feasible near-optimal set identical. QED. With ties, a solver need not return the same representative optimizer after either transformation; the claims concern intervals and optimizer sets.

**Proposition 9: ambiguity monotonicity and evidence-score stability.** For `delta_1<=delta_2`,

$$
L_{\delta_1}\ge L_{\delta_2},\qquad U_{\delta_1}\le U_{\delta_2}.
$$

For fixed ambiguity set and two score matrices,

$$
|L(W)-L(W')|\le M\lVert W-W'\rVert_\infty,\qquad
|U(W)-U(W')|\le M\lVert W-W'\rVert_\infty.
$$

**Proof.** Increasing the budget nests the feasible sets, lowering a minimum and raising a maximum. For every feasible plan, `|<W-W',P>|<=||W-W'||_infinity sum(P)<=M||W-W'||_infinity`. Apply this uniform bound to minima and maxima over the same set. QED.

**Proposition 10: explicit tolerance for cost perturbations.** Keep capacities and rejection cost fixed. If `||C-C'||_infinity<=eta`, then

$$
|j_*(C)-j_*(C')|\le\eta M,\qquad
\mathcal U_\delta(C)\subseteq\mathcal U_{\delta+2\eta M}(C').
$$

**Proof.** Every feasible objective changes by at most `eta M`, which bounds the change of its minimum. For `P` in the first set,

$$
J_{C'}(P)\le J_C(P)+\eta M
\le j_*(C)+\delta+\eta M
\le j_*(C')+\delta+2\eta M.
$$

This proves inclusion. QED. The result does not give same-budget endpoint continuity or a measured value of `eta` for photographs.

**Proposition 11: dual formulation and a route to numerical certificates.** Let `z_*=j_*-rho(A+B)` and `beta=z_*+delta`. Then

$$
L=\max_{u,v,t\ge0}-a^\top u-b^\top v-\beta t
\quad\text{s.t.}\quad W_{ij}+u_i+v_j+tD_{ij}\ge0.
$$

The upper endpoint is the negative lower-endpoint problem with `-W`:

$$
U=\min_{u,v,t\ge0}a^\top u+b^\top v+\beta t
\quad\text{s.t.}\quad -W_{ij}+u_i+v_j+tD_{ij}\ge0.
$$

**Proof.** Add nonnegative multipliers for the row, column and cost-budget inequalities to the lower-endpoint Lagrangian. Its coefficient on `P_ij` is `W_ij+u_i+v_j+tD_ij`. The infimum over nonnegative `P` is finite exactly when all coefficients are nonnegative, leaving the displayed dual objective. Finite-dimensional LP strong duality applies because the primal is feasible and bounded. Apply the same argument to `-W` for the upper endpoint. QED. These duals justify a numerical certification route; the initial API does not claim exact-arithmetic dual certificates.

**Proposition 12: query derivatives at fixed geometry.** Extend the endpoint functions to real `W` while keeping the ambiguity set fixed. `L(W)` is concave and an optimizer `P_minus` is a supergradient; `U(W)` is convex and an optimizer `P_plus` is a subgradient:

$$
L(W')\le L(W)+\langle P_-,W'-W\rangle,\qquad
U(W')\ge U(W)+\langle P_+,W'-W\rangle.
$$

**Proof.** In the first inequality evaluate the new minimum at the old minimizing plan. In the second evaluate the new maximum at the old maximizing plan. Minima of linear functions are concave; maxima are convex. QED. A unique endpoint optimizer gives differentiability with that gradient. A selected optimizer under ties is a valid generalized gradient, not generally an ordinary derivative. This does not differentiate through `C`, `delta`, changing region support or an encoder; those routes are outside the current implementation.

### 9.6 An analytical ambiguity example

Take `a=b=(1/2,1/2)`, `rho=1`, `delta=0`, `C=0`, and query only cell pair `(1,1)` with `W_11=1`, all other entries zero. Both plans

$$
P_1=\begin{pmatrix}1/2&0\\0&1/2\end{pmatrix},\qquad
P_2=\begin{pmatrix}0&1/2\\1/2&0\end{pmatrix}
$$

have optimal cost zero. The first gives queried support `1/2` and the second zero, so the interval is `[0,1/2]`. This is also a region-membership outer-product query, not an invented point-correspondence reference. A single selected alignment can conceal this difference. If instead `C=[[0,1],[1,0]]`, the diagonal is the unique optimum and the interval collapses to `[1/2,1/2]` at zero budget. Both statements are exact numerical examples, not animal-data findings.

For one cell per image with capacities one, `C=0`, `rho=1`, `W=1`, the exact lower endpoint is `max(0,1-delta/2)` and the upper endpoint is one. This follows directly from `J(p)=2-2p` on `[0,1]`; it is an analytical test, not permission to clamp solver outputs. If every cost equals `2rho`, all feasible plans are optimal, including zero, even at zero budget. Such degeneracy is visible in the formulation and must not be treated as a valid anatomical conclusion.

### 9.7 Learning, available supervision and bounded development

The selected development sequence is numerical kernel, then a qualified fixed spatial/geometry interface and actual-region query adapter, then the learned aggregate evidence heads and separate policy. The current scope completes the first computational responsibility; it does not silently replace pooled MiewID vectors with anatomical maps. Existing region annotations support query construction on the same native frame, not a unique dense assignment. Their original component labels retain only their admitted aggregate supervision. Native region detail remains image-local; anatomical extent is not redefined as readable texture overlap.

In the first learned condition, hold the upstream geometry costs, capacities and declared region-query construction fixed while fitting the aggregate evidence classifier. Use the existing masked categorical objective and protected role contract. Fit the M-error policy subsequently on separately produced categorical predictions. This avoids claiming unsupported end-to-end cost learning from coarse extent judgments. The existing lack of an applicable extent-NO class and independent predicted-region references is a stated training-admission gap, not an invitation to infer those labels or reopen annotation automatically.

Geometry cost provenance, token coordinates, mass units, rejection cost and ambiguity budget require a prospective freeze before photographic evaluation. In particular, no transport score supplies its own anatomical reference or proves that `P_true` belongs to the ambiguity set. Numerical properties can be developed and checked now without pretending these empirical premises are already established. No checkpoint is loaded, model trained, new review packet created or old result reopened by this scope.

### 9.8 Fixed comparisons and informative failure results

The primary mechanism contrast is the support of one minimum-cost plan versus `[L,U,U-L]`, using exactly the same costs, capacities, region queries and upstream estimates. Account for parameter/feature capacity, threshold choice, solver work and tuning budget. Both methods receive the same valid evidence targets and their own separately fitted policies. A stronger set-free control can receive the same upstream information under the PRD budget; do not intentionally handicap point matching. The original direct visual-risk and evidence-supervision-matched controls remain required for identity/semantic attribution.

The prediction is that alignment ambiguity helps identify unreliable evidence at matched support and resources. It fails if the intervals add no useful independently checked evidence information, or if any apparent utility gain disappears with matched costs/inputs/selection opportunity. It also fails as a practical algorithm if conservative intervals erase useful coverage or LP computation exceeds the frozen resource ceiling. Unsupported states or too few independent error events yield inconclusive evidence rather than a positive claim. Ordinary ambiguity, missing target references and technical solver failure remain distinct outcomes.

Keep the selected mechanism fixed while resolving these questions. Record a supported negative result when appropriate; do not replace it with successive architectural additions until positive. The old factorization propositions remain software/theoretical support and do not substitute for this mechanism comparison.

### 9.9 Dual-budget certificate for computational depth

The three-LP formulation establishes an implementable baseline. A deeper computational objective within this same strategy is to reduce correspondence work while preserving the near-optimal support interval, or returning an explicitly bounded outer enclosure. The result below provides general dual edge-mass bounds toward that objective. The implemented positive-rejection-margin subcase in sections 9.11-9.12 uses a separate projection proof; neither result alone establishes a measured speedup or worst-case complexity improvement.

Safe screening already has a substantial literature. [Fercoq et al., ICML 2015](https://proceedings.mlr.press/v37/fercoq15.html) uses duality-gap regions for Lasso screening; [Screenkhorn, arXiv v3, sections 2-4](https://arxiv.org/html/1906.08540v3) screens a constrained entropy-regularized OT dual with approximation guarantees. The following unregularized partial-transport identity is standard LP duality. A distinguishing PF-ERI computational result would need to preserve bounds over the entire near-optimal plan set, not merely identify one optimal plan or rename screening as a new technique.

**Proposition 13: a primal-dual budget bounds all near-optimal edge mass.** In this subsection write `H=C-2rho` for the reduced cost, avoiding confusion with the image-local detail target `D_j`. Take a genuinely feasible primal plan `P_bar` and dual vectors `u,v>=0` satisfying

$$
r_{ij}=H_{ij}+u_i+v_j\ge0,\qquad
d=-a^\top u-b^\top v,\qquad
\bar p=\langle H,\bar P\rangle,\qquad g=\bar p-d\ge0.
$$

Every `P` in the near-optimal set obeys

$$
\sum_{ij}r_{ij}P_{ij}\le g+\delta.
$$

Consequently, for `r_ij>0`, and for an edge set `E` with all `r_ij>=r_0>0`,

$$
P_{ij}\le\frac{g+\delta}{r_{ij}},\qquad
\sum_{(i,j)\in E}P_{ij}\le\frac{g+\delta}{r_0}.
$$

**Proof.** Expand the primal-dual objective difference:

$$
\langle H,P\rangle-d
=\sum_{ij}r_{ij}P_{ij}
+u^\top(a-P\mathbf1)+v^\top(b-P^\top\mathbf1).
$$

Every right-hand term is nonnegative by primal and dual feasibility. For a near-optimal `P`, weak duality and feasibility of `P_bar` give

$$
\sum r_{ij}P_{ij}
\le\langle H,P\rangle-d
\le z_*+\delta-d
\le\bar p+\delta-d=g+\delta.
$$

Keep one positive term or sum the terms in `E` and divide by the stated positive slack bound. QED. Existing marginal constraints can further bound a single edge by `a_i` and `b_j`. Zero total capacity gives zero transport without division by a zero slack.

**What can be removed.** When `g=delta=0`, every positive-slack edge has exactly zero mass in every optimal plan and can be excluded without losing an optimum. With positive `g+delta`, the displayed bound is positive. It limits possible mass; it does not permit replacing that mass by zero while claiming the original support interval is unchanged.

**Counterexample to naive near-optimal pruning.** Set `a=b=(1/2,1/2)`, `rho=1`, `C=[[0,1],[1,0]]`, `u=v=(1,1)`. Then `H=[[-2,-1],[-1,-2]]`, `r=C`, and `d=z_*=-2`. For `delta=1/5`, the plan

$$
P=\begin{pmatrix}2/5&1/10\\1/10&2/5\end{pmatrix}
$$

has cost gap `1/5`, saturating the bound on total off-diagonal mass. Simply deleting both off-diagonal entries leaves a plan with cost gap `2/5`, which is outside the original ambiguity set. Thus bounding discarded mass is not by itself a proof of feasible projection or controlled endpoint error. A sparse solver must establish the additional containment/error argument rather than silently discard these edges.

**Optimization accuracy is not correspondence certainty.** With `C=0` in the earlier two-cell example, `u=v=(1,1)` yields `r=0`, `g=0`, yet the actual-region query interval is `[0,1/2]`. The scalar primal-dual gap measures optimization suboptimality; the support interval measures variation across plausible plans. One cannot substitute for the other.

**Finite-precision boundary.** Solver-reported multipliers and a feasibility tolerance are not automatically certified feasible dual vectors. If a rigorous residual bound establishes `r_ij>=-epsilon` with `u,v>=0`, then `u'=u+epsilon*1` gives `r'=r+epsilon>=0`, `d'=d-epsilon*A` and `g'=g+epsilon*A`. This is an explicit dual-feasibility construction for a certificate; it does not alter the scientific cost inputs or calibrate anatomy. The primal plan must also be certified feasible. A general dual-residual evaluator and a screen for negative-cost competing edges remain unimplemented. The screened solver in sections 9.11-9.12 instead uses exact positive-cost selection and box-corrected rational endpoint certificates. The zero plan is mathematically feasible but may yield a loose certificate; no automatic fallback is selected here.

### 9.10 What would make this a strong algorithmic result

The stable research question and correct LP kernel are a foundation, not yet sufficient for a strong algorithmic paper. The remaining depth is specific to this selected method:

| Required contribution | Evidence that makes it substantive | What does not suffice |
|---|---|---|
| Efficient ambiguity inference | A reduced computation with proved preservation or a bounded outer enclosure of both endpoints, followed by matched work/runtime checks | Applying exact-optimum screening at positive ambiguity budget, or claiming speed from a smaller toy matrix |
| Meaningful spatial evidence | A qualified cost/query interface and independent checks on the actual regions; keep correspondence, readable detail and identity distinct | A narrow numerical interval under arbitrary costs, or a small solver gap |
| Information beyond ordinary uncertainty | Compare at matched upstream access with point matching that retains its declared confidence, margin/entropy and unmatched-mass information | Comparing only against an arbitrary tie-selected score stripped of ordinary uncertainty signals |
| Scientific usefulness | Independent evidence validity and useful fixed-M coverage at both risks, with the relevant annotation, fitting and LP costs | More conservative rejection, a new acronym, software tests or standard duality identities alone |

These are internal questions of the fixed research line, not invitations to reopen direction selection. The positive-rejection-margin containment argument and its screened numerical implementation are given below. General negative-cost screening remains open; the scientific limitation remains unqualified geometry/query inputs and incomplete learning/reference support. No additional pipeline, annotation batch or model experiment is authorized by this analysis.

### 9.11 Screened solver with a support-error budget

The first screened implementation uses a restricted case with a complete containment argument: edges whose assignment costs exceed the charge for rejecting both endpoints. It deliberately retains negative reduced-cost edges even if their optimal-dual slack is positive. The counterexample in section 9.9 shows why those competing edges require a different proof. This is an extension of the selected partial-correspondence algorithm, not a new model family or evidence definition.

Write `H=C-2rho` and choose a caller-declared support-error budget `epsilon>=0`. The screening set contains forced zero-capacity edges and positive-cost edges satisfying

$$
E_+=\{(i,j):H_{ij}>0,\ a_i b_j>0,\
\delta=0\ \text{or}\ (\epsilon>0\ \text{and}\ H_{ij}\epsilon\ge\delta)\}.
$$

All comparisons use exact rational representations of the validated float64 coefficients. Selection depends on geometry costs, capacities, rejection cost and error budget, not on the evidence query. Let `K_R` be the retained graph's marginal polytope, and use its unchanged geometry optimum to define its near-optimal set and exact endpoints `L_R,U_R`. Define

$$
\eta=\begin{cases}
\delta\max_{(i,j)\in E_+} W_{ij}/H_{ij},&E_+\ne\varnothing,\\
0,&E_+=\varnothing.
\end{cases}
$$

**Proposition 14: positive-rejection-margin screening preserves the lower endpoint and controls upper loss.** The full and retained cost minima agree. Their exact support endpoints satisfy

$$
L_R=L,\qquad U_R\le U\le U_R+\eta,\qquad 0\le\eta\le\epsilon.
$$

**Proof.** Given any feasible full plan `P`, remove its screened entries to obtain `Q`. Marginal upper bounds and nonnegativity remain satisfied. Forced zero-capacity entries were already zero. Removing positive `H` entries cannot raise `<H,P>`. Since every retained plan is also feasible in the full graph, the two cost minima coincide. For any full near-optimal plan,

$$
z_*\le\langle H,Q\rangle\le\langle H,P\rangle\le z_*+\delta.
$$

Thus `Q` is in the retained near-optimal set and the removed cost satisfies `sum_E H_ij P_ij<=delta`. Its support is at most `eta` by the largest `W/H` ratio. Nonnegative `W` implies `<W,Q><=<W,P>`. Set inclusion gives `L<=L_R`; projecting a full lower-endpoint optimizer gives `L_R<=L`. Similarly, inclusion gives `U_R<=U`, and projection gives `U<=U_R+eta`. If `delta=0`, `eta=0`; otherwise the selection criterion and `W<=1` give `delta W/H<=epsilon` on every removed positive-cost edge. QED.

The proof requires marginal inequalities, nonnegative support, and the stated rejection objective. It does not apply unchanged to balanced equality-constrained transport. With `delta>0,epsilon=0`, all nonzero-capacity edges remain. With zero ambiguity budget, all strictly positive reduced-cost edges can be removed exactly. Zero-cost ties remain, preserving the earlier ambiguity example. When no edges satisfy the criterion, the method must report no reduction; no speed benefit is implied.

### 9.12 Exact outer certificates around floating-point LP solves

Deleting edges is only one possible source of numerical error. The screened API therefore separately constructs an outer certificate for the original mathematical interval of the validated float64 problem. It does not assume that the backend's trial plan or multipliers are exactly feasible.

First convert those coefficients to exact binary rational values. From the cost solver's trial plan, construct a nonnegative rational plan and multiply it by

$$
\alpha=\min\left(1,\min_{i:\,s_i>0}a_i/s_i,
                       \min_{j:\,t_j>0}b_j/t_j\right),
$$

where `s_i,t_j` are its row and column sums. The resulting `P_bar` is genuinely feasible; this alters a certificate candidate, not the supplied costs, capacities or evidence query. Its exact cost `p_bar=<H,P_bar>` is an upper bound on the common reduced optimum. Endpoint calculations use `beta=p_bar+delta`, which contains the true near-optimal set even when the cost solution is inexact.

For either endpoint minimization objective `c` on retained edges, take any nonnegative multipliers `u,v,t` for marginal and cost-budget inequalities. The backend supplies candidate multipliers; their componentwise positive parts construct the required nonnegative values. Every variable also obeys the implied box bound `h_ij=min(a_i,b_j)`. A valid Lagrangian lower bound is

$$
B(c)=-a^\top u-b^\top v-\beta t
+\sum_{(i,j)\in R}h_{ij}\min(0,c_{ij}+u_i+v_j+tH_{ij}).
$$

**Proposition 15: box-corrected endpoint certificates enclose the full interval.** For the exact coefficient problem, the interval

$$
\ell=\max(0,B(W)),\qquad
u=\min(M,-B(-W)+\eta)
$$

satisfies `ell<=L<=U<=u`.

**Proof.** For any feasible retained point in the enlarged budget set, adding nonnegative multipliers times nonpositive constraint residuals can only decrease the minimization objective. Infimizing this Lagrangian over the implied box gives exactly the separable negative-coefficient correction in `B(c)`. Thus `B(c)` bounds the corresponding enlarged-set minimum from below, even if the candidate multipliers do not satisfy uncorrected dual feasibility. The enlarged set contains every retained true near-optimal plan. Apply this to `W` and `-W`, combine with Proposition 14, and intersect with the proved global support range `[0,M]`. QED.

All certificate evaluations use rational arithmetic; the LP backend generates useful candidates rather than proving them feasible. Float outputs are rounded outward, with exact fraction strings retained for auditing. The constant rejection term is added when reporting cost bounds. A base-cost Lagrangian certificate, without the budget multiplier, supplies a cost lower bound and an explicit cost optimality gap. That gap is not an alignment-uncertainty measure.

The screening allowance `eta<=epsilon` bounds only the exact retained-versus-full upper-endpoint difference. An inexact cost candidate, a weak endpoint certificate and outward float rounding can make the reported enclosure wider. The API must not advertise `epsilon` as a bound on total reported interval width or numerical certificate slack. A failed solve or invalid numerical candidate remains an error; there is no substitute scientific answer. With no retained variables, the zero plan and the analytic screened-support allowance require no LP solve.

The new responsibility is [screened_partial_transport_evidence](../src/pferi/correspondence.py) in the existing kernel module. The original `partial_transport_evidence` API remains the canonical full numerical reference. The screened API returns outer bounds and certificates, not purported endpoint plans for the original near-optimal set. Screening an unqualified anatomical cost estimate still certifies only the supplied coefficient problem, not its biological meaning.

### 9.13 Solver-free verification of the certificate

The screened result now carries a versioned rational witness: a feasible retained cost plan and nonnegative multiplier vectors for the cost and two endpoint objectives. Plan entries use the row-major retained-edge order recomputed from the original problem. Cost multipliers list row constraints followed by column constraints; endpoint multipliers append the budget constraint last. The analytical empty-graph case has empty vectors. These are mathematical witnesses, not reference labels or evidence of a historical optimizer execution.

`verify_screened_partial_transport_evidence` receives the result together with the original costs, support, capacities and three controls. It validates the witness schema, dimensions, rational encoding, exact primal nonnegativity/marginal feasibility and multiplier nonnegativity. It then reconstructs the screening mask, support allowance, feasible cost upper bound, box-corrected Lagrangian bounds and outward scalar claims without calling an LP solver. Invalid witnesses are rejected, not projected or repaired during verification. Producer-side construction of a feasible candidate remains separate from verification of an already claimed witness.

The verifier reuses the canonical coefficient and bound formulas. It is independent of the numerical optimizer, not an independently implemented proof system. Exact analytical tests and mathematical review remain necessary to detect a shared formulation error. A successful check certifies the claimed outer enclosure for the supplied float64 coefficient problem. It does not authenticate provenance, establish narrowness, attest actual LP-call history, or prove anatomical or identity validity. A certificate can also be valid for a different supplied problem; this interface is not a cryptographic input-binding protocol.

The versioned witness is suitable for ordinary JSON encoding. The complete result's array-valued mask must be encoded as a Boolean list when serialized. Round-trip and tampering tests cover schema, vector lengths, rational values, feasibility and claimed outputs. Setting the screening error budget to zero still permits exact positive-cost screening at zero ambiguity budget; with positive ambiguity budget it retains all nonzero-capacity edges. Numerical certificate looseness can remain in either case.

### 9.14 From actual native regions to a region-pair query

The geometry adapter is `native_region_grid` in the existing native-crop module. It consumes the actual delivered RGB crop and its original normalized region, using the canonical floor/ceil exclusive raster box. It does not sample from the resized global input. For a declared `r` by `s` grid, require `1<=r<=H` and `1<=s<=W`, and use integer edges

$$
x_j=\lfloor jW/s\rfloor,\qquad y_i=\lfloor iH/r\rfloor.
$$

For each row-major cell `G_k`, return its integer pixel area `p_k` and raster-ROI intersection area `t_k`, plus float64 projections

$$
a_k=p_k/(WH),\qquad r_k=t_k/p_k.
$$

Every cell is nonempty; cells partition the delivered crop exactly. Therefore

$$
\sum_k p_k=WH,\qquad \sum_k t_k=|R_{\mathrm{raster}}|,\qquad
\sum_k a_kr_k=|R_{\mathrm{raster}}|/(WH)
$$

in exact arithmetic. Raw integer counts retain the exact geometric accounting; float projections have their usual rounding. The matrix query is `W_ij=r_i^a r_j^b`, with the two cell-capacity vectors supplied to the solver. This product defines support weights, not probabilities, within-cell correspondences or independent anatomical observations. An absent region has no query; it is not replaced by zeros or UNKNOWN.

For example, a 7 by 5 native crop partitioned into 2 by 3 cells has areas `[4,4,6,6,6,9]`. Region `[0.3,0.2,0.8,0.9]` samples the integer box `[2,1,6,5]` and intersects those cells in `[0,2,2,0,6,6]` pixels. The intersection totals 16 pixels and the capacity-weighted region fraction is `16/35`. This is a geometric contract test, not an animal-data result.

The adapter conserves native pixel accounting and source-region binding. It neither pools image features nor establishes actual encoder receptive fields, predicted region validity, per-cell readability or anatomy costs. A source-development integration check may connect these actual queries to explicitly synthetic cost matrices and then verify returned witnesses. Such a check exercises the data/interface chain without supplying an anatomical cost producer or adding training targets. This adapter and witness export support the selected algorithm's reproducibility; they are not separate algorithmic novelty claims.

### 9.15 Primary-source comparison and the cost-construction decision

The primary-source search is recorded in the existing [research inventory](../sources/pferi_strategy_research.json), under `correspondence_cost_audit`. It covers feature correspondence, wildlife local matching, uncertain transport and assignment sensitivity. It is a bounded methods review, not a systematic review or a priority certificate. The proposal remains the mechanism in Section 9; this comparison sharpens its falsifiable distinction instead of adding a new model family.

| Located evidence and inspected method | Consequence for this algorithm |
|---|---|
| [WildFusion](https://arxiv.org/html/2408.12934), Sections 3.2-3.4 and 6; [official toolkit](https://github.com/WildlifeDatasets/wildlife-tools): thresholded local-match counts, calibrated with global similarities for identity retrieval | Local/global fusion and stronger local matching are prior art. Retain a supported local-match/fusion comparator; they cannot be the novelty claim. Their retrieval results do not establish region evidence validity. |
| [WildMatch](https://arxiv.org/html/2610.07384v1), Sections 3.1-3.3 and 4-5; [author implementation](https://wildmatch.gmum.net/): identity-guided mining and matcher-only ranking adaptation, evaluated on CzechLynx including held-out individuals | Identity-supervised matcher adaptation is a direct recent precedent. Its different-identity suppression does not qualify anatomical costs: different animals can still have corresponding shoulders. PF-ERI must keep anatomy and identity evidence distinct. |
| [SCOT](https://openaccess.thecvf.com/content_CVPR_2020/papers/Liu_Semantic_Correspondence_as_an_Optimal_Transport_Problem_CVPR_2020_paper.pdf), Sections 3.2-3.3; [official code](https://github.com/csyanbin/SCOT): entropic OT semantic matching with appearance/geometric confidence | Semantic features plus transport plus confidence is not a distinguishing combination. The proposed object is support of an independently specified region query over alternative plans, rather than confidence on one selected match. |
| [Interval Hungarian Algorithm](https://cse-robotics.engr.tamu.edu/dshell/papers/ijrr2011interval.pdf), Sections 3-5; [implementation](https://github.com/iu-vail/interval-hungarian-method): assignment-preserving utility intervals and reliability from supplied utility uncertainty | Generic assignment robustness and cost margins already have a mature sensitivity interpretation. The query-crossing gap below is not presented as new LP theory. |
| [BayesOT](https://proceedings.mlr.press/v157/mallasto21a.html), Sections 3.1-3.2: posterior inference over transport plans from stochastic costs; [Computing All Optimal Partial Transports](https://openreview.net/forum?id=gwcQajoXNF): a cost profile across transported mass | Uncertain plans and transport profiles are prior art. Our deterministic near-optimal set is not a posterior, and a support-query profile is not the same object as a transported-mass profile. |
| [PDC-Net+](https://arxiv.org/html/2109.13912), Sections III.B-III.E: dense-flow likelihood and pixel confidence, with synthetic and real correspondence supervision | Learned correspondence uncertainty is established. Its flow target and supervision differ from region-bound anatomy; compare ordinary confidence rather than treating it as an absent baseline. |
| [SLAP](https://arxiv.org/html/2608.08840), Sections 3-4: fish image-patch to identity-prompt partial OT during ReID fitting | Partial OT applied to local animal identity is not new. Prompt assignments are not cross-photo anatomical references or a substitute for the region evidence task. |
| [Doppelgangers, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Cai_Doppelgangers_Learning_to_Disambiguate_Images_of_Similar_Structures_ICCV_2023_paper.html), Sections 4-6 and Table 1: paired RGB and spatial keypoint/match masks; AP 95.2 versus 85.3 for LoFTR match count on held-out landmark scenes | Spatial match layout and missing-match signals already support learned verification. They belong in a strong direct-risk control; the landmark results do not validate animal anatomy or make absent matches a DIFFERENT target. |
| [DS@GT ARC, AnimalCLEF 2026 working notes](https://arxiv.org/html/2607.16453), Sections 4-6: learned pair scoring and graph edge admission | Local/global pair scoring is established. The overall competition ARI does not isolate a Lynx local-matching gain; catalog-neighborhood context exceeds PF-ERI's current two-image input. |
| [ORSA](https://www.ipol.im/pub/art/2016/147/), Section 2: geometric false-alarm scoring under an explicit random-correspondence null | A generic independent-uniform null does not model repeated coat patterns. Its NFA is not a same-animal probability or a two-risk certificate. |
| [DINOv2](https://arxiv.org/html/2304.07193), Section 7.5 and [official implementation](https://github.com/facebookresearch/dinov2): patch-distance assignment; [SD+DINO](https://arxiv.org/html/2305.15347), Sections 3.3-4: complementary pretrained features and a resolution/compute tradeoff | Frozen DINOv2 patch tokens support one reusable cost reference. Feature fusion itself is prior art and adds dependencies; no diffusion branch is selected here. |
| [DIY-SC](https://arxiv.org/html/2506.05312), Sections 3-4 and failure analysis; [SOCO](https://arxiv.org/html/2605.31597), Sections 3 and 5.1: symmetry, repeated-part identity and position remain difficult | Recognizing a part concept does not establish its correct anatomical instance or position. Benchmark PCK is useful external evidence but does not validate visible coat detail or region overlap on lynx. |

The [bounded verifier evidence assessment](../sources/pferi_strategy_research.json), reviewed on 2026-10-30, supports prioritizing the already-required identity-supervised local/direct-risk comparator as a development recommendation. WildMatch's unseen-identity CzechLynx result concerns identities excluded from matcher adaptation and retrieval metrics; it does not establish PF-ERI's fixed-M selective benefit or cross-individual anatomy. Eligible training identity labels can define pair identity and M-error targets under the PRD, while all anatomical component targets retain their independent qualification requirements. The current ambiguity mechanism must show incremental value beyond these strong controls; its prior negative screen is unchanged. This comparison adds neither an adopted replacement route nor a model run, partition or budget.

**Verified local interface.** The MiewID path returns a 2,152-dimensional pooled vector; no current accessor exposes an anatomical map. Its pre-pooling source boundary remains available for a separately gated runtime/parity check. The specified DINOv2-S/14 base is `facebook/dinov2-small` at revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`. The existing auxiliary preprocessor manually orients/converts the image, stretches the full frame to 448 by 448 with PIL bilinear resampling, and normalizes it. It does not use the model card's default center-crop processor. Pinned configuration and Transformers source imply 1,024 patch tokens of dimension 384 plus CLS, accessed through `last_hidden_state[:,1:]`. The [one-pair report](../outputs/m2/correspondence_input/report.json), produced under the PRD's one-time owner exception, confirms that the pinned base passed this extractor contract once. This is runtime-interface evidence, not correspondence validation. The auxiliary wrapper still takes CLS and its trained delta is not a frozen base-token artifact. The one-time preparation supplied the local base; it does not authorize another pass or use of that delta.

**Proposed transfer.** Use untouched, frozen patch descriptors as one semantic-cost reference. For declared nonzero descriptor vectors `z_i`, let `f_i=z_i/||z_i||_2` and `C_ij=||f_i^a-f_j^b||_2^2`. This is an explicit cost choice, not a reproduction claim for every DINOv2 patch-matching detail. It is nonnegative and has fixed descriptor-distance units; rejection and ambiguity controls must use those same units. Compute features/costs without the queried ROI, identity answer or M-error label. The query is attached afterward in the common native frame. Preserve native-region detail assessment as its own image-local target; no descriptor is silently assigned a readability label.

The prospective accessor consumes the already bound native RGB crop. Reusing auxiliary preprocessing arithmetic must not reopen an archived display image or reapply source orientation after ROI binding; the emitted transform must describe the frame actually delivered to the encoder.

**Implemented bounded aggregation.** `dinov2_correspondence_input` and `extract_dinov2_patch_features` bind the delivered native crop to the fixed processor and 1,024 patch tokens. `dinov2_patch_costs` uses the existing 4 by 4 integer native cells. For token footprint `T_t` and native cell `G_k`, define `q_kt=|G_k intersect T_t|/|G_k|`. Then `sum_t q_kt=1` and the raw cell descriptor is `z_k=sum_t q_kt z_t`; normalize `z_k` only after averaging. Token boundaries in native coordinates are `jW/32,iH/32`. Multiplying both axes by 32 makes their intersections with integer native cells exact integer rectangles. In particular, non-square dimensions need not align with eight-token blocks: simple block averaging would use the wrong native partition. The helper exposes its float64 weights and rejects a zero pooled vector rather than adding an epsilon. It emits 16 by 16 costs without receiving an ROI or identity argument; region support is attached afterward. Synthetic geometry/tensor tests and the one-time runtime check establish the stated software scope, not anatomical correctness. The saved report retains coarse costs and geometry, not raw patch descriptors, so it cannot establish what detail averaging discarded.

**Untested hypotheses and limits.** Token indices map to the resized patch partition; self-attention makes token content contextual, so a partition cell is not a restricted receptive field. Mapping back requires the exact delivered source dimensions and anisotropic resize. The bounded aggregation avoids over one million pair costs from a full 32 by 32 pair of grids, but may erase spatial distinctions needed for anatomy; its suitability is untested. Full body-box crops contain background; area capacities and partial rejection do not guarantee that background competition is harmless. Qualified part correspondence, same-side applicability, native marking resolution, cost scale and true-plan budget membership remain empirical requirements. Neither semantic descriptors, cycle consistency, agreement between encoders nor synthetic warps establish them on natural pairs.

### 9.16 Query-relevant ambiguity and threshold-crossing cost gaps

The sharper computational target is to distinguish alternative alignments that change the assessed region's support from alternatives elsewhere. An unstable global assignment can leave the local evidence unchanged; a stable-looking selected alignment can conceal a region-changing alternative. This is a candidate mechanism for avoiding unnecessary abstention while detecting fragile region evidence, not a measured identity benefit.

**Counterexample: equal global ambiguity, different regional consequences.** Set `a=b=(1/3,1/3,1/3)`, `rho=1`, `delta=0`, and `W_11=1` with other entries zero. Compare

$$
C_h=\begin{pmatrix}0&4&4\\4&0&0\\4&0&0\end{pmatrix},\qquad
C_d=\begin{pmatrix}0&0&4\\0&0&4\\4&4&0\end{pmatrix}.
$$

Both have minimum cost zero, matched mass one, and exactly two optimal full permutation plans, scaled by `1/3`. Their entire optimal sets are the convex hulls of these respective plans. The diagonal is a shared optimum with identical selected costs and support `1/3`. For `C_h`, swapping assignments of cells 2 and 3 cannot change queried support, so `[L,U]=[1/3,1/3]`. For `C_d`, swapping cells 1 and 2 changes it, so `[L,U]=[0,1/3]`. The mean of each pair of extreme plans has the same positive-entry multiset `{1/3,1/6,1/6,1/6,1/6}` and therefore the same entropy. Thus selected-plan statistics, the second-best full-assignment gap and mean-plan entropy do not determine query ambiguity. A control with spatial/query-specific information can distinguish the cases; the example does not establish superiority over such a control or against all entropy estimators.

To expose the relevant cost scale without choosing one favorable ambiguity budget after inspection, define a diagnostic threshold `tau` on the existing support query, and

$$
d_{\downarrow}(\tau)=\min_{P\in\mathcal K:\langle W,P\rangle\le\tau}J_C(P)-j_*,\qquad
d_{\uparrow}(\tau)=\min_{P\in\mathcal K:\langle W,P\rangle\ge\tau}J_C(P)-j_*.
$$

An empty threshold-constrained set has gap `+infinity`; otherwise its minimum is attained. These are constrained LP value gaps, not probabilities, learned semantic thresholds or new optimization primitives. `tau` has the same mass units as `<W,P>` and cannot be identified with common-extent YES/NO/UNKNOWN. The admitted mechanism screen implements only downward single-edge majority crossings; it does not implement the general upward/downward query API.

**Proposition 16: exact query-crossing relation and cost sensitivity.** For finite `delta>=0`,

$$
L_\delta>\tau\ \Longleftrightarrow\ \delta<d_{\downarrow}(\tau),\qquad
U_\delta<\tau\ \Longleftrightarrow\ \delta<d_{\uparrow}(\tau).
$$

Both gaps are nonnegative. When a threshold-constrained set is nonempty, fixed `a,b,rho,W,tau` and `||C-C'||_infinity<=epsilon` imply

$$
|d_{\sigma,C}(\tau)-d_{\sigma,C'}(\tau)|\le2M\epsilon,
\qquad \sigma\in\{\downarrow,\uparrow\}.
$$

Under joint positive scaling of `C,rho`, each gap scales by the same factor; `d/rho` is invariant. This does not normalize unequal capacity units.

**Proof.** A threshold slice is closed in compact `K`. For a nonempty slice its minimum cost is attained, and its intersection with `U_delta` is nonempty exactly when that minimum is at most `j_*+delta`. The lower slice intersects exactly when `L_delta<=tau`; the upper slice intersects exactly when `U_delta>=tau`. Empty slices give the stated infinite-gap cases. At equality `delta=d`, a crossing plan is already admitted, so the displayed strict inequalities cannot be weakened. Every feasible plan has mass at most `M`, giving uniform objective perturbation at most `M epsilon`. The optimum over the same threshold slice and the unconstrained optimum each change by at most that amount; their difference changes by at most `2M epsilon`. Positive joint cost scaling multiplies both minima. QED.

Consequently, `delta+2M epsilon<d_down,C(tau)` guarantees `L_delta(C')>tau` for every supplied cost perturbation within that bound; using `d_up,C` instead guarantees `U_delta(C')<tau`. These are separate one-sided guarantees, not an exact cost-robustness radius or a measured `epsilon` for photographs. Observed preprocessing disagreement or two-encoder agreement cannot be substituted for a guaranteed error bound against anatomy. Floating LP estimates near the boundary need certified bounds before a strict conclusion; the exact mathematical identity is not a new precision guarantee for the existing numerical API.

**Numerical gap enclosure for the admitted screen.** Let the base optimum lie in `[L_0,U_0]` and the upper-query-constrained optimum in `[L_1,U_1]`, using exactly feasible rational candidates and box-corrected Lagrangian lower bounds. Then `max(0,L_1-U_0)<=d_down<=U_1-L_0`. The event's zero plan is feasible for nonnegative thresholds; it therefore has a finite optimum. Removing a positive reduced-cost edge cannot raise cost or a nonnegative support query, preserving both optima under this upper-query event. After repairing marginal feasibility, scale a numerical event candidate down further when necessary to satisfy the exact query threshold; this preserves all upper capacity bounds and yields an honest feasible upper cost, whose possible looseness is reported. The same canonical Lagrangian formula handles the extra query inequality through its nonnegative multiplier. These bounds certify a value gap conditional on the supplied coefficients, not true-plan membership or correct anatomy. The admitted screen normalizes by positive `rho` and source capacity: `d_down/(rho*a_source)`. This ratio is invariant to common capacity scaling and joint positive scaling of cost/rejection units; it is a per-query normalized critical budget, not a common global budget. At each proposed score cut, require accepted lower bounds to exceed rejected upper bounds before treating the ordering as resolved; overlapping enclosures do not justify a fine ordering merely because their lower endpoints differ.

In the counterexample, at `tau=1/6`, `d_down,h=1/3` and `d_down,d=0`. For the harmless-tie case, reducing `P_11` by `1/6` can be achieved by rejecting that source and target mass at total cost `1/3`; no cheaper threshold-crossing plan exists because all other cell-1 edges cost four and the remaining zero-cost rows carry at most `2/3`. The harmful-tie case crosses at an existing optimum. This is a precise distinction the current support-bound kernel can already exercise. The additional gap view is a research specification and explanatory sensitivity analysis; it is not evidence that the kernel, a larger backbone or an aggregate classifier improves PF-ERI.

The resulting candidate contribution is **region-query-specific robustness of visual evidence under competing anatomical alignments**. Its scientific claim requires independent component validity and useful fixed-M coverage gains against matched point-plan, confidence, assignment-stability and full-input risk controls. If ordinary controls explain the gain, costs select the wrong anatomy, or conservative bounds remove useful coverage, this proposed advantage is unsupported. Current conditional extent-NO and independent-reference gaps remain; mathematical depth does not create those observations.


### 9.17 Repair boundaries and the next admissible algorithm decision

The completed [same-coverage screen and saved-error explanation](../results/002_m3_pair_benchmark.md#single-pair-same-coverage-mechanism-screen) do not support the tested query-gap selector over the local-margin control. The evidence supports investigating cost semantics, forced matched mass and spatial aliasing; it does not identify their separate causal contributions or validate a replacement. The following are limitations and engineering requirements, not additional novelty claims.

**Primary-method boundary.** [SuperGlue, Sections 3.2-3.3](https://arxiv.org/html/1911.11763v2), already learns dustbin assignment with correspondence and unmatched-point supervision. [LightGlue, Sections 3.2-3.5](https://arxiv.org/html/2306.13643v1), factors pair similarity and point matchability, and discusses shortcomings of coupled dustbin scores. Their labels derive from same-scene reprojection/geometry. [LoFTR, Sections 3.3-3.5](https://arxiv.org/html/2104.00680v1), refines selected coarse matches using actual local fine-feature windows and geometric supervision. Refinement within such a window does not search arbitrary distant alternatives. Rejection, matchability and coarse-to-fine matching are prior art. Their physical-point labels do not automatically describe anatomy across different animals, a whole assessed region or visible coat detail. The original papers and official code paths are indexed in `correspondence_cost_audit.repair_strategy_check` in the [research inventory](../sources/pferi_strategy_research.json).

**Proposition 17: a scalar rejection price cannot generally repair wrong cost ordering.** Take capacities `a=b=(1/2,1/2)`, designate the diagonal as the synthetic reference correspondence, and set

$$
C=\begin{pmatrix}3/8&1/8\\1/8&3/8\end{pmatrix}.
$$

For every `rho>0`, every optimal plan has zero diagonal mass. Its minimum objective is `min(2rho,1/8)`. Thus no scalar price makes the designated reference a positive optimal match. For every `delta>=0`, the diagonal-support lower endpoint is still zero.

**Proof.** Write `t=||P||_1<=1` and `s=P_11+P_22>=0`. The objective is

$$
J(P)=2\rho+(1/8-2\rho)t+(1/4)s.
$$

For `rho<1/16`, all edge reduced costs are positive, making the zero plan uniquely optimal. At `rho=1/16`, exactly the off-diagonal edges have zero reduced cost, and every optimum has `s=0`. For `rho>1/16`, the full off-diagonal plan attains `t=1,s=0` and objective `1/8`. Any smaller `t` or positive `s` strictly increases that expression. An off-diagonal optimum belongs to every near-optimal set, so the nonnegative diagonal query always has lower endpoint zero. QED.

This constructed reference is known by design; it is not a biological annotation. The result rejects a universal scalar-price repair, not every learned matchability or supervised cost model. Rejecting everything avoids accepted errors at zero coverage and does not establish useful evidence. Increasing the ambiguity budget also cannot remove the wrong optimum from this set.

**Proposition 18: capacity refinement with inherited costs and queries preserves the parent evidence problem.** Split each parent capacity into nonnegative child capacities satisfying `sum_alpha a_i_alpha=a_i` and `sum_beta b_j_beta=b_j`. Allow every child pair and inherit

$$
C'_{i\alpha,j\beta}=C_{ij},\qquad
W'_{i\alpha,j\beta}=W_{ij}.
$$

Under the same `rho,delta`, projection `pi(Q)_ij=sum_alpha,beta Q_i_alpha,j_beta` maps the refined feasible and near-optimal sets onto their parent sets. The optimal cost and both parent-query support endpoints are identical.

**Proof.** Projection preserves nonnegativity, capacity inequalities, total mass, cost and the inherited query. Conversely, lift a feasible parent plan by

$$
Q_{i\alpha,j\beta}=P_{ij}
\frac{a_{i\alpha}}{a_i}\frac{b_{j\beta}}{b_j}
$$

when both parent capacities are positive; set these entries to zero otherwise. Zero-capacity parents have no parent flow. Summing a child row gives `(a_i_alpha/a_i) sum_j P_ij<=a_i_alpha`, and similarly for columns; summing each child block recovers `P_ij`. This preserves the entire objective and query, hence the optimum and all near-optimal query values. QED.

The statement concerns inherited parent queries. New child-specific region queries can expose wider allocation ambiguity, as in Section 9.13; they do not create measured child anatomy costs. New spatial descriptors, constraints or references change the information/feasible problem and need separate evaluation. Merely increasing the number of variables is not a resolution repair.

**Pooling non-identifiability.** Consider two distinct descriptors `u,v` from equal-area children inside a parent. Target arrangements `(u,v)` and `(v,u)` have the same mean and therefore the same normalized pooled descriptor whenever `u+v` is nonzero. Their child locations differ. No deterministic algorithm receiving only those pooled descriptors or their parent cost matrix can distinguish these two inputs. The executable check uses distinct one-hot prototypes within each 8-by-8 token block and the existing area-pooling producer, with identical parent costs but changed child-token distances after swapping halves. This proves loss of an identifiable spatial arrangement in the constructed inputs; it does not prove that the observed lynx failure was caused by pooling, or that a particular fine feature resolves anatomy. The saved costs cannot reconstruct missing raw tokens.

**Conditional repair specification.** Retain the existing evidence-query solver as conditional numerical machinery. A replacement must first supply qualified anatomical costs and genuinely retained spatial information, together with separately justified unmatched behavior. Its merit is not presumed. Do not add a larger network, learned dustbin, finer production solver or extra confidence score before the relevant supervision and input contract exist.

| Essential loophole | Required repair or evidence | Failure/stop condition |
|---|---|---|
| Wrong costs remain confidently wrong | Qualify the intended anatomical correspondence and directly assess local costs before attributing a gain to transport robustness | References rank below incompatible locations, or the matchability score merely preserves wrong low costs |
| Reject-all appears accurate | Compare error at predeclared attainable nonzero coverage against local matching and rejection controls; retain all eligible references in denominators | Benefit exists only by suppressing useful coverage or has no supported common operating point |
| More cells reproduce the same information | Retain actual spatial descriptors and their frame bindings; measure the effect of finer information separately from solver/capacity changes | The fine condition clones parent costs or needs unavailable features; refinement alone is not admitted as a repair |
| Fine descriptors discard native detail or miss the right candidate | Verify actual input sampling and crop/token bindings; assess coarse candidate recall separately from fine localization | Correct support lies outside the admitted local search, or required detail is not measurable at the declared input |
| Unannotated or ambiguous points become negative labels | Keep missing, unresolved, explicit UNKNOWN and observed unmatched states separate; qualify side/name conventions and exact-region meaning | A negative/matchability target is inferred solely from absent metadata, identity difference or agent judgment |
| The assessed region is never evaluated | Independent references must apply to the actual fixed region pair; sparse whole-crop pose points remain a separate diagnostic | No qualified in-region support or necessary positive/negative state; dependent photographic validation stays blocked |
| Multiple simultaneous repairs hide the source of gain | Freeze one supported information condition and matched controls; separate representation, rejection and query-score contributions | Improvements disappear under equal inputs, coverage, supervision or tuning opportunity |
| A flexible policy overfits the exposed pair | Use this pair for development explanation only; qualify independent evaluation units and freeze numerical rules before evaluation | Selecting a price, grid or feature from this pair is presented as confirmation |
| Higher resolution exceeds the admitted budget | Specify actual descriptor storage, candidate/matrix sizes, solver limits and a user-local feature budget before any replacement run | Reusing the 16-by-16 runtime ceiling without evidence, or silently pruning true candidates |
| Component accuracy does not address the original research problem | Preserve region-bound component validation and matched fixed-M risk/coverage controls | No benefit over a direct risk predictor receiving matched information/supervision |

**Finite review decision.** The universal shortcuts "change rho" and "split the grid" are rejected as sufficient repairs. The narrower strategy is to qualify the cost/reference/input information first, then test only a specifically supported replacement while retaining point-plan, local-margin, rejection and full-input risk alternatives. The mathematical checks and the prior negative photographic result do not qualify an anatomy model or freeze E training. Stop this review cycle at proved counterexamples, executable checks and explicitly unavailable empirical evidence; no factual 100-percent efficacy or exhaustive-novelty claim follows. The current source-specific in-region references, unmatched supervision/calibration, retained fine-feature artifact and replacement runtime budget remain unresolved. No replacement photographic experiment or training is admitted by this section.


### 9.18 Alternative: image-local anatomical coordinates for the fixed region

**Research decision, not an efficacy result.** The target is anatomical comparability of the supplied regions, alongside separately assessed visible marking detail. It does not require recovering every pixel correspondence first. After the negative mechanism screen, investigate named-anchor ROI geometry; the admitted provider-pose comparison retains ordinary three-point affine transfer for further qualification and the simpler axis frame as a control. It adds explicit anatomical location information rather than interpreting generic descriptor distance as that information. The proposed transfer is untested on PF-ERI and is not selected as a validated replacement model.

| Alternative | What it changes | Current decision |
|---|---|---|
| Image-local anchor coordinates plus a region-relation predictor | Represents where the actual region lies relative to named anatomy; detail remains a native-image unary | Adapter implemented; retain as a control after the single-pair comparison favored ordinary affine transfer |
| Ordinary three-point affine geometry | Uses the same three named anchors with additional linear deformation freedom | Retain only for further qualified diagnostics; the exposed-pair result is not region or identity validation |
| Direct ROI-relation head | Predicts the original categorical target from the two retained region representations | Preserve the existing baseline; absent conditional NO support prevents demonstrating the required separation |
| Dense canonical animal-surface maps | Projects observed ROI pixels to a common animal template | Deferred: additional template, transfer, visibility, supervision and runtime requirements are not yet justified |

**Input and operation.** Work in the already bound native crop coordinates. Let `w,t,h` denote the declared withers, tailbase and throat point estimates for one image. Require finite bound inputs, `w!=t`, and a nonzero transverse throat component. Write

$$
\ell=\|t-w\|,\quad e=(t-w)/\ell,\quad n=R_{90}e,\quad
s=\operatorname{sign}((h-w)^\top n),
$$

Record axis length and normalized transverse offset as conditioning diagnostics. Near-collinearity can make the orientation unstable even when it is nonzero; measured or declared anchor-error bounds would be needed to call the orientation resolved. No numerical confidence cutoff or error calibration is invented here. Transform a point by

$$
T(x)=\left((x-w)^\top e/\ell,\ s(x-w)^\top n/\ell\right).
$$

This is a 2D image-plane frame. Retain the transformed ROI polygon or observed ROI/foreground footprint, not merely a bounding box replacing that polygon. Record the mask-assisted condition and its exact coordinate/source binding when a foreground mask is used. Keep the original source rectangle and judgments unchanged. A region outside the supported anchor geometry requires a separate extrapolation check; this formula alone does not establish supported anatomy there.

For a common image-plane similarity `x'=c Q x+b`, `c>0` and orthogonal `Q`, the transformed coordinates are invariant when the same transformation is applied to the anchors: `e'=Qe`, `n'=det(Q)Qn`, and `s'=det(Q)s`. This includes reflection, so this coordinate feature cannot determine anatomical body side. It must not supply same-side YES from an apparent footprint overlap. Zero length, a collinear orientation point or unavailable anchors yields an unavailable geometry feature; no arbitrary clamp supplies anatomy, and no training NO/UNKNOWN label is fabricated.

Pairwise geometry features may describe shared footprint and directional containment in this frame, but they remain estimates for the existing extent head. They augment the declared region/image-context representation rather than forcing this lossy coordinate feature to be the sole basis for categorical anatomy; a geometry-only predictor is a separate control. No numerical overlap cutoff is declared equivalent to common-extent YES, NO or UNKNOWN. Learned or source-qualified side information stays separate. The detail prediction for `(I_a,R_a)` uses its own admitted native detail path, independent of its partner; blur can change detail without changing the underlying anatomical extent. The numerical transport kernel may remain a secondary conditional comparator; it is not a mandatory stage in this alternative.

**Primary-source support and its limits.** [ACSM, Sections 3.1-3.2](https://arxiv.org/html/2004.00614v3), uses a category template, articulation and image supervision, with sparse 2D keypoints where available as geometric constraints; [official implementation](https://github.com/nileshkulkarni/acsm). It supports using anatomical structure, not this particular image-plane ROI formula or lynx performance. [SHIC, Sections 3.1-3.3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/05400.pdf), learns pixel-to-canonical-surface maps but reports left/right and visibility ambiguities; [official implementation](https://github.com/suny-sht/shic). Its training-code availability and transfer to lynx are additional limitations. Neither source establishes fixed-ROI extent validity. [Neural Motifs](https://arxiv.org/abs/1711.06640) supports region-relation prediction as an architectural precedent while demonstrating strong label/context correlations; a direct head is not automatically grounded. Public [SPair-71k](https://cvlab.postech.ac.kr/research/SPair-71k/) keypoint correspondence and [CzechLynx](https://www.nature.com/articles/s41597-026-06853-9) pose annotations are separate from region-bound extent/readability labels.

**Why this is actionable but conditional.** The saved pair contains all three named anchors in both images. They may describe ROI location even when no shared landmark lies inside both ROIs. This is source-availability evidence only: the naming/side conventions, projected anatomy and source role remain unqualified. A provider-pose-assisted development check must be named as such; a functioning image-only E would need the admitted image-derived estimates and failure behavior. Existing 5,206 pose-bearing records can inform representation development after source qualification; they do not supply the missing conditional extent-NO examples.

The pure coordinate adapter is implemented and checked on known transforms and failures; integrating or validating a region-evidence predictor remains separate. A later photographic screen must use fixed named anchors and evaluate other, non-anchor references, not report zero residual at its own defining anchors as accuracy. It must retain the simple position/geometry controls and distinguish extra input information from a better algorithm. Bending, yaw, perspective foreshortening, side ambiguity, incorrect anchors and background contamination can defeat this frame. Distinct 3D anatomy or visible extents can have the same 2D anchor and ROI projection, so this representation is non-identifying in general: identical footprints cannot force identical anatomical labels. Extra qualified image/pose evidence may resolve some cases; otherwise the scientific state can remain UNKNOWN. A more elaborate 2D normalization alone does not remove this ambiguity. If independent geometry or region references show these failures dominate, reject the lightweight candidate rather than increasing confidence in it. No current geometric fit, feature extraction, model inference, new labels, training or identity utility result follows from this specification.

**Software contract and the orientation guard.** The model-free adapter is `anatomical_anchor_coordinates(points, anchors, *, anchor_error_bound=None)` in the existing numerical module. It maps an ordered list of native-frame points; the unchanged `native_region_rgb` sampler supplies the actual floor/ceil exclusive-edge ROI rectangle whose four corners can be passed to this adapter. Do not subtract the ROI origin from the points while leaving the anchors in the original crop frame. Retain every transformed vertex, including rotated edges; do not replace the footprint with a larger axis-aligned box. This stage tests rectangle binding, not an implemented foreground-mask footprint or a trained E forward path.

The numerical interpretation is the exact binary-rational value of each validated float64 input. With `d=t-w`, `g=h-w`, `q=x-w` and `D=det(d,g)`, the same nominal coordinates can be computed as

$$
u(x)=\frac{q^\top d}{d^\top d},\qquad
v(x)=\operatorname{sign}(D)\frac{\det(d,q)}{d^\top d}.
$$

Use exact rational numerators/denominator and convert only the final coordinates to float64. This avoids cancellation in nearly collinear orientation calculations; it is not a certificate that the observed anchors describe the correct anatomy. Malformed/nonfinite inputs and unrepresentable numerical results remain visible errors. Missing anchors, a zero-length axis or exact collinearity instead yield an explicit unavailable geometry feature.

If a caller supplies `epsilon>=0` as a coordinatewise absolute error bound for each of the three anchors in native pixel units, then `||Delta d||_infinity,||Delta g||_infinity<=2epsilon`. Expanding the determinant and applying the triangle inequality gives

$$
|\det(d+\Delta d,g+\Delta g)-D|
\le B=2\epsilon(\|d\|_1+\|g\|_1)+8\epsilon^2.
$$

Thus `|D|>B` is a sufficient orientation-sign condition; equality or overlap is unresolved. Exact rational comparison prevents arithmetic rounding from supplying a false strict separation. The bound is conservative and coordinatewise: rotating an input does not preserve the same numerical error box, even though the nominal coordinate formula is similarity-invariant. A supplied bound is recorded as unvalidated; passing the guard establishes only a conditional orientation property. It does not bound the transformed points, certify triangle membership, calibrate pose error, qualify a visible surface or supply a categorical E target. Without a bound, available coordinates remain nominal and uncalibrated. Nominal anchor-triangle inclusion/extrapolation flags describe the supplied 2D geometry only; even an interior point need not have reliable anatomical support.

The accepted software scope includes synthetic coordinate/invariance/degeneracy checks, native-ROI corner binding and fixed-anchor blur independence. A future image-derived pose estimator can itself change under blur and is not covered by that last check. Same 2D projection or reflected footprint cannot establish same side or physical anatomical extent; anisotropic scaling and perspective fall outside the similarity-invariance claim. No photographic execution, learning or calibration is performed by these checks.

**Admitted provider-pose geometry screen.** The defined comparison uses the unchanged saved pair and bound supplied landmarks, fixing withers, tailbase and throat as construction inputs and excluding them from all scores. Every other shared in-crop name is retained, including coincident-coordinate and nominally extrapolated observations. `anchor_geometry_diagnostic` compares crop-position, anchor-frame and three-point affine transfer. All residuals are evaluated in the target anchor frame: its Euclidean norm equals target native-pixel displacement divided by target withers-to-tailbase length. The affine formula is `(u,v) -> (u+v*(u_t-u_s)/v_s, v*v_t/v_s)`. It is unique because the normalized withers and tailbase are `(0,0)` and `(1,0)` on both sides and the noncollinear source throat has `v_s!=0`; its second matrix column is fixed by the target throat.

Mean and median residuals must both improve on crop position in both directions before retaining any geometry condition. Prefer the ordinary affine control when it passes and is no worse than the anchor frame on all four direction/metric combinations, including ties; retain the anchor frame only when it passes and is no worse than affine on all four and strictly better on at least one. Preserve mixed and inconclusive outcomes. These rules, full-point outputs, zero model/LP execution and the one-pair 60-second ceiling are frozen in the PRD before real scoring. The anchor-frame residual norm is symmetric; the two directions reuse the same point observations and are not independent replicates. Supplied pose is additional input information, not image-only inference, and the evaluation references are held out only from coordinate construction. The screen cannot establish actual ROI extent, readability, anatomical convention validity or fixed-M utility. Its canonical command is `python scripts/inspect_resources.py --anchor-geometry outputs/m2/correspondence_input/report.json --landmark-binding outputs/m2/correspondence_landmarks/report.json`; preserve prior generated artifacts and save a fresh `outputs/m2/anchor_geometry/report.json` for the single admitted execution.

**Decision from the admitted screen.** The [canonical result record](../results/002_m3_pair_benchmark.md#single-pair-anchor-geometry-screen) closes this comparison with `REUSE_AFFINE`. The ordinary control explains the useful improvement over crop position under these inputs; the axis-normalized proposal has no retained superiority claim. All non-anchor scoring points and the retained ROI corner vertices are outside the nominal anchor triangles. That describes extrapolation of those points/vertices, not proof that an entire ROI polygon is disjoint from the triangle. No shared point lies inside both assessed ROIs. Reusing the affine primitive is a development choice, not qualification of a physical surface, a deployed pose estimator or an E label. No replacement run or training follows automatically.

**Fixed-region affine geometry and its checkable meaning.** For each image form the nonsingular anchor matrix $B=[t-w,h-w]$. The standard native-coordinate map is $F_{ab}(x)=w_b+B_bB_a^{-1}(x-w_a)$, with inverse $F_{ba}$ and signed determinant $\det(B_b)/\det(B_a)$. Transfer every ordered corner of the actual sampled rectangle; retain the resulting parallelogram. The implementation `affine_region_geometry` uses exact rational arithmetic on the validated float64 anchors and integer sampling edges. Polygon clipping and areas use those same rational coordinates; JSON and drawings contain final float64 representations.

For regions $A,B$, let $I=F_{ab}(A)\cap B$. Since an invertible affine map preserves intersections, $F_{ba}(I)=A\cap F_{ba}(B)$, and areas scale by $|\det F_{ba}|$. Therefore the forward ratio $|I|/|F_{ab}(A)|$ equals the reverse ratio $|A\cap F_{ba}(B)|/|A|$; the other two directional containment ratios also swap, and IoU agrees in both directions. These identities and exact corner round trips check the software algebra. They cannot independently validate the transform because both directions use the same anchors. Report out-of-image area separately without clipping the estimate in the overlap calculation, and quantify original ROI area outside its anchor triangle rather than inferring it from vertices. These are continuous planar areas, not exact pixel counts or visible animal-surface areas. The native-pixel overlays are generated from the same report polygons with translation only. No overlap threshold supplies an extent label, no guessed anchor-error bound supplies physical stability, and no independent anatomical reference is introduced by this check.

**Possible contribution.** A supported contribution would be a learned, region-bound evidence mechanism that uses anatomical location and native readability, expresses unavailable evidence honestly, and improves fixed-M coverage under matched risk, information and supervision controls. Anatomy-aware features, coordinate normalization and relation heads are reused tools. This proposal alone establishes neither novelty nor benefit; its purpose is to make the next discriminating implementation concrete while preserving the original research question.


### 9.19 Selected instantiation: regional evidence crossing cost

**Decision and novelty boundary (2026-10-30).** Complete the query-specific crossing operator from Section 9.16 and test it, later, as the only added mechanism on a matched local direct-risk verifier. Do not return to another unconstrained global-vector fit. The data support a need to test spatial information, not a conclusion that it helps: the selected global shallow diagnostic improved five of six nominated TUNE ranking points but worsened SAME at 25% coverage, while both global heads had a large FIT/TUNE probability-loss gap. The older one-pair query-gap selector also failed its two-control rule. These contrary observations remain part of the rationale.

[WildFusion](https://arxiv.org/html/2408.12934v1) already fuses calibrated global/local similarities. [Doppelgangers](https://arxiv.org/html/2309.02420) already learns pair verification from spatial keypoint/match distributions. [WildMatch](https://arxiv.org/html/2610.07384v1) adapts local matching using identity supervision, which does not specify shared visible anatomy. [Interval Hungarian assignment sensitivity](https://cse-robotics.engr.tamu.edu/dshell/papers/ijrr2011interval.pdf) and [partial-transport cost profiles](https://openreview.net/pdf?id=gwcQajoXNF) preclude claiming intervals, partiality or sensitivity as new by themselves. The narrower candidate is a declared region query's evidence-flip cost, with finite-precision outer certificates and a matched-information empirical test. A bounded search does not establish priority or exhaustive originality.

For fixed costs, capacities, rejection price and a query `W`, use the two event costs in Proposition 16. They ask how much additional objective cost is needed to admit support below or above a threshold. The threshold has support-mass units, not a label or probability. A useful event is available at inference through an automatic or separately qualified region query; an answer-supplied ROI cannot be an undisclosed candidate-only input. The first software API receives coefficients, not images or anatomical labels. Qualification of a photographic cost/query producer remains separate.

**Finite certificate construction.** Put `h=C-2rho`, `k=rho(sum a+sum b)` and `B_ij=min(a_i,b_j)`. For an event `q·P<=t`, arbitrary `u,v,lambda>=0` give

$$
\ell=k-a^Tu-b^Tv-\lambda t+
\sum_{ij}B_{ij}\min(0,h_{ij}+u_i+v_j+\lambda q_{ij}).
$$

Every exact event-feasible plan gives an upper bound `u_event=J(P)`. The lower event uses `(q,t)=(W,tau)`; the upper event uses `(-W,-tau)`. Without the event, set `lambda=0` for the base problem. If certified base and event optima lie in `[l_base,u_base]` and `[l_event,u_event]`, respectively, then

$$
d_\sigma\in[\max(0,l_{event}-u_{base}),\ u_{event}-l_{base}].
$$

**Proof.** On an event-feasible point, adding the three nonpositive constraint violations times nonnegative multipliers cannot increase the objective. Minimizing this Lagrangian over the implied independent box `0<=P_ij<=B_ij` gives `ell`; hence it is a lower bound without assuming exact solver stationarity. The feasible point bounds the event minimum above. Subtract intervals and intersect with the known nonnegative gap domain. All comparisons use exact rational interpretations of supplied float64 coefficients; floating outputs are rounded outward. These are classical weak-duality certificates specialized to this problem, not new biological or statistical guarantees.

Construct exact capacity-feasible candidates with the existing nonnegative-plan/common-scaling projection. For a downward event with nonnegative threshold, scaling by `tau/(W·P)` when needed preserves capacity feasibility and meets the event exactly. For an upward event, obtain a capacity-feasible witness `Q` whose support meets the threshold; if a candidate `P` falls short, the convex mixture with coefficient `(tau-W·P)/(W·Q-W·P)` meets it. The formulas change a numerical witness, not the scientific costs or reference labels.

Independently certify maximum attainable support by minimizing `-W·P` on the capacity polytope. Its exact feasible witness gives a lower support bound and its dual certificate gives an upper bound. A threshold above the upper bound proves upward infeasibility. A threshold above the witness but not above the upper bound leaves feasibility unresolved; do not invent an infinite gap. A negative threshold proves downward infeasibility because `W,P>=0`. Distinguish these mathematical infeasible events, unresolved numerical feasibility and an unexpected failed solve. The solver-free verifier must recompute feasibility, lower/upper objective bounds, gap intervals and outward projections from witnesses rather than trust reported scalars.

**Proposition 19: unconstrained positive-edge screening is insufficient for an upward query.** Let one row and column each have capacity one, `C=3`, `rho=1`, `W=1`, and threshold `tau=1/2`. The objective is `J(p)=2+p` for `0<=p<=1`; its optimum rejects all mass at cost two. The upward event requires `p>=1/2`, has minimum cost `5/2` and gap `1/2`. Deleting the positive reduced-cost edge is safe for the unconstrained optimum but destroys this feasible event. QED. The crossing reference implementation therefore retains all original edges. Any later query-aware pruning requires its own containment proof and measured benefit.

**Why the selected quantity is not an automatic source of information.** Proposition 16's two three-cell examples share a chosen optimum, global assignment multiplicity and mean-plan entropy, but differ in regional consequences. That establishes nonredundancy relative to those summaries. It does not establish new information relative to a verifier given the same full costs/query/visual inputs (Section 6.4), nor a finite-data advantage. If a query is only an affine function of the cost and total matched mass, its support reduces to those quantities; such a feature is not evidence of a regional mechanism. The later controls must expose this degeneracy, alternative alignments, rejection and local margins under equal input access.

**Input gate and computational scope.** The [six-crop owner-local check](../results/002_m3_pair_benchmark.md#first-real-bounded-raw-spatial-interface) now retains raw DINOv2 grids and passes its input/cache criterion. It does not qualify anatomy, readability or identity utility. MiewID pre-GeM maps remain a static alternative with an inferred untested lattice. A population cache and local learning remain unadmitted until their own input, control, reference and compute conditions are frozen. The prospective matched-risk ablation in the PRD uses automatic rectangular queries as computational features, without renaming them anatomical evidence or relaxing the original E reference requirements.

**Fixed-query feasibility and information boundary for that ablation.** On the complete 64-by-64 graph with capacities `1/64`, let `A_r,B_s` each contain the 16 cells of one quadrant and let `W_rs` indicate their Cartesian product. Row/column capacities bound query support by `1/4`. The plan with mass `1/1024` on every one of the 256 block edges and zero elsewhere attains `1/4` without exceeding any capacity. Therefore the exact maximum is `1/4`; the zero plan is a downward witness and half the block plan is an upward witness at `tau=1/8`. Both crossing events are feasible for every finite cost matrix. This is a polytope statement, not a matched-surface or visibility claim. A numerical unknown status is not a new scientific state of these quadrants.

For complete common inputs `X` and deterministic crossing features `G=g(X)`, `sigma(X,G)=sigma(X)`, so `E[Z|X,G]=E[Z|X]` under the same target distribution. The unrestricted Bayes log-loss improvement is zero; Section 6.4 does not supply an additional-information argument in this case. Any observed improvement must instead be conditional on finite model capacity, computation, optimization or regularization. This is why the proposed direct control receives raw tokens, complete costs, coordinate-defined queries and shared estimates, and a wider control is retained. The standard identity is a claim boundary, not a novel theorem or a guarantee that the selected small networks approximate the optimization operator.


### 9.20 Exact fixed-query batch certification

This repair implements the same fixed coefficient problems as Section 9.19; it does not change the evidence definition. The measured reference profile spent 74.31% of its pair-body time in standalone and read-back verification, and its 2.15165-second kernel phase alone exceeded the 0.46875-second planning screen. Those observations motivate shared certification, not a claim that the following changes achieve the necessary speedup. The original producer/verifier and its historical source bindings stay unchanged.

**Shared base and analytic support.** All seventeen queries have identical `C`, uniform row/column capacities `1/64` and rejection price one. Their unconstrained optimum is therefore the same scalar `j_*`; one enclosing base certificate is valid in every difference of optima. Quadrant support maxima are `1/4` and the global maximum is `1`, by Section 9.19's capacity-cut and feasible-witness argument. A sparse matching between the 16 selected rows and 16 selected columns, with mass `1/64` per edge, also attains the quadrant cut; the diagonal matching attains the global cut. Both event slices are nonempty at their fixed half-maximum thresholds. The producer consequently needs one base LP and two event LPs for each query: `1+2*17=35`, rather than `4*17=68`. This is an exact call-accounting reduction of 33/68 (48.53%), not a runtime bound.

**Exact integer residual evaluation.** Write `h=C-2` and `J(P)=2+sum(h_ij P_ij)`. In a downward event use `(q,t)=(W,tau)`; in an upward event use `(-W,-tau)`. Let all nonnegative row, column and event multipliers be dyadic rationals, as the float64 solver interface supplies. Choose `S=2^k` so that every `S C_ij`, `S u_i`, `S v_j` and `S gamma` is an integer. Denote those integers by `c_ij`, `u'_i`, `v'_j` and `g`. The reduced-objective lower bound is exactly

$$
\ell_{red}=\frac{-\sum_i u'_i-\sum_j v'_j-(64t)g+
\sum_{i,j}\min\{0,c_{ij}-2S+u'_i+v'_j+gq_{ij}\}}{64S}.
$$

Here `q` is binary or negative binary and `64t` is one of `8,-8,32,-32`; the base certificate takes `gamma=0`. The numerator is an integer. This is algebraically the same box-corrected Lagrangian bound as the reference, since `B_ij=1/64`. It is neither a rounded residual nor a stationarity approximation. Arbitrary-precision integers are required: subnormal binary64 coefficients may need `k=1074`, and fixed-width integer shifts can overflow. Convert the final integer quotient to a rational once, and round only the exposed float projections outward. Reject a non-dyadic dual under the declared batch schema rather than silently approximate it or fall back to another verifier.

**Sparse primal proof.** A strictly increasing list of original edge indices with positive canonical rational masses defines a full plan by setting all omitted entries to exact zero. Check all affected row/column sums, the signed query inequality and the objective dot product exactly. The masses need not be dyadic: feasibility scaling and convex mixing can create odd denominators. This encoding loses no primal information and is not edge screening. Every one of the 4,096 original edges still contributes to the dual residual sum above, whether or not its primal mass is zero. Storage is proportional to the number of nonzero witness entries; no low-density or speed guarantee is assumed for an arbitrary valid witness.

Each feasible primal plan gives an exact upper bound `2+sum(h_ij P_ij)`. Adding two to the reduced lower bound and subtracting the shared base interval gives the same valid event-gap enclosure as Section 9.19. Downward scaling and upward mixing preserve feasibility by the existing proof. Distinct feasible maximum-support witnesses may produce slightly different repaired upper enclosures from the single-query producer; equality of plans or rounded widths is not required. Per-witness objective bounds must agree exactly with the reference Fraction formulas, and independently certified intervals for the same optimum must be consistent.

**Reference bridge and claim boundary.** Materialize dense primal vectors only on the comparison path. For the maximum-support certificate, use objective `-W`, row prices one on the selected source rows and zero elsewhere, zero column prices, and the analytic primal witness. The reference lower and upper objectives then both equal `-1/4` or `-1`. This reconstructs the original certificate schema without another LP. The old verifier provides a separate arithmetic implementation for checking the new integer certificate path. Neither verifier authenticates solver history or photographic semantics; formal run metadata owns provenance. Synthetic equivalence and tamper checks can accept this software repair, but another declared real profile is needed to establish runtime, and identity utility remains a separate experiment.
