# Analytical extension: unequal incentives, unequal opportunities to verify

This note specifies the analytical results and the two-dimensional computational
experiment added on the epistemic-inequality branch. It does not claim that a
simulation is empirical validation of human behaviour.

## 1. The checking threshold with separate gain and loss stakes

For an item believed genuine with probability \(p\), define

\[
A_i = g s_i^g,\qquad B_i = \ell s_i^\ell,
\]

where \(g\) is the gain from sharing a genuine item, \(\ell\) is the loss from
sharing a fake, and \(s_i^g,s_i^\ell\) are the agent's gain and loss stakes.
The expected utilities of sharing and discarding are

\[
U_i^{S}(p)=pA_i-(1-p)B_i,\qquad U_i^{D}(p)=0.
\]

If the checker has perceived true-positive rate \(\hat t_i\), false-positive
rate \(\hat f_i\), and informativeness \(\hat J_i=\hat t_i-\hat f_i\), checking
has expected utility

\[
U_i^{C}(p)=-c+p(1-\hat f_i)A_i
 -(1-p)(1-\hat t_i)B_i.
\]

The difference \(U_i^C-U_i^S\) decreases with \(p\), while
\(U_i^C-U_i^D\) increases with \(p\). The maximum of the minimum of these
two differences occurs where sharing and discarding tie:

\[
p_i^*=\frac{B_i}{A_i+B_i}.
\]

At that point,

\[
\max_p \min\{U_i^C-U_i^S,\ U_i^C-U_i^D\}
=\frac{A_iB_i}{A_i+B_i}\hat J_i-c.
\]

Consequently, checking strictly dominates both alternatives for some interval
of item beliefs if and only if

\[
\boxed{\hat J_i>\theta_i
=c\left(\frac{1}{g s_i^g}+\frac{1}{\ell s_i^\ell}\right).}
\]

This recovers the paper's threshold when \(s_i^g=s_i^\ell=s_i\):

\[
\theta_i=\frac{c}{s_i}\left(\frac{1}{g}+\frac{1}{\ell}\right).
\]

In the current engine, \`gamma\` controls the gain stake and \`gamma_loss\`
controls the loss stake. With mean-degree scaling,

\[
s_i^g=(k_i/\bar k)^{\gamma_g},\qquad
s_i^\ell=(k_i/\bar k)^{\gamma_\ell}.
\]

Thus the analytical threshold is directly comparable to the engine's
per-agent threshold. The new experiment varies \((\gamma_g,\gamma_\ell)\)
jointly, rather than varying one exponent at a time.

## 2. A threshold proposition and a finite-sample learning trap

**Proposition 1 (existence of a profitable checking region).** Suppose the
gain and loss stakes \(A_i=g s_i^g\) and \(B_i=\ell s_i^\ell\) are positive,
and perceived rates satisfy \(0\leq\hat t_i,\hat f_i\leq1\).
For any checking cost \(c\geq0\), there is a non-empty open interval of item
beliefs \(p\in(0,1)\) for which checking strictly dominates both sharing and
discarding if and only if

\[
\hat J_i>\theta_i
=c\left(\frac{1}{A_i}+\frac{1}{B_i}\right).
\]

**Proof.** Write the payoff differences as

\[
\Delta_S(p)=U_i^C(p)-U_i^S(p)
=-c-p\hat f_i A_i+(1-p)\hat t_iB_i,
\]

\[
\Delta_D(p)=U_i^C(p)-U_i^D(p)
=-c+p(1-\hat f_i)A_i-(1-p)(1-\hat t_i)B_i.
\]

The first is weakly decreasing in \(p\), the second weakly increasing. Their
minimum is therefore maximized at their intersection, which is the
share/discard indifference point \(p_i^*=B_i/(A_i+B_i)\). At that point,

\[
\Delta_S(p_i^*)=\Delta_D(p_i^*)
=\frac{A_iB_i}{A_i+B_i}(\hat t_i-\hat f_i)-c.
\]

This common value is positive exactly when \(\hat J_i>
c(1/A_i+1/B_i)\). Since \(p_i^*\in(0,1)\) and both differences are
continuous, strict positivity at the intersection is equivalent to a
non-empty open interval around it. \(\square\)

**Proposition 2 (positive probability of an absorbing learning trap).**
Consider the one-agent first-passage process in the file trapmodel.py.
Suppose each checked item is independently fake with probability \(q\) in
\((0,1)\); conditional checker outcomes are independent, with \(0<t<1\) and
\(0<f<1\); the Beta priors have positive parameters; and every checked
item's truth and checker outcome are observed by the agent. Assume the
agent initially checks with \(\hat J_0>\theta\), and the verifier is
objectively worth using, \(t-f>\theta>-1\). If the agent stops permanently at
the first check count \(\tau\) for which \(\hat J_\tau\leq\theta\), then:

1. without stopping, the posterior means of TPR and FPR converge almost
   surely to \(t\) and \(f\), respectively, and \(\hat J_n\to t-f\);
2. with stopping, \(P(\tau<\infty)>0\), despite the verifier's true
   informativeness exceeding the checking threshold.

**Argument.** Under continued sampling, both item classes occur infinitely
often almost surely, and the Beta posterior means are consistent. For the
second statement, consider a finite sequence containing repeated false
negatives on fake items and false positives on genuine items. As the number
of such pairs grows, the posterior mean TPR approaches zero and the posterior
mean FPR approaches one, so posterior informativeness approaches \(-1\).
Because \(\theta>-1\), a finite number of pairs is sufficient to cross the
barrier. Each pair has positive probability
\(q(1-t)(1-q)f\), so the finite sequence has positive probability. After the
crossing, the stopping rule prevents the subsequent observations that would
otherwise restore the posterior toward the true quality. \(\square\)

The second proposition is a statement about the stylized one-agent process,
not a claim that every person will stop or that the calibrated real-world
sampling process is stationary. In the network model, the share of fake items
among checked observations is endogenous; trapmodel.py uses an i.i.d. sequence with fixed \(q\)
as a tractable approximation and is compared with network simulation.

## 3. Ex-ante population groups

Let \(J\) be the checker's true informativeness and \(J_{i0}\) the initial
perceived informativeness of agent \(i\). Under the main paper's ordering
\(J_{i0}\leq J\), the threshold divides the population into:

1. **Economically priced out:** \(\theta_i\geq J\). Even a perfectly informed
   user would not find checking worthwhile.
2. **Viable but initially inactive:** \(J_{i0}\leq\theta_i<J\). Checking could
   pay at the true quality, but the initial belief is insufficient to start.
3. **Initially eligible:** \(\theta_i<J_{i0}\). These agents start with enough
   trust to consider checking.

Among initially eligible agents, a later adverse sequence of checker outcomes
can still push posterior trust below \(\theta_i\). This is the dynamic
first-passage trap studied in \`trapmodel.py\`. It differs from the ex-ante
viable-but-inactive group: both may be inactive in the observed simulation,
but their histories and counterfactual opportunities differ.

The code also reports the logically possible case \(J_{i0}>J\), where an
agent initially considers checking but the checker is not economically
worthwhile at its true quality. This makes the partition exhaustive without
assuming that initial beliefs are always pessimistic.

For common exponents \(\gamma_g=\gamma_\ell=\gamma\), relative stakes imply

\[
\theta(k)=c(1/g+1/\ell)(k/\bar k)^{-\gamma}.
\]

In the main case, the ex-ante shares are determined by the empirical degree
distribution \(F_k\). For \(0<J_0<J\) and \(\gamma>0\),

\[
P_{\mathrm{priced}}=F_k(k_J),\qquad
P_{\mathrm{viable,\ inactive}}=F_k(k_{J_0})-F_k(k_J),
\]

\[
P_{\mathrm{initially\ eligible}}=1-F_k(k_{J_0}),
\]

where \(k_x=\bar k[c(1/g+1/\ell)/x]^{1/\gamma}\), with boundary cases
handled by the distribution's support. With separate exponents the threshold
need not be a single power law, but the same shares follow by evaluating the
threshold at each observed degree.

With distinct non-negative audience exponents, the threshold is

\[
\theta(k)=\frac{c}{g}(k/\bar k)^{-\gamma_g}
+\frac{c}{\ell}(k/\bar k)^{-\gamma_\ell}.
\]

For \(c>0\), this function is non-increasing in \(k\), and strictly decreasing
whenever at least one exponent is positive:

\[
\frac{d\theta}{dk}
=-\frac{c\gamma_g}{g\bar k}(k/\bar k)^{-\gamma_g-1}
-\frac{c\gamma_\ell}{\ell\bar k}(k/\bar k)^{-\gamma_\ell-1}<0.
\]

Thus each non-degenerate ex-ante boundary \(x\in\{J_0,J\}\) has at most one
critical degree \(k_x\), defined by \(\theta(k_x)=x\). The same CDF group-share
formulas apply, with the appropriate boundary cases when \(x\) lies outside
the range of \(\theta(k)\) on the observed degree support. If both exponents
are zero, \(\theta(k)\) is constant and the ex-ante partition is all-or-none
at each threshold comparison. This monotonicity explains why the ex-ante
classes remain ordered by audience size even when gains and penalties scale
differently.

**Exact Twitter-network baseline.** Applying the default parameters to
the reconstructed 14,128-node network (mean degree 252.4589) gives
\(k_J=27.05\) and \(k_{J_0}=56.80\). The ex-ante partition is 4,240
agents (30.01%) priced out, 1,566 (11.08%) viable but initially inactive,
and 8,322 (58.90%) initially eligible. Because degree is integer-valued,
these correspond to degrees \(k\leq27\), \(28\leq k\leq56\), and
\(k\geq57\), respectively. These are deterministic shares implied by
the observed network degree sequence and baseline payoffs; they are not
the dynamic share who eventually stop checking.

**Ex-ante comparative statics across audience exponents.** Applying the
same threshold formula to every node in the reconstructed Twitter degree
sequence gives the following group shares before any simulation dynamics or
checker outcomes. Entries are percentages; columns are economically priced
out, viable but initially inactive, and initially eligible, respectively.

| Gain exponent \\(\\gamma_g\\) | Loss exponent \\(\\gamma_\\ell\\) | Priced out | Viable, initially inactive | Initially eligible |
|---:|---:|---:|---:|---:|
| 0.0 | 0.0 | 0.00 | 0.00 | 100.00 |
| 0.0 | 0.5 | 0.00 | 4.11 | 95.89 |
| 0.0 | 1.0 | 17.92 | 9.56 | 72.52 |
| 0.0 | 1.5 | 30.45 | 8.78 | 60.77 |
| 0.5 | 0.0 | 4.11 | 10.04 | 85.86 |
| 0.5 | 0.5 | 6.87 | 13.94 | 79.20 |
| 0.5 | 1.0 | 21.64 | 10.71 | 67.65 |
| 0.5 | 1.5 | 31.98 | 9.41 | 58.61 |
| 1.0 | 0.0 | 25.01 | 10.75 | 64.23 |
| 1.0 | 0.5 | 26.35 | 11.18 | 62.46 |
| 1.0 | 1.0 | 30.01 | 11.08 | 58.90 |
| 1.0 | 1.5 | 35.77 | 9.80 | 54.43 |
| 1.5 | 0.0 | 37.13 | 8.98 | 53.89 |
| 1.5 | 0.5 | 37.91 | 8.87 | 53.22 |
| 1.5 | 1.0 | 38.97 | 9.27 | 51.77 |
| 1.5 | 1.5 | 41.10 | 9.07 | 49.83 |

This table is an exact evaluation of the ex-ante threshold on the observed
degree sequence, not an outcome of the agent-based simulation. It isolates
the incentive-based composition of the population before stochastic learning,
sharing, or stopping can affect who checks.

**Interpretation.** Flat stakes (`gamma_gain = gamma_loss = 0`) put all agents above the initial-trust threshold: the checker is worth trying for everyone at the outset, though some may still stop after adverse outcomes. Increasing audience dependence creates an economic exclusion margin. At the upper-right grid corner (1.5, 1.5), 41.1% are priced out and 49.8% remain initially eligible. The viable-but-initially-inactive group is largest at intermediate scaling (13.9% at 0.5, 0.5). Under the baseline payoff ratio (g=1, \\ell=2), changing the gain exponent alone to 1 prices out 25.0%, compared with 17.9% when only the loss exponent is 1; the gain-side term has twice the coefficient in the threshold expression.

**Candidate figure caption.** *Ex-ante composition of the Twitter news-sharing network by audience-incentive scaling.* Each panel shows the population share classified as (A) economically priced out, (B) viable but initially inactive, and (C) initially eligible, as the exponent governing the gain from sharing a genuine item (`gamma_gain`) and the exponent governing the loss from sharing a fake item (`gamma_loss`) vary. Classification evaluates the analytical checking threshold on the observed 14,128-node degree sequence; no cascades or stochastic learning are simulated. White outlines mark the published linear/linear baseline. Values are percentages.

## 4. What is measured

The analytical module reports:
- ex-ante threshold-group shares (including the initially active but
  economically non-viable edge case);
- trust dispersion (standard deviation and variance);
- trust calibration (bias, MAE, MSE and RMSE relative to true \(J\));
- the shares over- and underestimating checker quality.

The simulation script additionally reports the existing dynamic trapped
share, verification rates overall and by degree tercile, fake-sharing
correlation with degree, and the maximum numerical discrepancy between the
analytical threshold and the engine threshold.

This separates three ideas that should not be conflated:
(i) economic exclusion from verification, (ii) an ex-ante learning barrier
created by low starting trust, and (iii) dynamic abandonment after adverse
experience. It also separates trust inequality from trust miscalibration:
a population can be uniformly miscalibrated or unequally calibrated.

## 5. Reproducible computational experiment

Run unit tests:

~~~bash
cd model
python -m unittest discover -s tests -v
~~~

Run a small self-contained smoke experiment:

~~~bash
python epistemic_inequality_experiments.py --network hk --N 300 --reps 2 \
  --T 300 --burn 150 --gain-exponents 0,0.5,1 --loss-exponents 0,0.5,1 \
  --out ../data/epistemic_inequality_smoke
~~~

Run the paper-scale design on the Twitter network (after obtaining network
files as described in the repository README):

~~~bash
python epistemic_inequality_experiments.py --network twitter --reps 10 \
  --out ../data/epistemic_inequality
~~~

The default design is a \(4\times4\) grid over gain and loss exponents
\(\{0,0.5,1,1.5\}\), with 10 independent replicates per cell. Seeds are shared
across exponent pairs to reduce variation in comparisons. The raw CSV contains
replicate-level output; the summary CSV contains means, standard deviations
and Student-\(t\) 95% confidence half-widths. Existing one-dimensional
penalty and stakes experiments remain unchanged.

## 6. Scope and interpretation

**What is unequal in the baseline model.** With the default `feedback=1`,
every agent reached by an item learns whether that item was genuine or fake
and updates its belief about the base rate (and the first sender's record).
Only agents who pay to check update their beliefs about the checker's TPR and
FPR. The baseline therefore models unequal opportunities to use a verifier
and to learn its reliability; it does **not** assume that reached non-checkers
are denied the ground truth of the items they encounter. The phrase
"epistemic inequality" should be used in that narrower, explicit sense unless
a separate partial-feedback or information-access mechanism is introduced.


This extension does not alter the published simulation engine or its
baseline results. It adds analytical functions that mirror the engine and a
reproducible joint sensitivity design. Each run checks that the independently
computed threshold matches the engine threshold.

No human experiment, social-learning mechanism, or forward-looking agent is
implemented here. Those would change the behavioural assumptions and should
be treated as separate future extensions. The computational experiment is
not, by itself, evidence that the same causal mechanism operates in real
populations.
