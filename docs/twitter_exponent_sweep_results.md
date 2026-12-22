# Twitter audience-incentive exponent sweep

## Design

We ran a \(4\times4\) grid over the audience exponents governing the gain
from sharing a genuine item (\(\gamma_g\)) and the loss from sharing a fake
item (\(\gamma_\ell\)). Each of the 16 cells has 10 independent simulation
replicates (160 runs total). The simulations use the exact Twitter news-sharing
network reconstructed from the pinned raw SimSoM archive: 14,128 nodes and
1,783,370 reciprocal edges in its largest connected component.

The settings are the paper's main values: fake-item prevalence \(\phi=0.3\),
checking cost \(c/g=0.05\), fake-sharing penalty \(\ell/g=2\), checker TPR
\(=0.80\), FPR \(=0.10\), 2,000 items per run and a 1,000-item burn-in.
Audience stakes are \(s_i^g=(k_i/\bar k)^{\gamma_g}\) and
\(s_i^\ell=(k_i/\bar k)^{\gamma_\ell}\). The original linear/linear
specification is \((1,1)\); the constant-penalty comparison is \((1,0)\).

The same initial seed is used across exponent pairs for each replicate. This
shares initial random-number seeds, graph and prior draws, but does **not**
make the resulting trajectories strictly paired: decisions differ by setting,
so the subsequent random streams can diverge.

The table reports each cell's mean and 95% Student-\(t\) confidence half-width
over its 10 runs. The Hartigan dip is the unscaled statistic (dip4 divided by
4); the existing simulation summary stores four times the dip.

## Results

### Trust distribution and calibration

| Gain exp. | Loss exp. | Degree–fake-share Spearman \(\rho\) | Hartigan dip | Trust SD | Trust MSE |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | +0.153 ± 0.041 | 0.007 ± 0.001 | 0.120 ± 0.002 | 0.016 ± 0.000 |
| 0 | 0.5 | −0.727 ± 0.005 | 0.062 ± 0.001 | 0.170 ± 0.001 | 0.036 ± 0.001 |
| 0 | 1 | −0.682 ± 0.004 | 0.158 ± 0.003 | 0.189 ± 0.001 | 0.058 ± 0.001 |
| 0 | 1.5 | −0.632 ± 0.005 | 0.157 ± 0.001 | 0.190 ± 0.001 | 0.071 ± 0.001 |
| 0.5 | 0 | +0.575 ± 0.013 | 0.072 ± 0.000 | 0.176 ± 0.002 | 0.040 ± 0.001 |
| 0.5 | 0.5 | −0.648 ± 0.009 | 0.104 ± 0.000 | 0.183 ± 0.002 | 0.046 ± 0.001 |
| 0.5 | 1 | −0.726 ± 0.002 | 0.163 ± 0.000 | 0.192 ± 0.001 | 0.059 ± 0.001 |
| 0.5 | 1.5 | −0.669 ± 0.003 | 0.175 ± 0.002 | 0.192 ± 0.001 | 0.069 ± 0.001 |
| 1 | 0 | +0.415 ± 0.031 | 0.148 ± 0.002 | 0.193 ± 0.001 | 0.071 ± 0.001 |
| 1 | 0.5 | −0.208 ± 0.016 | 0.170 ± 0.002 | 0.191 ± 0.001 | 0.064 ± 0.001 |
| 1 | 1 | −0.646 ± 0.006 | 0.189 ± 0.002 | 0.193 ± 0.001 | 0.067 ± 0.001 |
| 1 | 1.5 | −0.691 ± 0.003 | 0.178 ± 0.000 | 0.191 ± 0.001 | 0.071 ± 0.000 |
| 1.5 | 0 | +0.522 ± 0.022 | 0.107 ± 0.002 | 0.184 ± 0.001 | 0.087 ± 0.001 |
| 1.5 | 0.5 | +0.177 ± 0.053 | 0.122 ± 0.003 | 0.189 ± 0.001 | 0.081 ± 0.001 |
| 1.5 | 1 | −0.416 ± 0.023 | 0.147 ± 0.002 | 0.190 ± 0.001 | 0.075 ± 0.001 |
| 1.5 | 1.5 | −0.603 ± 0.007 | 0.166 ± 0.001 | 0.191 ± 0.001 | 0.077 ± 0.001 |

Trust SD measures dispersion; trust MSE measures calibration against the
checker’s true informativeness \(J=0.70\). The dip measures multimodality.
These statistics are not interchangeable.

### Diffusion, participation and welfare

| Gain exp. | Loss exp. | Reach gap | Sen welfare | Ever checked | Below threshold at end | Checked, then stopped |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0.650 ± 0.016 | 0.785 ± 0.010 | 0.991 ± 0.003 | 0.018 ± 0.001 | 0.018 ± 0.001 |
| 0 | 0.5 | 0.502 ± 0.017 | 0.758 ± 0.009 | 0.876 ± 0.002 | 0.080 ± 0.002 | 0.039 ± 0.002 |
| 0 | 1 | 0.403 ± 0.026 | 0.702 ± 0.012 | 0.686 ± 0.005 | 0.128 ± 0.002 | 0.033 ± 0.002 |
| 0 | 1.5 | 0.328 ± 0.011 | 0.706 ± 0.022 | 0.571 ± 0.003 | 0.113 ± 0.001 | 0.025 ± 0.001 |
| 0.5 | 0 | 0.492 ± 0.018 | 0.455 ± 0.013 | 0.857 ± 0.000 | 0.154 ± 0.002 | 0.053 ± 0.002 |
| 0.5 | 0.5 | 0.549 ± 0.020 | 0.714 ± 0.009 | 0.792 ± 0.000 | 0.194 ± 0.002 | 0.054 ± 0.002 |
| 0.5 | 1 | 0.439 ± 0.016 | 0.741 ± 0.008 | 0.674 ± 0.001 | 0.153 ± 0.002 | 0.046 ± 0.002 |
| 0.5 | 1.5 | 0.381 ± 0.021 | 0.703 ± 0.012 | 0.581 ± 0.001 | 0.128 ± 0.001 | 0.034 ± 0.001 |
| 1 | 0 | 0.323 ± 0.024 | 0.291 ± 0.029 | 0.611 ± 0.004 | 0.144 ± 0.002 | 0.036 ± 0.002 |
| 1 | 0.5 | 0.386 ± 0.021 | 0.328 ± 0.014 | 0.623 ± 0.000 | 0.148 ± 0.002 | 0.036 ± 0.002 |
| 1 | 1 | 0.464 ± 0.020 | 0.642 ± 0.017 | 0.587 ± 0.001 | 0.147 ± 0.002 | 0.036 ± 0.002 |
| 1 | 1.5 | 0.405 ± 0.015 | 0.734 ± 0.009 | 0.544 ± 0.000 | 0.129 ± 0.001 | 0.031 ± 0.001 |
| 1.5 | 0 | 0.239 ± 0.017 | 0.237 ± 0.032 | 0.473 ± 0.008 | 0.116 ± 0.002 | 0.027 ± 0.002 |
| 1.5 | 0.5 | 0.272 ± 0.019 | 0.279 ± 0.028 | 0.511 ± 0.003 | 0.118 ± 0.002 | 0.029 ± 0.002 |
| 1.5 | 1 | 0.337 ± 0.024 | 0.297 ± 0.011 | 0.518 ± 0.000 | 0.121 ± 0.002 | 0.028 ± 0.002 |
| 1.5 | 1.5 | 0.397 ± 0.013 | 0.595 ± 0.022 | 0.498 ± 0.000 | 0.119 ± 0.002 | 0.028 ± 0.002 |

“Below threshold at end” is the existing dynamic trapped classification: final
estimated checker quality is at or below the agent's threshold. It includes
agents who never started as well as users who later stopped. “Checked, then
stopped” is the subset who checked at least once and finish below threshold.
The reach gap is the model's mean reach of genuine items minus mean reach of
fake items. Sen welfare is the model's normalized-payoff welfare index, not a
real-world welfare estimate.

## Main interpretation

**1. The loss-side audience exponent governs the sign of the degree–fake-share association in this grid.** When
\(\gamma_\ell=1\) or \(1.5\), the association is negative at all four gain
exponents. With a constant penalty (\(\gamma_\ell=0\)), it is positive at all
four gain exponents. At \(\gamma_\ell=0.5\), it is usually negative, with one
positive, relatively modest cell at \((1.5,0.5)\).

The repository's earlier Twitter benchmark reports a data correlation of
\(+0.36\). The new linear-gain/constant-penalty cell \((1,0)\) produces
\(+0.415\pm0.031\), the closest of the positive cells to that point estimate.
Its model confidence interval is approximately \([0.384,0.446]\), so it
does not contain \(+0.36\); the data-side uncertainty and exact estimand
comparability are not established here. Treat this as a closer descriptive
match in sign and magnitude, not as a statistical fit or validation.

**2. The better sign match comes with a material model trade-off.** Relative
to the published \((1,1)\) baseline, the \((1,0)\) case reduces the mean
Hartigan dip from \(0.1895\) to \(0.1481\), but trust SD is essentially
unchanged (\(0.1926\) to \(0.1928\)) and trust MSE rises slightly
(\(0.0673\) to \(0.0710\)). The reach gap falls from \(0.4639\) to \(0.3234\),
and Sen welfare from \(0.6421\) to \(0.2909\). The reduction in the dip
therefore should not be described as a general reduction in trust inequality
or improved calibration: dispersion persists, calibration is slightly
worse, and the model's diffusion/welfare outcomes deteriorate.

**3. Making both stakes audience-independent nearly removes the one-checker
bifurcation, but does not reproduce the observed correlation benchmark.**
At \((0,0)\), 99.1% check at least once, the dip is \(0.0070\), trust SD is
\(0.1201\), trust MSE is \(0.0158\), and Sen welfare is \(0.7852\). However,
the degree–fake-share correlation is only \(+0.153\), well below the
repository's \(+0.36\) data point estimate. Thus this corner does not resolve
the joint empirical-pattern trade-off either.

**4. There is no single setting in this grid that simultaneously reproduces
the positive degree–fake-share benchmark and retains the baseline welfare
level.** The positive-correlation cells tend to have lower reach gaps and
lower Sen welfare than the baseline. This suggests the one-dimensional
constant-penalty result is not a free correction: how gains and penalties
scale together matters for both the trust distribution and the diffusion
outcomes.

## Scope and caveats

- The sweep varies incentive scaling in the existing **one-checker** model.
  It does not rerun the two-checker loyalty experiment; the repository's
  existing two-checker results remain a separate computational result.
- The degree–fake-share statistic in the simulation is Spearman's
  correlation between degree and each agent's fake share among agents who
  shared at least five items. The \(+0.36\) comparison is the empirical
  benchmark reported in the existing repository's Table S1. Do not assume
  these are identical estimands without checking the underlying data
  construction.
- Each cell has 10 stochastic runs. Confidence half-widths are two-sided 95%
  Student-\(t\) intervals across those runs. They capture run-to-run
  simulation variation under the fixed parameter settings, not uncertainty
  in model structure, input network measurement, or parameter calibration.
- The simulation is a computational comparative-static exercise. It does
  not establish that the same causal mechanism operates in human populations.
- The full replicate-level and summary output is in the GitHub Actions
  artifact named twitter-audience-incentive-sweep-10reps; the companion
  plotting script is model/fig_twitter_exponent_sweep.py.
