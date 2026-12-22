"""Analytical tools for costly verification and epistemic inequality.

These functions mirror the single-checker decision problem in the simulation
engine. They make thresholds and ex-ante population groups independently
testable without changing the published simulation baseline.
"""
from __future__ import annotations

import numpy as np


def _result(value):
    arr = np.asarray(value)
    return float(arr) if arr.ndim == 0 else arr


def checking_threshold(cost, gain, loss, gain_stake=1.0, loss_stake=1.0):
    """Minimum perceived checker informativeness needed for checking to pay.

    With A = gain * gain_stake and B = loss * loss_stake,

        theta = cost * (1/A + 1/B).

    Stakes may differ, matching the engine's independent gain and loss
    audience exponents. A zero stake makes checking unable to beat both
    sharing and discarding, so theta is infinite. Cost may be zero; gains and
    losses must be positive.
    """
    c, g, ell, sg, sl = np.broadcast_arrays(
        np.asarray(cost, dtype=float), np.asarray(gain, dtype=float),
        np.asarray(loss, dtype=float), np.asarray(gain_stake, dtype=float),
        np.asarray(loss_stake, dtype=float),
    )
    if not all(np.all(np.isfinite(x)) for x in (c, g, ell, sg, sl)):
        raise ValueError("costs, gains, losses and stakes must be finite")
    if np.any(c < 0) or np.any(g <= 0) or np.any(ell <= 0):
        raise ValueError("cost must be non-negative; gain and loss must be positive")
    if np.any(sg < 0) or np.any(sl < 0):
        raise ValueError("stakes must be non-negative")
    with np.errstate(divide="ignore", invalid="ignore"):
        theta = c * (1.0 / (g * sg) + 1.0 / (ell * sl))
    theta = np.where((sg > 0) & (sl > 0), theta, np.inf)
    return _result(theta)


def relative_stakes(degree, mean_degree=None, gain_exponent=1.0,
                    loss_exponent=None, normalize=True):
    """Return gain and loss stakes implied by audience-degree exponents.

    With normalize=True, degree is divided by its mean, as in the paper's
    mean-degree scaling. Otherwise raw degree is used. A zero exponent gives
    a constant stake. A missing loss exponent equals the gain exponent.
    """
    k = np.asarray(degree, dtype=float)
    gl = gain_exponent if loss_exponent is None else loss_exponent
    if not np.all(np.isfinite(k)) or np.any(k < 0):
        raise ValueError("degree must contain finite, non-negative values")
    if not np.isfinite(gain_exponent) or not np.isfinite(gl):
        raise ValueError("stake exponents must be finite")
    if gain_exponent < 0 or gl < 0:
        raise ValueError("stake exponents must be non-negative")
    if normalize:
        divisor = float(np.mean(k)) if mean_degree is None else float(mean_degree)
    else:
        # Raw degree is intentional in this mode; an explicitly supplied
        # normalizer must not silently change the scaling convention.
        divisor = 1.0
    if not np.isfinite(divisor) or divisor <= 0:
        raise ValueError("the degree normalizer must be finite and positive")
    relative_degree = k / divisor
    return (_result(np.power(relative_degree, float(gain_exponent))),
            _result(np.power(relative_degree, float(gl))))


def threshold_from_degree(degree, cost, gain, loss, gain_exponent=1.0,
                          loss_exponent=None, normalize=True, mean_degree=None):
    """Compute agent-specific thresholds from degree and payoff parameters."""
    sg, sl = relative_stakes(
        degree, mean_degree=mean_degree, gain_exponent=gain_exponent,
        loss_exponent=loss_exponent, normalize=normalize,
    )
    return checking_threshold(cost, gain, loss, sg, sl)


def critical_truth_probability(gain, loss, gain_stake=1.0, loss_stake=1.0):
    """Item-belief p* at which sharing and discarding have equal payoff."""
    g, ell, sg, sl = np.broadcast_arrays(
        np.asarray(gain, float), np.asarray(loss, float),
        np.asarray(gain_stake, float), np.asarray(loss_stake, float),
    )
    if (not all(np.all(np.isfinite(x)) for x in (g, ell, sg, sl))
            or np.any(g <= 0) or np.any(ell <= 0)
            or np.any(sg < 0) or np.any(sl < 0)):
        raise ValueError("invalid gains, losses or stakes")
    a, b = g * sg, ell * sl
    denom = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        p_star = np.where(denom > 0, b / denom, np.nan)
    return _result(p_star)


def max_net_checking_advantage(cost, gain, loss, informativeness,
                               gain_stake=1.0, loss_stake=1.0):
    """Maximum advantage of checking over the better of sharing/discarding.

    The maximized minimum of the two payoff differences occurs at p*. Its
    value is A*B/(A+B) * informativeness - cost. A non-positive value means
    that checking cannot strictly dominate both alternatives for any item.
    """
    c, g, ell, j, sg, sl = np.broadcast_arrays(
        np.asarray(cost, float), np.asarray(gain, float),
        np.asarray(loss, float), np.asarray(informativeness, float),
        np.asarray(gain_stake, float), np.asarray(loss_stake, float),
    )
    if not all(np.all(np.isfinite(x)) for x in (c, g, ell, j, sg, sl)):
        raise ValueError("all inputs must be finite")
    if np.any(c < 0) or np.any(g <= 0) or np.any(ell <= 0):
        raise ValueError("invalid cost, gain or loss")
    if np.any(sg < 0) or np.any(sl < 0):
        raise ValueError("stakes must be non-negative")
    a, b = g * sg, ell * sl
    denom = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        benefit = np.where(denom > 0, (a * b / denom) * j, 0.0)
    return _result(benefit - c)


def classify_thresholds(threshold, true_quality, initial_trust):
    """Classify ex-ante incentives and initial willingness to verify.

    In the main paper's ordering (initial trust <= true quality), the groups
    are: priced out (theta >= J), viable but initially inactive
    (J0 <= theta < J), and initially eligible (theta < J0). Dynamic traps
    after use are different: they are agents whose posterior later falls
    below theta. Four mutually exclusive masks are returned so the function
    also handles initial beliefs more optimistic than true checker quality.
    """
    th, quality, prior = np.broadcast_arrays(
        np.asarray(threshold, float), np.asarray(true_quality, float),
        np.asarray(initial_trust, float),
    )
    if np.any(np.isnan(th)) or not np.all(np.isfinite(quality)) or not np.all(np.isfinite(prior)):
        raise ValueError("threshold may be infinite but not NaN; trust values must be finite")
    priced = th >= quality
    inactive = th >= prior
    return {
        "priced_out_and_initially_inactive": priced & inactive,
        "viable_but_initially_inactive": (~priced) & inactive,
        "initially_eligible_and_viable": (~priced) & (~inactive),
        "initially_eligible_but_not_viable": priced & (~inactive),
        "economically_priced_out": priced,
        "initially_inactive": inactive,
    }


def population_shares(threshold, true_quality, initial_trust, weights=None):
    """Weighted or unweighted population shares for the threshold groups."""
    masks = classify_thresholds(threshold, true_quality, initial_trust)
    shape = np.broadcast_shapes(
        np.shape(threshold), np.shape(true_quality), np.shape(initial_trust)
    )
    if weights is None:
        w = np.ones(shape, dtype=float)
    else:
        w = np.broadcast_to(np.asarray(weights, float), shape)
        if not np.all(np.isfinite(w)) or np.any(w < 0):
            raise ValueError("weights must be finite and non-negative")
    total = float(w.sum())
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    return {f"frac_{name}": float(np.sum(w * mask) / total)
            for name, mask in masks.items()}


def trust_diagnostics(trust, true_quality):
    """Summarize dispersion and calibration of perceived checker quality."""
    x = np.asarray(trust, dtype=float).ravel()
    if x.size == 0 or not np.all(np.isfinite(x)) or not np.isfinite(true_quality):
        raise ValueError("trust must be non-empty and finite; true_quality must be finite")
    error = x - float(true_quality)
    return {
        "trust_mean": float(x.mean()),
        "trust_sd": float(x.std()),
        "trust_variance": float(x.var()),
        "trust_bias": float(error.mean()),
        "trust_mae": float(np.abs(error).mean()),
        "trust_mse": float(np.mean(error ** 2)),
        "trust_rmse": float(np.sqrt(np.mean(error ** 2))),
        "trust_underestimate_share": float(np.mean(error < 0)),
        "trust_overestimate_share": float(np.mean(error > 0)),
    }


def ex_ante_sensitivity(
    degree,
    gain_exponents=(0.0, 0.5, 1.0, 1.5),
    loss_exponents=(0.0, 0.5, 1.0, 1.5),
    cost=0.05,
    gain=1.0,
    loss=2.0,
    true_quality=0.70,
    initial_trust=1.0 / 3.0,
):
    """Tabulate deterministic ex-ante groups over audience-exponent pairs.

    This is a degree-sequence calculation, not an agent-based simulation.
    The gain and loss stakes use their respective powers of degree divided
    by mean degree, as in engine.run(kscale='mean'). Returns one dictionary
    per exponent pair, with counts, population shares, threshold range, and
    observed integer degree ranges for each group.
    """
    k = np.asarray(degree, dtype=float)
    if k.ndim != 1 or k.size == 0:
        raise ValueError("degree must be a non-empty one-dimensional array")
    if not np.all(np.isfinite(k)) or np.any(k < 0):
        raise ValueError("degree must contain finite, non-negative values")
    if not np.isfinite(true_quality) or not np.isfinite(initial_trust):
        raise ValueError("true_quality and initial_trust must be finite")
    if not gain_exponents or not loss_exponents:
        raise ValueError("provide at least one exponent in each dimension")

    rows = []
    n = int(k.size)
    mean_k = float(k.mean())
    group_names = (
        "priced_out_and_initially_inactive",
        "viable_but_initially_inactive",
        "initially_eligible_and_viable",
        "initially_eligible_but_not_viable",
    )
    for gg in gain_exponents:
        for gl in loss_exponents:
            threshold = threshold_from_degree(
                k, cost, gain, loss,
                gain_exponent=float(gg),
                loss_exponent=float(gl),
                normalize=True,
                mean_degree=mean_k,
            )
            masks = classify_thresholds(threshold, true_quality, initial_trust)
            row = {
                "gamma_gain": float(gg),
                "gamma_loss": float(gl),
                "n_agents": n,
                "mean_degree": mean_k,
                "theta_min": float(np.min(threshold)),
                "theta_max": float(np.max(threshold)),
            }
            for name in group_names:
                values = k[masks[name]]
                row[f"{name}_n"] = int(values.size)
                row[f"{name}_share"] = float(values.size / n)
                row[f"{name}_min_degree"] = (
                    float(values.min()) if values.size else np.nan
                )
                row[f"{name}_max_degree"] = (
                    float(values.max()) if values.size else np.nan
                )
            rows.append(row)
    return rows
