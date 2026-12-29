"""Constrained portfolio weights. Gold and cash are fixed; the rest is optimised."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

WEEKS = 52
CAPS = {"Major": 0.20, "Sector": 0.08, "Thematic": 0.05}
FUNDS = {  # ticker: group
    "EQWL": "Major", "URTH": "Major", "IXUS": "Major", "SCHD": "Major", "VYMI": "Major",
    "IXC": "Sector", "IXJ": "Sector", "JXI": "Sector",
    "BOTZ": "Thematic", "UFOX": "Thematic",
}
FIXED = {"GLD": 0.10, "CASH": 0.10}


def weekly_returns(prices):
    # weekly data reduces noise from markets closing at different times
    return prices.resample("W-FRI").last().dropna().pct_change().dropna()


def estimates(returns, shrink_mean=0.5):
    """Annualised mean and covariance. Both are shrunk because raw history is noisy."""
    cov = LedoitWolf().fit(returns).covariance_ * WEEKS
    mu = returns.mean().values * WEEKS
    mu = (1 - shrink_mean) * mu + shrink_mean * mu.mean()
    return mu, cov


def optimise(returns, method="min_vol", funds=FUNDS, caps=CAPS, fixed=FIXED,
             floor=0.02, cash_rate=0.035, shrink_mean=0.5):
    """Return weights (including fixed gold and cash) that sum to 1."""
    names = list(funds)
    fixed_risky = [a for a in fixed if a != "CASH"]
    cols = names + fixed_risky
    mu, cov = estimates(returns[cols], shrink_mean)
    n = len(names)
    budget = 1 - sum(fixed.values())
    bounds = [(floor, caps[funds[a]]) for a in names]
    if sum(lo for lo, _ in bounds) > budget or sum(hi for _, hi in bounds) < budget:
        raise ValueError(f"Caps and floor cannot add up to {budget:.0%}. Loosen them.")

    fw = np.array([fixed[a] for a in fixed_risky])
    full = lambda w: np.concatenate([w, fw])
    cash = fixed.get("CASH", 0.0)
    vol = lambda w: np.sqrt(full(w) @ cov @ full(w))

    if method == "min_vol":
        obj = lambda w: full(w) @ cov @ full(w)
    elif method == "max_sharpe":
        obj = lambda w: -(full(w) @ mu + cash * cash_rate - cash_rate) / vol(w)
    elif method == "risk_parity":  # make each optimised fund's share of risk as equal as caps allow
        def obj(w):
            x = full(w)
            rc = (x * (cov @ x))[:n]
            return np.sum((rc / rc.sum() - 1 / n) ** 2)
    else:
        raise ValueError(f"Unknown method: {method}")

    start = np.array([lo for lo, _ in bounds])
    room = np.array([hi - lo for lo, hi in bounds])
    start = start + room * (budget - start.sum()) / room.sum()
    res = minimize(obj, start, method="SLSQP", bounds=bounds,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - budget},
                   options={"ftol": 1e-12, "maxiter": 1000})
    if not res.success:
        raise RuntimeError(f"Optimiser failed: {res.message}")
    out = dict(zip(names, res.x))
    out.update(fixed)
    return pd.Series(out)


def stats(weights, returns, cash_rate=0.035):
    """Historical return, volatility, Sharpe and worst fall, rebalanced weekly."""
    r = sum(weights[a] * returns[a] for a in weights.index if a != "CASH")
    r = r + weights.get("CASH", 0) * cash_rate / WEEKS
    curve = np.concatenate([[1.0], np.cumprod(1 + r.values)])
    ann = curve[-1] ** (WEEKS / len(r)) - 1
    v = r.std() * np.sqrt(WEEKS)
    return {"Return": ann, "Volatility": v, "Sharpe": (r.mean() * WEEKS - cash_rate) / v,
            "Worst fall": (curve / np.maximum.accumulate(curve) - 1).min()}


def walk_forward(returns, method, train=104, hold=13, **kw):
    """Fit on the past `train` weeks, hold for the next `hold`, repeat. Out-of-sample only."""
    pieces = []
    for i in range(train, len(returns), hold):
        w = optimise(returns.iloc[i - train:i], method, **kw)
        test = returns.iloc[i:i + hold]
        r = sum(w[a] * test[a] for a in w.index if a != "CASH")
        pieces.append(r + w.get("CASH", 0) * kw.get("cash_rate", 0.035) / WEEKS)
    return pd.concat(pieces) if pieces else pd.Series(dtype=float)
