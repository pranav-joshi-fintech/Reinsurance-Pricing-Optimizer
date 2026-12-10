# Reinsurance Pricing Optimizer - see README.md for an overview and how to run it.
r"""
LP solver for the CVaR-constrained reinsurance cession problem (model.py).

The model is a linear program thanks to the Rockafellar-Uryasev (RU) identity:

    CVaR_beta(R) = min_eta [ eta + 1/(1-beta) * E[ max(R - eta, 0) ] ]

With equally weighted Monte Carlo scenarios s = 1..m (p_s = 1/m) and auxiliary
variables z_s = max(R_s - eta, 0), the CVaR constraint CVaR_beta(R(a)) <= B
becomes the linear block (C1)-(C3) described in model.py.

VARIABLE LAYOUT  (the LP vector x has length n + 1 + m)
    x = [ a_1, ..., a_n,  eta,  z_1, ..., z_m ]
          \--- cession ---/   VaR   \--- tail excess ---/

OBJECTIVE
    Minimize expected total cost. The constant term sum_i mu_i does not affect
    the argmin, so the LP objective carries only the premium loading:
        c . x = sum_i (theta_i * mu_i) * a_i
    (model.py adds the constant back when reporting the dollar cost.)

CONSTRAINTS  (written as A_ub x <= b_ub)
    (C1) CVaR budget:
         eta + 1/((1-beta)*m) * sum_s z_s  <=  B

    (C2) tail linearization, one row per scenario s:
         z_s >= R_s - eta
         R_s = sum_i (1 - a_i) * L[i,s] = (sum_i L[i,s]) - sum_i L[i,s] * a_i
         =>  -sum_i L[i,s] * a_i  -  eta  -  z_s  <=  -sum_i L[i,s]

BOUNDS
    a_i in [a_lo, a_hi];  eta free;  z_s >= 0.

We solve with scipy.optimize.linprog(method="highs"), the open-source HiGHS LP
solver. For an LP the solution is globally optimal; a commercial solver would
return the same objective.
"""

from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog


def solve_cvar_reinsurance(
    losses: Sequence[Sequence[float]],
    mean_loss: Sequence[float],
    loading: Sequence[float],
    capital_budget: float,
    beta: float = 0.95,
    a_lo: float = 0.0,
    a_hi: float = 1.0,
) -> Tuple[List[float], float, float, str]:
    """
    Solve the CVaR-constrained cession LP.

    Returns (cession, eta, cvar_at_optimum, status_message):
        cession  list of a_i in [a_lo, a_hi]
        eta      optimal VaR auxiliary value
        cvar     the CVaR budget expression evaluated at the optimum
        status   solver status message
    """
    L = np.asarray(losses, dtype=float)          # shape (n, m)
    n, m = L.shape
    mu = np.asarray(mean_loss, dtype=float)
    theta = np.asarray(loading, dtype=float)

    n_var = n + 1 + m
    i_eta = n                                     # index of eta in x
    i_z0 = n + 1                                  # index of z_1 in x

    # ---- objective: minimize sum_i theta_i * mu_i * a_i -------------------
    c = np.zeros(n_var)
    c[:n] = theta * mu

    # ---- (C1) CVaR budget row --------------------------------------------
    w = 1.0 / ((1.0 - beta) * m)                  # tail averaging weight
    c1 = np.zeros(n_var)
    c1[i_eta] = 1.0
    c1[i_z0:] = w
    A_ub = [c1]
    b_ub = [capital_budget]

    # ---- (C2) one tail row per scenario ----------------------------------
    #   -sum_i L[i,s]*a_i - eta - z_s <= -sum_i L[i,s]
    scen_total = L.sum(axis=0)                    # sum_i L[i,s] for each s
    rows = np.zeros((m, n_var))
    rows[:, :n] = -L.T                            # -L[i,s] on a_i
    rows[:, i_eta] = -1.0                         # -eta
    rows[np.arange(m), i_z0 + np.arange(m)] = -1.0  # -z_s
    A_ub.extend(rows.tolist())
    b_ub.extend((-scen_total).tolist())

    A_ub = np.asarray(A_ub, dtype=float)
    b_ub = np.asarray(b_ub, dtype=float)

    # ---- bounds -----------------------------------------------------------
    bounds = [(a_lo, a_hi)] * n            # a_i
    bounds.append((None, None))            # eta free
    bounds.extend([(0.0, None)] * m)       # z_s >= 0

    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    if not res.success:
        raise RuntimeError(f"LP did not solve: {res.message}")

    x = res.x
    cession = x[:n].tolist()
    eta = float(x[i_eta])
    z = x[i_z0:]
    cvar = float(eta + w * z.sum())        # value of the CVaR budget expression

    return cession, eta, cvar, res.message
