# Reinsurance Pricing Optimizer - see README.md for an overview and how to run it.
"""
Reinsurance retention / cession optimization  (CVaR-constrained LP)

This is the core decision a cedent (primary insurer) faces: "how much of each
line of business should I keep, and how much should I cede to a reinsurer?"
Keeping risk is cheap on average but exposes you to tail losses; ceding risk
costs a premium loading but buys down the tail. The job is to retain as much
expected profit as possible while keeping the *tail* of net losses inside a
capital budget.

We measure tail risk with CVaR (Conditional Value-at-Risk, a.k.a. Expected
Shortfall) at the 95% level: the average loss in the worst 5% of scenarios.
CVaR is a coherent risk measure and -- crucially -- it can be optimized as a
linear program via the Rockafellar-Uryasev reformulation, so the whole problem
is a single LP.

------------------------------------------------------------------------------
MATHEMATICAL FORMULATION  (the model; solver.py builds and solves this LP)
------------------------------------------------------------------------------

Sets
    i in I = {1, ..., n}          lines of business
    s in S = {1, ..., m}          simulated loss scenarios (Monte Carlo)

Parameters
    L[i,s]   simulated GROSS loss of line i in scenario s
    mu_i     expected gross loss of line i,  mu_i = (1/m) * sum_s L[i,s]
    theta_i  reinsurer premium loading on line i   (theta_i > 0)
    B        capital budget: an upper bound on the 95% CVaR of NET losses
    beta     CVaR confidence level (0.95)
    p_s      probability of scenario s   (equal weights 1/m here)
    a_lo,a_hi per-line bounds on the cession fraction (default [0, 1])

Decision variables
    a_i    in [a_lo, a_hi]     fraction of line i ceded to the reinsurer (quota share)
    eta    free                Value-at-Risk level (the RU auxiliary variable)
    z_s    >= 0                tail excess of net loss over eta in scenario s

Derived quantities
    Retained net loss in scenario s:
        R_s(a) = sum_i (1 - a_i) * L[i,s]
    Reinsurance premium (deterministic, paid up front):
        P(a)   = sum_i (1 + theta_i) * a_i * mu_i
    Expected total cost:
        E[cost] = E[R(a)] + P(a)
                = sum_i (1 - a_i) * mu_i  +  sum_i (1 + theta_i) * a_i * mu_i
                = sum_i mu_i  +  sum_i theta_i * mu_i * a_i
      The first term is constant, so minimizing cost = minimizing the total
      premium LOADING  sum_i theta_i * mu_i * a_i.  Left alone, the optimizer
      would cede nothing (a_i = 0); the CVaR budget is what forces it to buy
      cover -- and the optimization is about buying the CHEAPEST tail reduction.

Objective  (minimize expected total cost)
    min  sum_i mu_i  +  sum_i theta_i * mu_i * a_i

CVaR constraint  (Rockafellar-Uryasev):  CVaR_beta( R(a) ) <= B
    CVaR_beta(R) = min_eta [ eta + 1/(1-beta) * sum_s p_s * max(R_s - eta, 0) ]
    Linearized with z_s >= R_s - eta, z_s >= 0:

        (C1)  eta + 1/(1-beta) * sum_s p_s * z_s        <= B
        (C2)  z_s >= R_s(a) - eta       i.e.
              z_s + eta - sum_i (1 - a_i) * L[i,s] >= 0           for all s
        (C3)  z_s >= 0                                            for all s

    Because the objective is minimized and z_s is pushed down by (C1), at the
    optimum z_s = max(R_s - eta, 0) and eta sits at the VaR, so (C1) holds with
    the true CVaR -- this is the exact RU result, no approximation.

The whole thing is linear in (a, eta, z): a single LP with n + 1 + m variables.

SOLVER NOTE
    solver.py assembles this LP in scipy.optimize.linprog's matrix form
    (c, A_ub, b_ub, bounds) and solves it with HiGHS. A commercial solver
    (Gurobi/CPLEX) would solve the identical model; HiGHS keeps the project
    dependency-light while staying provably optimal for an LP.
------------------------------------------------------------------------------
"""

from dataclasses import dataclass
from typing import List, Sequence

from solver import solve_cvar_reinsurance


@dataclass
class PolicyBook:
    """A book of policies with simulated gross losses.

    losses[i][s] = simulated gross loss of line i in scenario s.
    """
    line_names: List[str]
    losses: List[List[float]]          # shape: n lines x m scenarios
    loading: List[float]               # theta_i, reinsurer premium loading per line

    @property
    def n_lines(self) -> int:
        return len(self.losses)

    @property
    def n_scenarios(self) -> int:
        return len(self.losses[0]) if self.losses else 0

    @property
    def mean_loss(self) -> List[float]:
        m = self.n_scenarios
        return [sum(row) / m for row in self.losses]


@dataclass
class ReinsuranceProgram:
    """The result of choosing cession fractions a_i."""
    cession: List[float]               # a_i in [0, 1] per line
    retention: List[float]             # 1 - a_i per line
    expected_cost: float               # E[retained loss] + premium
    expected_retained_loss: float
    premium: float
    cvar_net: float                    # 95% CVaR of net retained losses
    var_net: float                     # VaR (eta) at the optimum
    mean_net_loss: float               # E[net retained loss]
    capital_budget: float
    beta: float
    status: str


def build_and_solve(
    book: PolicyBook,
    capital_budget: float,
    beta: float = 0.95,
    cession_bounds: Sequence[float] = (0.0, 1.0),
) -> ReinsuranceProgram:
    """Build the CVaR-constrained LP and return the optimal reinsurance program."""
    cession, eta, cvar, status = solve_cvar_reinsurance(
        losses=book.losses,
        mean_loss=book.mean_loss,
        loading=book.loading,
        capital_budget=capital_budget,
        beta=beta,
        a_lo=cession_bounds[0],
        a_hi=cession_bounds[1],
    )
    return _program_from_cession(book, cession, capital_budget, beta, status,
                                 eta=eta, cvar=cvar)


def _program_from_cession(
    book: PolicyBook,
    cession: List[float],
    capital_budget: float,
    beta: float,
    status: str,
    eta: float = None,
    cvar: float = None,
) -> ReinsuranceProgram:
    """Evaluate all reported metrics for a given cession vector against the
    scenarios. Used for both the optimized program and the baseline, so the
    comparison is apples-to-apples."""
    n, m = book.n_lines, book.n_scenarios
    mu = book.mean_loss

    retention = [1.0 - a for a in cession]
    expected_retained = sum(retention[i] * mu[i] for i in range(n))
    premium = sum((1.0 + book.loading[i]) * cession[i] * mu[i] for i in range(n))
    expected_cost = expected_retained + premium

    # Net retained loss per scenario, then empirical VaR / CVaR at level beta.
    net = [sum(retention[i] * book.losses[i][s] for i in range(n))
           for s in range(m)]
    mean_net = sum(net) / m
    var_net, cvar_net = _empirical_var_cvar(net, beta)

    return ReinsuranceProgram(
        cession=[round(a, 6) for a in cession],
        retention=[round(r, 6) for r in retention],
        expected_cost=round(expected_cost, 2),
        expected_retained_loss=round(expected_retained, 2),
        premium=round(premium, 2),
        cvar_net=round(cvar_net, 2),
        var_net=round(var_net, 2),
        mean_net_loss=round(mean_net, 2),
        capital_budget=capital_budget,
        beta=beta,
        status=status,
    )


def _empirical_var_cvar(losses: Sequence[float], beta: float):
    """Empirical VaR and CVaR of a loss sample (higher = worse).

    VaR_beta  = the beta-quantile of losses.
    CVaR_beta = average of losses at or beyond VaR (worst (1-beta) tail),
    computed with the standard fractional-weight formula so it is exact for
    an equally-weighted sample.
    """
    s = sorted(losses)
    m = len(s)
    # index of the VaR quantile (0-based), clamped to the array
    k = min(int(beta * m), m - 1)
    var = s[k]
    tail = s[k:]
    cvar = sum(tail) / len(tail)
    return var, cvar
