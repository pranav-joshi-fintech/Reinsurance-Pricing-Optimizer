# Reinsurance Pricing Optimizer - see README.md for an overview and how to run it.
"""
Baseline reinsurance policy: a flat quota share across every line.

This is the common-sense rule a cedent reaches for before optimization:
"cede the same fraction `a` of every line of business." It is simple and fair
looking, but it is blind to *where* tail risk actually lives and *how cheaply*
each line's tail can be bought down. It spends premium evenly instead of buying
the cheapest protection first -- which is exactly the inefficiency the CVaR LP
removes.

To make the comparison apples-to-apples, we pick the SMALLEST flat cession `a`
whose 95% CVaR of net losses still meets the same capital budget `B` the
optimizer must satisfy. (A smaller `a` is cheaper but riskier; a larger `a` is
safer but pays more premium. The smallest feasible flat share is the fairest,
most cost-conscious version of this naive policy.) We then evaluate its cost
and CVaR with the same metric code the optimizer uses.
"""

from model import PolicyBook, ReinsuranceProgram, _program_from_cession, _empirical_var_cvar


def _flat_cvar(book: PolicyBook, a: float, beta: float) -> float:
    """95% CVaR of net losses when every line cedes the same fraction a."""
    n, m = book.n_lines, book.n_scenarios
    net = [sum((1.0 - a) * book.losses[i][s] for i in range(n))
           for s in range(m)]
    _, cvar = _empirical_var_cvar(net, beta)
    return cvar


def flat_quota_share(
    book: PolicyBook,
    capital_budget: float,
    beta: float = 0.95,
) -> ReinsuranceProgram:
    """Smallest uniform cession fraction that meets the capital budget.

    Net CVaR is monotonically decreasing in the flat cession `a` (ceding more
    always shrinks retained losses), so we bisect on `a in [0, 1]` for the
    least-cost feasible flat share.
    """
    # If ceding nothing already meets the budget, that's the cheapest baseline.
    if _flat_cvar(book, 0.0, beta) <= capital_budget:
        a_star = 0.0
    elif _flat_cvar(book, 1.0, beta) > capital_budget:
        # Even full cession can't meet the budget; use a = 1 (best effort).
        a_star = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(100):                       # ~1e-30 precision, plenty
            mid = 0.5 * (lo + hi)
            if _flat_cvar(book, mid, beta) <= capital_budget:
                hi = mid                           # feasible -> try to cede less
            else:
                lo = mid                           # infeasible -> must cede more
        a_star = hi

    cession = [a_star] * book.n_lines
    return _program_from_cession(
        book, cession, capital_budget, beta, status="flat quota share (baseline)"
    )
