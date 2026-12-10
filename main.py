# Reinsurance Pricing Optimizer - see README.md for an overview and how to run it.
"""
Reinsurance Pricing Optimizer  --  RUN THIS FILE.

Two complementary reinsurance decisions on a real P&C book built from the CAS
Loss Reserving Database (NAIC Schedule P):

  1. EXCESS-OF-LOSS PRICING (non-proportional). Price a tower of XoL layers on
     the book's aggregate loss distribution and show the rate on line per layer
     and how much tail risk the cedent sheds by buying the tower.

  2. QUOTA-SHARE OPTIMIZATION (proportional). Choose per-line cession fractions
     that minimize expected cost subject to a CVaR capital budget, solved as a
     linear program, and compare against a flat quota-share baseline.

See README.md for the data source and the math.
"""

# *** IMPORTS ***
import time
from cas_data import load_loss_data, build_scenarios, aggregate_losses
from model import build_and_solve, _empirical_var_cvar
from baseline import flat_quota_share
from xol_pricing import price_tower


# *** CONFIG ***
config = {
    # scenarios in the Monte Carlo book (more = smoother tail estimates, slower)
    "n_scenarios": 5000,
    # CVaR budget as a fraction of the unhedged tail (lower = stricter risk limit)
    "budget_tightness": 0.80,
    # random seed for scenario construction
    "seed": 7,
}


# *** CAPITAL BUDGET ***
# Set the quota-share CVaR budget as a fraction of the unhedged aggregate tail.
def pick_budget(book, beta=0.95, tightness=0.80) -> float:
    gross = aggregate_losses(book).tolist()
    _, cvar_gross = _empirical_var_cvar(gross, beta)
    return tightness * cvar_gross


# *** REPORT: EXCESS-OF-LOSS ***
def report_xol(book, tower):
    print("=" * 74)
    print("1.  EXCESS-OF-LOSS LAYER PRICING   (non-proportional)")
    print("=" * 74)
    print(f"Book: {book.n_lines} P&C lines x {book.n_scenarios:,} scenarios "
          f"(CAS Schedule P data)")
    print(f"Tower attaches at {tower.attachment:,.0f}, exhausts at {tower.exhaustion:,.0f} "
          f"({len(tower.layers)} layers)")
    print("-" * 74)
    print(f"{'layer':>20}{'pure prem':>12}{'tech prem':>12}{'rate on line':>14}")
    for layer in tower.layers:
        name = f"{layer.limit:,.0f} xs {layer.retention:,.0f}"
        print(f"{name:>20}{layer.pure_premium:12,.0f}{layer.technical_premium:12,.0f}"
              f"{100 * layer.rate_on_line:13.1f}%")
    print("-" * 74)
    print(f"Total tower technical premium: {tower.total_technical_premium:,.0f}")
    print(f"{100 * tower.beta:.0f}% expected shortfall of book loss:")
    print(f"    gross {tower.gross_tail:,.0f}  ->  net {tower.net_tail:,.0f}  "
          f"(tail cut {tower.tail_reduction:,.0f}, "
          f"{100 * tower.tail_reduction / tower.gross_tail:.1f}%)")
    print("=" * 74)


# *** REPORT: QUOTA SHARE ***
def _pct_row(label, fracs):
    return label.ljust(16) + "".join(f"{100 * v:9.1f}%" for v in fracs)


def report_quota_share(book, budget, opt, base):
    print()
    print("=" * 74)
    print("2.  QUOTA-SHARE OPTIMIZATION   (CVaR-constrained LP)")
    print("=" * 74)
    print(f"Minimize expected cost  s.t.  CVaR_{100 * opt.beta:.0f}(net loss) <= {budget:,.0f}")
    print("-" * 74)
    print("    " + "".join(f"{name:>10.10}" for name in book.line_names))
    print(_pct_row("Cede (optimal)", opt.cession))
    print(_pct_row("Cede (flat)", base.cession))
    print(_pct_row("Loading", book.loading))
    print("-" * 74)
    print(f"{'':24}{'Flat baseline':>16}{'Optimized':>16}{'Difference':>14}")
    rows = [
        ("Expected retained loss", base.expected_retained_loss, opt.expected_retained_loss),
        ("Reinsurance premium", base.premium, opt.premium),
        ("Expected total cost", base.expected_cost, opt.expected_cost),
        ("95% CVaR of net loss", base.cvar_net, opt.cvar_net),
    ]
    for name, b, o in rows:
        print(f"{name:24}{b:16,.2f}{o:16,.2f}{b - o:14,.2f}")
    print("-" * 74)
    cost_save = base.expected_cost - opt.expected_cost
    pct = 100.0 * cost_save / base.expected_cost if base.expected_cost else 0.0
    print(f"Both meet the identical CVaR budget. The optimizer concentrates cession on the")
    print(f"cheap-to-cede, heavy-tail lines instead of ceding every line equally,")
    print(f"trimming expected cost by {cost_save:,.2f} ({pct:.2f}%) for the same protection.")
    print("=" * 74)
    return pct


# *** MAIN ***
def main(report_results=True):
    data = load_loss_data()
    print("Please wait. The simulations could take a few seconds to run (~18s per 5,000 scenarios).")
    # time the Monte Carlo scenario build so you can see the simulation cost
    sim_start = time.perf_counter()
    book = build_scenarios(
        data,
        n_scenarios=config["n_scenarios"],
        seed=config["seed"],
    )
    # 1. excess-of-loss tower on the aggregate loss distribution
    tower = price_tower(aggregate_losses(book))
    # 2. quota-share CVaR optimization vs. flat baseline
    budget = pick_budget(book, tightness=config["budget_tightness"])
    opt = build_and_solve(book, capital_budget=budget)
    base = flat_quota_share(book, capital_budget=budget)
    # the optimizer must be at least as cheap as the baseline and respect the budget
    assert opt.expected_cost <= base.expected_cost + 1e-6, "optimizer worse than baseline!"
    assert opt.cvar_net <= budget * 1.001 + 1.0, "optimizer violates CVaR budget!"
    sim_seconds = time.perf_counter() - sim_start
    if report_results:
        print(f"Simulated {book.n_scenarios:,} Monte Carlo scenarios in {sim_seconds:.2f}s")
        report_xol(book, tower)
        report_quota_share(book, budget, opt, base)
    return {"book": book, "tower": tower, "budget": budget, "opt": opt, "base": base,
            "sim_seconds": sim_seconds}


if __name__ == "__main__":
    main()
