# Reinsurance Pricing Optimizer - see README.md for an overview and how to run it.
"""
Real P&C loss data from the CAS Loss Reserving Database (NAIC Schedule P).

This module turns real U.S. property & casualty insurer data into the loss
scenarios the pricing models consume. The data is the public-domain CAS Loss
Reserving Database compiled from NAIC Schedule P, six lines of business, ~150
insurers each, accident years 1988-1997 with 10 development years.

Source (public domain, compiled for the CAS by S&P Global Market Intelligence):
    https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p

We take each line's ULTIMATE loss ratio (incurred loss at development lag 10
divided by net earned premium) per insurer and accident year. Scenarios are
built with a common accident-year shock so a bad year lifts every line together,
which is the real correlation that makes tail risk worth reinsuring.
"""

import os
import urllib.request
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from model import PolicyBook

# *** DATA SOURCE ***
CAS_BASE_URL = "https://www.casact.org/sites/default/files/2021-04/"
CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cas")
# line label -> (csv filename, Schedule P column suffix)
LINES = {
    "PP Auto": ("ppauto_pos.csv", "B"),
    "Comm Auto": ("comauto_pos.csv", "C"),
    "Workers Comp": ("wkcomp_pos.csv", "D"),
    "Med Mal": ("medmal_pos.csv", "F2"),
    "Other Liab": ("othliab_pos.csv", "H1"),
    "Prod Liab": ("prodliab_pos.csv", "R1"),
}
# development lag at which losses are treated as ultimate
ULTIMATE_LAG = 10
# loss ratios above this are capped so one runaway insurer-year can't dominate
LOSS_RATIO_CAP = 5.0


@dataclass
class LossData:
    """Per-line ultimate loss ratios, indexed by accident year.

    loss_ratios[line][year] = list of one loss ratio per insurer in that year.
    """
    line_names: List[str]
    loss_ratios: Dict[str, Dict[int, List[float]]]
    years: List[int]


# *** DOWNLOAD / CACHE ***
# Fetch a single line's CSV into the cache if it isn't already there.
def _ensure_cached(filename: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, filename)
    if not os.path.exists(path):
        url = CAS_BASE_URL + filename
        print(f"downloading {filename} from CAS ...")
        urllib.request.urlretrieve(url, path)
    return path


# Read one CSV with the stdlib so the loader needs no pandas at runtime.
def _read_ultimate_loss_ratios(path: str, code: str) -> Dict[int, List[float]]:
    import csv
    # column names vary in case between files (H1 vs h1), so match case-insensitively
    incur_key = f"incurloss_{code}".lower()
    prem_key = f"earnedpremnet_{code}".lower()
    by_year: Dict[int, List[float]] = {}
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        field_map = {name.lower(): name for name in reader.fieldnames}
        incur_col = field_map[incur_key]
        prem_col = field_map[prem_key]
        for row in reader:
            if int(row["DevelopmentLag"]) != ULTIMATE_LAG:
                continue
            premium = float(row[prem_col])
            incurred = float(row[incur_col])
            if premium <= 0 or incurred < 0:
                continue
            ratio = min(incurred / premium, LOSS_RATIO_CAP)
            by_year.setdefault(int(row["AccidentYear"]), []).append(ratio)
    return by_year


# Load every line, downloading any missing CSVs, and return the raw loss ratios.
def load_loss_data() -> LossData:
    loss_ratios: Dict[str, Dict[int, List[float]]] = {}
    for line_name, (filename, code) in LINES.items():
        path = _ensure_cached(filename)
        loss_ratios[line_name] = _read_ultimate_loss_ratios(path, code)
    line_names = list(LINES.keys())
    years = sorted(set.intersection(*[set(loss_ratios[name]) for name in line_names]))
    return LossData(line_names=line_names, loss_ratios=loss_ratios, years=years)


# *** SCENARIO CONSTRUCTION ***
# Build Monte Carlo book-loss scenarios with a shared accident-year shock.
# Each scenario draws one accident year, and every line's loss ratio blends that
# year's industry level (the common shock) with a random insurer's own ratio.
def build_scenarios(
    data: LossData,
    n_scenarios: int = 8000,
    premium_per_line: float = 1000.0,
    common_shock: float = 0.6,
    seed: int = 7,
) -> PolicyBook:
    rng = np.random.default_rng(seed)
    names = data.line_names
    # premium-weighted industry level per line and accident year
    year_level = {
        name: {year: float(np.mean(data.loss_ratios[name][year])) for year in data.years}
        for name in names
    }
    losses = [[0.0] * n_scenarios for _ in names]
    for scenario in range(n_scenarios):
        year = int(rng.choice(data.years))
        for line_index, name in enumerate(names):
            pool = data.loss_ratios[name][year]
            idiosyncratic = pool[rng.integers(len(pool))]
            loss_ratio = common_shock * year_level[name][year] + (1 - common_shock) * idiosyncratic
            losses[line_index][scenario] = premium_per_line * loss_ratio
    loading = _loadings_from_volatility(losses)
    return PolicyBook(line_names=names, losses=losses, loading=loading)


# Reinsurer premium loading per line, scaled to each line's loss volatility, so
# volatile long-tail lines cost more to cede than stable short-tail ones.
def _loadings_from_volatility(losses: List[List[float]]) -> List[float]:
    loading = []
    for line_losses in losses:
        arr = np.asarray(line_losses)
        cv = float(arr.std() / (arr.mean() + 1e-9))
        loading.append(round(0.10 + 0.25 * min(cv, 1.0), 3))
    return loading


# Aggregate book loss per scenario (sum across lines), used by the XoL pricer.
def aggregate_losses(book: PolicyBook) -> np.ndarray:
    return np.asarray(book.losses, dtype=float).sum(axis=0)


if __name__ == "__main__":
    loaded = load_loss_data()
    print(f"lines: {loaded.line_names}")
    print(f"accident years: {loaded.years}")
    sample_book = build_scenarios(loaded, n_scenarios=2000)
    print(f"book: {sample_book.n_lines} lines x {sample_book.n_scenarios} scenarios")
    print(f"loadings: {sample_book.loading}")
