# Reinsurance Pricing Optimizer

Prices and optimizes property & casualty reinsurance on a real loss book built from the [CAS Loss Reserving Database](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p) (NAIC Schedule P: six P&C lines, ~150 insurers each, accident years 1988-1997, public domain). Two decisions:

1. **Excess-of-loss pricing** (non-proportional) — prices a tower of XoL layers on the book's aggregate loss distribution: pure premium + an expected-shortfall risk load, quoted as rate on line.
2. **Quota-share optimization** (proportional) — chooses per-line cession fractions that minimize expected cost under a CVaR capital budget, as a linear program, against a flat quota-share baseline.

## Run

```bash
pip install -r requirements.txt
python main.py
```

On first run the six CAS CSVs download to `data/cas/` (~5 MB) and are cached. Tunables (scenario count, risk budget, seed) are in the `config` dict at the top of `main.py`.

## Results

On an equal-premium six-line book, the XoL tower's rate on line falls from 26% to 14% up the stack (higher layers attach into a thinner tail), and buying the tower cuts the 99% expected shortfall of book loss by ~30%. The quota-share LP meets the same CVaR budget as a flat share while shifting cession onto the cheap-to-cede, heavy-tail lines.

![Rate on line](media/rate_on_line.png)
![Loss distribution and tower](media/loss_distribution.png)
![Cession comparison](media/cession_comparison.png)

Numbers behind the charts: [`media/results.xlsx`](media/results.xlsx) and [`media/sample_report.txt`](media/sample_report.txt).

## Method

Tail risk is measured with **CVaR / expected shortfall** (average loss in the worst tail). The quota-share problem minimizes expected cost subject to a CVaR cap, which is a linear program via the **Rockafellar-Uryasev** reformulation: one auxiliary VaR variable plus a per-scenario slack turns the CVaR constraint into linear rows, solved exactly with SciPy's HiGHS. The XoL layers are priced directly on the Monte-Carlo aggregate loss, with the common accident-year shock in the data driving the correlation that gives the book its tail.

## Files

| File | Role |
| --- | --- |
| `main.py` | Loads data, runs both decisions, prints the report |
| `cas_data.py` | Downloads/caches CAS CSVs, builds correlated loss scenarios |
| `xol_pricing.py` | Excess-of-loss layer and tower pricing |
| `model.py` | `PolicyBook` / `ReinsuranceProgram` + CVaR LP formulation |
| `solver.py` | Rockafellar-Uryasev CVaR LP assembled for `scipy.linprog` (HiGHS) |
| `baseline.py` | Flat quota-share benchmark |
| `media/generate_media.py` | Regenerates the charts and workbook (`pip install -r requirements-media.txt`) |

Data compiled for the CAS by S&P Global Market Intelligence; see the source link above for terms.
