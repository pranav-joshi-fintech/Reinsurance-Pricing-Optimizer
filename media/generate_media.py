# Reinsurance Pricing Optimizer - see README.md for an overview and how to run it.
"""
Build the artifacts in /media straight from the live project on real CAS data.

Run from the project root: python -m media.generate_media

Writes an excess-of-loss rate-on-line chart, an aggregate loss distribution with
the priced tower drawn on it, a cost/cession chart for the quota-share decision,
an Excel workbook of the layer prices and cession plan, and the console report.
"""

import io
import os
from contextlib import redirect_stdout
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment
from cas_data import load_loss_data, build_scenarios, aggregate_losses
from model import build_and_solve
from baseline import flat_quota_share
from xol_pricing import price_tower
from main import pick_budget, main as run_main

media_dir = os.path.dirname(os.path.abspath(__file__))

# build the same book the project uses, with enough scenarios for a smooth tail
data = load_loss_data()
book = build_scenarios(data, n_scenarios=8000, seed=7)
agg = aggregate_losses(book)
tower = price_tower(agg)
budget = pick_budget(book, tightness=0.80)
opt = build_and_solve(book, capital_budget=budget)
base = flat_quota_share(book, capital_budget=budget)

# capture the console report verbatim
buffer = io.StringIO()
with redirect_stdout(buffer):
    run_main(report_results=True)
with open(os.path.join(media_dir, "sample_report.txt"), "w", encoding="utf-8") as report_file:
    report_file.write(buffer.getvalue())

# rate-on-line down the tower: the signature non-proportional pricing pattern
layer_labels = [f"{lyr.limit:,.0f}\nxs {lyr.retention:,.0f}" for lyr in tower.layers]
rates = [100 * lyr.rate_on_line for lyr in tower.layers]
figure, axes = plt.subplots(figsize=(8, 4.5))
axes.bar(range(len(rates)), rates, color="#2f6f4f")
axes.set_ylabel("Rate on line (%)")
axes.set_title("Excess-of-loss: rate on line falls as layers attach higher")
axes.set_xticks(range(len(rates)))
axes.set_xticklabels(layer_labels)
figure.tight_layout()
figure.savefig(os.path.join(media_dir, "rate_on_line.png"), dpi=150)
plt.close(figure)

# aggregate loss distribution with the priced tower band drawn on top
figure, axes = plt.subplots(figsize=(8, 4.5))
axes.hist(agg, bins=60, color="#cccccc")
axes.axvspan(tower.attachment, tower.exhaustion, color="#2f6f4f", alpha=0.25,
             label="priced XoL tower")
axes.axvline(tower.attachment, color="#2f6f4f")
axes.axvline(tower.exhaustion, color="#2f6f4f")
axes.set_xlabel("Aggregate book loss")
axes.set_ylabel("Scenarios")
axes.set_title("Where the tower sits on the real aggregate loss distribution")
axes.legend()
figure.tight_layout()
figure.savefig(os.path.join(media_dir, "loss_distribution.png"), dpi=150)
plt.close(figure)

# quota-share: optimal vs flat cession per line
positions = range(book.n_lines)
bar_width = 0.38
figure, axes = plt.subplots(figsize=(8, 4.5))
axes.bar([p - bar_width / 2 for p in positions], [100 * a for a in opt.cession], bar_width,
         label="Optimized", color="#2f6f4f")
axes.bar([p + bar_width / 2 for p in positions], [100 * a for a in base.cession], bar_width,
         label="Flat baseline", color="#b0b0b0")
axes.set_ylabel("Ceded fraction (%)")
axes.set_title("Quota share: optimizer concentrates cession on cheap heavy-tail lines")
axes.set_xticks(list(positions))
axes.set_xticklabels(book.line_names, rotation=20, ha="right")
axes.legend()
figure.tight_layout()
figure.savefig(os.path.join(media_dir, "cession_comparison.png"), dpi=150)
plt.close(figure)

# Excel workbook aimed at a reader who wants the numbers behind the charts
dollars = "$#,##0"
title_font = Font(bold=True, size=14)
bold = Font(bold=True)
wrap = Alignment(wrap_text=True, vertical="top")
workbook = Workbook()

summary = workbook.active
summary.title = "Summary"
summary.column_dimensions["A"].width = 95
summary["A1"] = "Reinsurance Pricing Optimizer - Results Summary"
summary["A1"].font = title_font
tail_pct = 100 * tower.tail_reduction / tower.gross_tail
qs_pct = 100 * (base.expected_cost - opt.expected_cost) / base.expected_cost
for line in [
    "",
    "Data: CAS Loss Reserving Database (NAIC Schedule P), six real U.S. P&C lines,",
    "~150 insurers per line, accident years 1988-1997. Public domain.",
    "",
    "1. Excess-of-loss pricing. A tower of four layers is priced on the book's",
    f"   aggregate loss. Rate on line falls from {100*tower.layers[0].rate_on_line:.1f}% on the bottom layer to",
    f"   {100*tower.layers[-1].rate_on_line:.1f}% on the top, the usual non-proportional pattern. Buying the",
    f"   tower cuts the 99% expected shortfall by {tail_pct:.1f}% ({tower.gross_tail:,.0f} to {tower.net_tail:,.0f}).",
    "",
    "2. Quota-share optimization. A CVaR-constrained LP meets the same risk budget",
    f"   as a flat quota share while trimming expected cost {qs_pct:.2f}%, by ceding more of",
    "   the cheap-to-cede heavy-tail lines and less of the rest.",
    "",
    "Tabs: Layer Pricing, Cession Plan, Glossary.",
]:
    summary.append([line])

layers_sheet = workbook.create_sheet("Layer Pricing")
layers_sheet.append(["Layer", "Retention", "Limit", "Pure premium", "99% ES", "Technical premium", "Rate on line"])
for cell in layers_sheet[1]:
    cell.font = bold
    cell.alignment = wrap
for lyr in tower.layers:
    layers_sheet.append([
        f"{lyr.limit:,.0f} xs {lyr.retention:,.0f}",
        lyr.retention, lyr.limit, lyr.pure_premium,
        lyr.expected_shortfall, lyr.technical_premium, lyr.rate_on_line,
    ])
for row in layers_sheet.iter_rows(min_row=2):
    for cell in row[1:6]:
        cell.number_format = dollars
    row[6].number_format = "0.0%"
layers_sheet.column_dimensions["A"].width = 18
for col in ["B", "C", "D", "E", "F", "G"]:
    layers_sheet.column_dimensions[col].width = 15

cession_sheet = workbook.create_sheet("Cession Plan")
cession_sheet.append(["Line", "Loading", "Optimized cede", "Flat cede"])
for cell in cession_sheet[1]:
    cell.font = bold
for i, name in enumerate(book.line_names):
    cession_sheet.append([name, book.loading[i], opt.cession[i], base.cession[i]])
for row in cession_sheet.iter_rows(min_row=2):
    for cell in row[1:4]:
        cell.number_format = "0.0%"
cession_sheet.column_dimensions["A"].width = 16
for col in ["B", "C", "D"]:
    cession_sheet.column_dimensions[col].width = 15

glossary_sheet = workbook.create_sheet("Glossary")
glossary_sheet.append(["Term", "What it means"])
for cell in glossary_sheet[1]:
    cell.font = bold
for term, meaning in [
    ("Excess-of-loss (XoL)", "Non-proportional cover: the reinsurer pays losses in a band (retention, retention+limit]."),
    ("Retention / attachment", "The loss level at which a layer starts paying."),
    ("Limit", "The width of a layer; the most it pays."),
    ("Pure premium", "Expected recovery of a layer, the break-even price before any risk load."),
    ("Expected shortfall (ES)", "Average loss in the worst 1% of scenarios; measures tail severity."),
    ("Technical premium", "Pure premium plus a risk load proportional to the layer's tail severity."),
    ("Rate on line", "Technical premium divided by limit; the standard way layers are quoted."),
    ("Quota share", "Proportional cover: the reinsurer takes a flat fraction of every loss on a line."),
    ("CVaR", "Conditional Value-at-Risk; same as expected shortfall. Used as the risk budget."),
    ("Loading", "The reinsurer's markup over expected loss for taking on a line."),
    ("Loss ratio", "Incurred loss divided by earned premium; the raw signal taken from the CAS data."),
]:
    glossary_sheet.append([term, meaning])
glossary_sheet.column_dimensions["A"].width = 24
glossary_sheet.column_dimensions["B"].width = 85
for row in glossary_sheet.iter_rows(min_row=2):
    row[1].alignment = wrap

workbook.save(os.path.join(media_dir, "results.xlsx"))
print("wrote sample_report.txt, rate_on_line.png, loss_distribution.png, "
      "cession_comparison.png, results.xlsx")
