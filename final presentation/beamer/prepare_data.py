"""Regenerate PGFPlots coordinates from the opening deck's verified data snapshots."""
from pathlib import Path
import csv
import json

here = Path(__file__).resolve().parent
data = here / "data"
if not (data / "annual_target_coverage.csv").exists():
    data = here.parent / "data"
with (data / "annual_target_coverage.csv").open() as stream:
    annual = list(csv.DictReader(stream))
with (data / "target_coverage_by_size_decile.csv").open() as stream:
    deciles = list(csv.DictReader(stream))
summary = json.loads((data / "auction_scale_summary.json").read_text())

labels = " ".join(
    f"({row['year']},{int(row['observed_targets']) / 1000:.3f})"
    for row in annual
)
medians = " ".join(
    f"({row['year']},{row['median_shares'] / 1000:.4f})"
    for row in summary["annual_median"]
)
coverage = " ".join(
    f"({row['size_decile']},{float(row['target_coverage']) * 100:.6f})"
    for row in deciles
)
(here / "chart_data.tex").write_text(
    f"\\def\\AnnualLabels{{{labels}}}\n"
    f"\\def\\AnnualMedian{{{medians}}}\n"
    f"\\def\\SizeCoverage{{{coverage}}}\n"
)
