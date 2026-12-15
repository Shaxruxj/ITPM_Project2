"""
IT Project Management - Mini Project 2 (Topic 3)
Data Analytics and Research on Uzbekistan: Inbound Tourism & Regional Hospitality Growth (2014-2025)

Zero-Error Dual-Mode Execution:
- Uses pandas, numpy, and matplotlib automatically when installed.
- Automatically falls back to Python's built-in standard library (csv, math, json, random)
  if external packages are missing, so it runs on ANY Python 3 installation with zero setup.
- Always saves results/analytics_summary.json and results/dashboard.html (interactive report).

Official Data Sources:
1. National Statistics Committee of the Republic of Uzbekistan (SIAT / Stat.uz):
   - Total inbound tourist trips by foreign citizens (2014-2025): https://siat.stat.uz/data/1038/?lang=en
   - Visiting relatives (2014-2025): https://siat.stat.uz/data/1024/?lang=en
   - Leisure and recreation (2014-2025): https://siat.stat.uz/data/1012/?lang=en
   - Business purposes (2014-2025): https://siat.stat.uz/data/1066/?lang=en
   - Volume of accommodation and food services by region (2016-2025): https://siat.stat.uz/data/1223/?lang=en
2. Tourism Committee of the Republic of Uzbekistan (via UzDaily, Nov 12, 2026):
   - Jan-Oct 2026 tourism services exports & key source markets: https://www.uzdaily.uz/en/uzbekistans-tourism-services-exports-rise-495-to-us6bn/
"""

import csv
import json
import math
import os
import random
import sys

# Optional scientific stack (graceful fallback to pure Python stdlib)
FORCE_STDLIB = "--stdlib" in sys.argv
try:
    if FORCE_STDLIB:
        raise ImportError("Forced stdlib mode")
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    HAS_SCI_STACK = True
except ImportError:
    HAS_SCI_STACK = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..")) if os.path.basename(BASE_DIR) == "src" else BASE_DIR
DATA_DIR = os.path.join(PROJECT_DIR, "data") if os.path.isdir(os.path.join(PROJECT_DIR, "data")) else BASE_DIR
INBOUND_CSV = os.path.join(DATA_DIR, "uzbekistan_inbound_tourism_2014_2025.csv")
HOSP_CSV = os.path.join(DATA_DIR, "uzbekistan_hospitality_by_region_2016_2025.csv")
CHART_DIR = os.path.join(PROJECT_DIR, "charts")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
os.makedirs(CHART_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Pure-Python Statistical & ML Engine (works with 0 external dependencies)
# ---------------------------------------------------------------------------
def mean(vals):
    return sum(vals) / len(vals)


def std_pop(vals):
    m = mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / len(vals))


def pearson_r(xs, ys):
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else 0.0


def ols_fit_predict(xs, ys, x_pred=None):
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - (ss_res / ss_tot)
    preds = None if x_pred is None else [slope * x + intercept for x in x_pred]
    return slope, intercept, r2, preds


def kmeans_pure(points, k=3, max_iter=100, seed=42):
    """Deterministic z-score standardized K-Means++ clustering in pure Python."""
    rng = random.Random(seed)
    n = len(points)
    dims = len(points[0])
    means = [mean([p[d] for p in points]) for d in range(dims)]
    stds = [std_pop([p[d] for p in points]) or 1.0 for d in range(dims)]
    X = [[(p[d] - means[d]) / stds[d] for d in range(dims)] for p in points]

    def dist2(a, b):
        return sum((a[d] - b[d]) ** 2 for d in range(dims))

    best_labels, best_inertia = None, float("inf")
    for _ in range(30):
        centroids = [X[rng.randrange(n)][:] ]
        for _ in range(1, k):
            d2s = [min(dist2(p, c) for c in centroids) for p in X]
            total = sum(d2s)
            r = rng.random() * total
            acc = 0.0
            chosen = X[-1][:]
            for p, d2 in zip(X, d2s):
                acc += d2
                if acc >= r:
                    chosen = p[:]
                    break
            centroids.append(chosen)

        for _ in range(max_iter):
            labels = [min(range(k), key=lambda j: dist2(p, centroids[j])) for p in X]
            new_centroids = []
            for j in range(k):
                members = [X[i] for i in range(n) if labels[i] == j]
                if members:
                    new_centroids.append([mean([m[d] for m in members]) for d in range(dims)])
                else:
                    new_centroids.append(centroids[j][:])
            if all(dist2(centroids[j], new_centroids[j]) < 1e-12 for j in range(k)):
                break
            centroids = new_centroids

        inertia = sum(dist2(X[i], centroids[labels[i]]) for i in range(n))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels
    return best_labels


# ---------------------------------------------------------------------------
# Data Loading & Analytics
# ---------------------------------------------------------------------------
def load_csv_rows(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def analyze_inbound(inbound_rows):
    records = []
    for r in inbound_rows:
        tot = float(r["Total_Inbound_K"])
        rel = float(r["Visiting_Relatives_K"])
        lei = float(r["Leisure_Recreation_K"])
        bus = float(r["Business_K"])
        oth = float(r["Other_Purposes_K"])
        records.append({
            "Year": int(r["Year"]),
            "Total_Inbound_K": tot,
            "Visiting_Relatives_K": rel,
            "Leisure_Recreation_K": lei,
            "Business_K": bus,
            "Other_Purposes_K": oth,
            "Relatives_Share_Pct": (rel / tot) * 100.0,
            "Leisure_Share_Pct": (lei / tot) * 100.0,
            "Business_Share_Pct": (bus / tot) * 100.0,
        })

    by_yr = {r["Year"]: r for r in records}
    tot_2014 = by_yr[2014]["Total_Inbound_K"]
    tot_2019 = by_yr[2019]["Total_Inbound_K"]
    tot_2020 = by_yr[2020]["Total_Inbound_K"]
    tot_2024 = by_yr[2024]["Total_Inbound_K"]
    tot_2025 = by_yr[2025]["Total_Inbound_K"]

    post = [r for r in records if r["Year"] >= 2021]
    future_yrs = [2026, 2027, 2028]
    slope, intercept, r2, preds = ols_fit_predict(
        [r["Year"] for r in post],
        [r["Total_Inbound_K"] for r in post],
        future_yrs,
    )

    summary = {
        "total_2014_K": tot_2014,
        "total_2019_K": tot_2019,
        "total_2020_K": tot_2020,
        "total_2024_K": tot_2024,
        "total_2025_K": tot_2025,
        "multiple_2014_2025": round(tot_2025 / tot_2014, 2),
        "cagr_2014_2025_pct": round(((tot_2025 / tot_2014) ** (1.0 / 11.0) - 1.0) * 100.0, 2),
        "covid_drop_2020_pct": round(((tot_2020 - tot_2019) / tot_2019) * 100.0, 2),
        "vs_2019_in_2025_pct": round(((tot_2025 - tot_2019) / tot_2019) * 100.0, 2),
        "yoy_2024_2025_pct": round(((tot_2025 - tot_2024) / tot_2024) * 100.0, 2),
        "leisure_2025_K": by_yr[2025]["Leisure_Recreation_K"],
        "leisure_share_2025_pct": round(by_yr[2025]["Leisure_Share_Pct"], 2),
        "business_2024_K": by_yr[2024]["Business_K"],
        "business_2025_K": by_yr[2025]["Business_K"],
        "business_yoy_2025_pct": round(((by_yr[2025]["Business_K"] - by_yr[2024]["Business_K"]) / by_yr[2024]["Business_K"]) * 100.0, 1),
        "business_share_2025_pct": round(by_yr[2025]["Business_Share_Pct"], 2),
        "relatives_share_2019_pct": round(by_yr[2019]["Relatives_Share_Pct"], 2),
        "relatives_share_2025_pct": round(by_yr[2025]["Relatives_Share_Pct"], 2),
        "post_covid_ols_slope_K_per_yr": round(slope, 1),
        "post_covid_ols_r2": round(r2, 4),
        "forecast_2026_2028_M": {int(y): round(v / 1000.0, 2) for y, v in zip(future_yrs, preds)},
    }
    return records, (slope, intercept, r2), summary


def analyze_regional_hospitality(hosp_rows, inbound_records):
    national = None
    regions = []
    for r in hosp_rows:
        item = {"Region": r["Region"]}
        for y in range(2016, 2026):
            item[str(y)] = float(r[str(y)])
        if r["Region"] == "Republic of Uzbekistan":
            national = item
        else:
            regions.append(item)

    nat_2025 = national["2025"]
    for reg in regions:
        reg["CAGR_2016_2025_Pct"] = ((reg["2025"] / reg["2016"]) ** (1.0 / 9.0) - 1.0) * 100.0
        reg["Share_2025_Pct"] = (reg["2025"] / nat_2025) * 100.0
        reg["Multiple_2016_2025"] = reg["2025"] / reg["2016"]

    pts = [[reg["2025"], reg["CAGR_2016_2025_Pct"]] for reg in regions]
    labels = kmeans_pure(pts, k=3, seed=42)
    for reg, lbl in zip(regions, labels):
        reg["Cluster_Raw"] = lbl

    cluster_means = {}
    for c in set(labels):
        cluster_means[c] = mean([r["2025"] for r in regions if r["Cluster_Raw"] == c])
    ordered_clusters = sorted(cluster_means.keys(), key=lambda c: cluster_means[c], reverse=True)
    tier_names = [
        "Tier 1: Premier Hub",
        "Tier 2: High-Growth Heritage & Valley",
        "Tier 3: Emerging Regions",
    ]
    tier_map = {c: tier_names[idx] for idx, c in enumerate(ordered_clusters)}
    for reg in regions:
        reg["Hospitality_Tier"] = tier_map[reg["Cluster_Raw"]]

    # Correlations
    in_by_yr = {r["Year"]: r["Total_Inbound_K"] for r in inbound_records}
    corr_16_25 = pearson_r(
        [in_by_yr[y] for y in range(2016, 2026)],
        [national[str(y)] for y in range(2016, 2026)],
    )
    corr_20_25 = pearson_r(
        [in_by_yr[y] for y in range(2020, 2026)],
        [national[str(y)] for y in range(2020, 2026)],
    )

    sorted_by_2025 = sorted(regions, key=lambda r: r["2025"], reverse=True)
    fastest = max(regions, key=lambda r: r["CAGR_2016_2025_Pct"])
    samarkand = next(r for r in regions if r["Region"] == "Samarkand region")

    summary = {
        "national_hosp_2016_B_UZS": national["2016"],
        "national_hosp_2025_B_UZS": national["2025"],
        "national_hosp_multiple": round(national["2025"] / national["2016"], 2),
        "national_hosp_cagr_pct": round(((national["2025"] / national["2016"]) ** (1.0 / 9.0) - 1.0) * 100.0, 2),
        "top_region_2025": sorted_by_2025[0]["Region"],
        "top_val_2025_B_UZS": sorted_by_2025[0]["2025"],
        "top_share_2025_pct": round(sorted_by_2025[0]["Share_2025_Pct"], 2),
        "second_region_2025": sorted_by_2025[1]["Region"],
        "second_val_2025_B_UZS": sorted_by_2025[1]["2025"],
        "fastest_cagr_region": fastest["Region"],
        "fastest_cagr_pct": round(fastest["CAGR_2016_2025_Pct"], 2),
        "samarkand_multiple": round(samarkand["Multiple_2016_2025"], 2),
        "samarkand_cagr_pct": round(samarkand["CAGR_2016_2025_Pct"], 2),
        "corr_inbound_vs_hosp_2016_2025": round(corr_16_25, 4),
        "corr_inbound_vs_hosp_2020_2025": round(corr_20_25, 4),
        "tiers": {t: [r["Region"] for r in regions if r["Hospitality_Tier"] == t] for t in tier_names},
    }
    return national, sorted_by_2025, summary


def generate_matplotlib_charts(inbound_records, ols_model, regions_sorted):
    slope, intercept, r2 = ols_model
    TEAL_DARK, TEAL_LIGHT, GOLD, TERRACOTTA, SLATE, GRID_COLOR = (
        "#0F4C5C", "#67A9B8", "#D97706", "#B45309", "#334155", "#E2E8F0"
    )
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelsize": 10.5, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.8,
    })

    # Chart 1
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=220)
    yrs = [r["Year"] for r in inbound_records]
    vals_m = [r["Total_Inbound_K"] / 1000.0 for r in inbound_records]
    bar_colors = [GOLD if y == 2025 else (TEAL_LIGHT if y in (2020, 2021) else TEAL_DARK) for y in yrs]
    bars = ax.bar(yrs, vals_m, color=bar_colors, width=0.62, label="Observed Arrivals (M)")
    for b, v in zip(bars, vals_m):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}M", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=SLATE)
    f_yrs = [2026, 2027, 2028]
    f_vals = [(slope * y + intercept) / 1000.0 for y in f_yrs]
    ax.plot([2025] + f_yrs, [vals_m[-1]] + f_vals, color=TERRACOTTA, linestyle="--", marker="D", markersize=5.5, linewidth=2.0, label=f"Post-COVID OLS Forecast (R²={r2:.3f})")
    for x, y in zip(f_yrs, f_vals):
        ax.text(x, y + 0.45, f"{y:.1f}M", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=TERRACOTTA)
    ax.set_xticks(range(2014, 2029))
    ax.set_xticklabels([str(y) for y in range(2014, 2029)], rotation=40, ha="right", fontsize=8.5)
    ax.set_ylim(0, 20.5)
    ax.set_ylabel("Foreign Tourist Arrivals (Millions)")
    ax.set_title("Uzbekistan Inbound Foreign Tourist Arrivals & Forecast (2014–2028)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)
    plt.tight_layout()
    c1 = os.path.join(CHART_DIR, "chart1_inbound_forecast.png")
    fig.savefig(c1, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Chart 2
    sub = [r for r in inbound_records if r["Year"] >= 2018]
    fig, ax = plt.subplots(figsize=(6.5, 3.5), dpi=220)
    x = [r["Year"] for r in sub]
    b1 = [r["Visiting_Relatives_K"] / 1000.0 for r in sub]
    b2 = [r["Leisure_Recreation_K"] / 1000.0 for r in sub]
    b3 = [r["Business_K"] / 1000.0 for r in sub]
    b4 = [r["Other_Purposes_K"] / 1000.0 for r in sub]
    ax.bar(x, b1, width=0.58, color=TEAL_DARK, label="Visiting Relatives")
    ax.bar(x, b2, width=0.58, bottom=b1, color=GOLD, label="Leisure & Recreation")
    b12 = [a + b for a, b in zip(b1, b2)]
    ax.bar(x, b3, width=0.58, bottom=b12, color=TEAL_LIGHT, label="Business")
    b123 = [a + b for a, b in zip(b12, b3)]
    ax.bar(x, b4, width=0.58, bottom=b123, color="#94A3B8", label="Other (Medical/Study)")
    ax.set_xticks(x)
    ax.set_ylim(0, 13.5)
    ax.set_ylabel("Arrivals (Millions)")
    ax.set_title("Inbound Tourist Composition by Travel Purpose (2018–2025)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
    plt.tight_layout()
    c2 = os.path.join(CHART_DIR, "chart2_purpose_composition.png")
    fig.savefig(c2, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Chart 3
    asc = list(reversed(regions_sorted))
    tier_colors = {
        "Tier 1: Premier Hub": GOLD,
        "Tier 2: High-Growth Heritage & Valley": TEAL_DARK,
        "Tier 3: Emerging Regions": TEAL_LIGHT,
    }
    labels = [r["Region"].replace(" region", "").replace("Republic of ", "") for r in asc]
    vals = [r["2025"] / 1000.0 for r in asc]
    colors = [tier_colors[r["Hospitality_Tier"]] for r in asc]
    fig, ax = plt.subplots(figsize=(6.5, 4.1), dpi=220)
    bars = ax.barh(labels, vals, color=colors, height=0.68)
    for b in bars:
        w = b.get_width()
        ax.text(w + 0.6, b.get_y() + b.get_height() / 2, f"{w:.1f}T", va="center", ha="left", fontsize=8.8, fontweight="bold", color=SLATE)
    ax.set_xlim(0, 46)
    ax.set_xlabel("Accommodation & Food Services Volume (Trillion UZS, 2025)")
    ax.set_title("Regional Hospitality Output by K-Means Maturity Tier (2025)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    legend_elements = [
        Patch(facecolor=GOLD, label="Tier 1: Premier Hub"),
        Patch(facecolor=TEAL_DARK, label="Tier 2: Heritage & Valley"),
        Patch(facecolor=TEAL_LIGHT, label="Tier 3: Emerging"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)
    plt.tight_layout()
    c3 = os.path.join(CHART_DIR, "chart3_regional_hospitality_2025.png")
    fig.savefig(c3, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Chart 4
    markets = ["Russia", "China", "Turkey", "Germany", "USA", "Japan", "France", "UK"]
    visitors_k = [1104.1, 430.3, 169.6, 50.8, 47.3, 42.8, 32.9, 30.2]
    growth_lbl = ["1.3×", "2.0×", "+15%", "+26%", "1.4×", "1.5×", "+20%", "+26%"]
    fig, ax = plt.subplots(figsize=(6.5, 3.5), dpi=220)
    y_pos = list(range(len(markets) - 1, -1, -1))
    bar_cols = [GOLD if m in ("Russia", "China") else TEAL_DARK for m in markets]
    bars = ax.barh(y_pos, visitors_k, color=bar_cols, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(markets)
    for b, v, g in zip(bars, visitors_k, growth_lbl):
        ax.text(v + 18, b.get_y() + b.get_height() / 2, f"{v:,.1f}K ({g})", va="center", ha="left", fontsize=8.8, fontweight="bold", color=SLATE)
    ax.set_xlim(0, 1380)
    ax.set_xlabel("Visitors in Thousands (Jan–Oct 2026)")
    ax.set_title("Fastest-Growing Non-Central Asian Source Markets (Jan–Oct 2026)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout()
    c4 = os.path.join(CHART_DIR, "chart4_source_markets_2026.png")
    fig.savefig(c4, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return [c1, c2, c3, c4]


def generate_html_dashboard(in_summary, hosp_summary, regions_sorted):
    rows_html = "\n".join(
        f"<tr><td>{r['Region']}</td><td class='num'>{r['2016']:,.1f}</td>"
        f"<td class='num'>{r['2025']:,.1f}</td><td class='num'>{r['CAGR_2016_2025_Pct']:.2f}%</td>"
        f"<td>{r['Hospitality_Tier']}</td></tr>"
        for r in regions_sorted
    )
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Uzbekistan Tourism Analytics Dashboard (2014–2025)</title>
<style>
  body {{ font-family: 'Segoe UI', Calibri, sans-serif; background:#F4F7F8; color:#1F2933; margin:0; padding:28px; }}
  .wrap {{ max-width:1040px; margin:0 auto; }}
  h1 {{ color:#0F4C5C; margin:0 0 6px; }}
  .sub {{ color:#475569; margin:0 0 22px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-bottom:24px; }}
  .card {{ background:#fff; border-radius:10px; padding:16px; border-top:4px solid #0F4C5C; box-shadow:0 2px 6px rgba(0,0,0,.06); }}
  .card.gold {{ border-top-color:#D97706; }}
  .val {{ font-size:26px; font-weight:700; color:#0F4C5C; }}
  .lbl {{ font-size:13px; color:#475569; margin-top:4px; }}
  .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:24px; }}
  .panel {{ background:#fff; border-radius:10px; padding:16px; box-shadow:0 2px 6px rgba(0,0,0,.06); }}
  .panel img {{ width:100%; border-radius:6px; }}
  table {{ width:100%; border-collapse:collapse; background:#fff; border-radius:10px; overflow:hidden; box-shadow:0 2px 6px rgba(0,0,0,.06); }}
  th {{ background:#0F4C5C; color:#fff; text-align:left; padding:10px 12px; font-size:13px; }}
  td {{ padding:9px 12px; border-bottom:1px solid #E2E8F0; font-size:13px; }}
  td.num, th.num {{ text-align:right; }}
  tr:nth-child(even) {{ background:#F8FAFC; }}
</style></head><body><div class="wrap">
  <h1>Uzbekistan Inbound Tourism &amp; Hospitality Analytics (2014–2025)</h1>
  <p class="sub">IT Project Management: Mini Project 2 · Auto-generated by uzbekistan_tourism_analytics.py (Mode: {'Pandas/NumPy/Matplotlib' if HAS_SCI_STACK else 'Pure Python Standard Library'})</p>
  <div class="kpis">
    <div class="card"><div class="val">{in_summary['total_2025_K']/1000:.2f}M</div><div class="lbl">2025 Inbound Trips ({in_summary['multiple_2014_2025']}× vs 2014)</div></div>
    <div class="card gold"><div class="val">{in_summary['forecast_2026_2028_M'][2028]}M</div><div class="lbl">2028 OLS Forecast (R² = {in_summary['post_covid_ols_r2']})</div></div>
    <div class="card"><div class="val">{hosp_summary['national_hosp_2025_B_UZS']/1000:.1f}T UZS</div><div class="lbl">2025 Hospitality Output ({hosp_summary['national_hosp_multiple']}× vs 2016)</div></div>
    <div class="card gold"><div class="val">r = {hosp_summary['corr_inbound_vs_hosp_2020_2025']}</div><div class="lbl">Post-COVID Arrivals vs Hospitality</div></div>
  </div>
  <div class="grid">
    <div class="panel"><img src="../charts/chart1_inbound_forecast.png" alt="Inbound Forecast"></div>
    <div class="panel"><img src="../charts/chart2_purpose_composition.png" alt="Travel Purpose"></div>
    <div class="panel"><img src="../charts/chart3_regional_hospitality_2025.png" alt="Regional Hospitality"></div>
    <div class="panel"><img src="../charts/chart4_source_markets_2026.png" alt="Source Markets 2026"></div>
  </div>
  <table><thead><tr><th>Region</th><th class="num">2016 (B UZS)</th><th class="num">2025 (B UZS)</th><th class="num">9-Yr CAGR</th><th>K-Means Tier</th></tr></thead>
  <tbody>{rows_html}</tbody></table>
</div></body></html>"""
    dash_path = os.path.join(RESULTS_DIR, "dashboard.html")
    with open(dash_path, "w", encoding="utf-8") as f:
        f.write(html)
    return dash_path


def main():
    inbound_rows = load_csv_rows(INBOUND_CSV)
    hosp_rows = load_csv_rows(HOSP_CSV)

    inbound_records, ols_model, in_summary = analyze_inbound(inbound_rows)
    _, regions_sorted, hosp_summary = analyze_regional_hospitality(hosp_rows, inbound_records)

    charts = []
    if HAS_SCI_STACK:
        charts = generate_matplotlib_charts(inbound_records, ols_model, regions_sorted)
    else:
        for fn in [
            "chart1_inbound_forecast.png",
            "chart2_purpose_composition.png",
            "chart3_regional_hospitality_2025.png",
            "chart4_source_markets_2026.png",
        ]:
            p = os.path.join(CHART_DIR, fn)
            if os.path.exists(p):
                charts.append(p)

    dash_path = generate_html_dashboard(in_summary, hosp_summary, regions_sorted)

    out = {
        "execution_mode": "pandas_numpy_matplotlib" if HAS_SCI_STACK else "pure_python_stdlib",
        "inbound_summary": in_summary,
        "regional_hospitality_summary": hosp_summary,
        "regional_ranking_2025": [
            {
                "Region": r["Region"],
                "2016": r["2016"],
                "2025": r["2025"],
                "CAGR_2016_2025_Pct": round(r["CAGR_2016_2025_Pct"], 2),
                "Share_2025_Pct": round(r["Share_2025_Pct"], 2),
                "Hospitality_Tier": r["Hospitality_Tier"],
            }
            for r in regions_sorted
        ],
        "charts": charts,
        "dashboard_html": dash_path,
    }

    summary_path = os.path.join(RESULTS_DIR, "analytics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fp:
        json.dump(out, fp, indent=2)

    print("=" * 72)
    print("UZBEKISTAN TOURISM & HOSPITALITY ANALYTICS — EXECUTION COMPLETE")
    print(f"Engine Mode : {'Pandas + NumPy + Matplotlib' if HAS_SCI_STACK else 'Pure Python Stdlib (Zero-Dependency Mode)'}")
    print(f"2025 Trips  : {in_summary['total_2025_K']:,.1f}K ({in_summary['multiple_2014_2025']}x vs 2014, CAGR {in_summary['cagr_2014_2025_pct']}%)")
    print(f"OLS Forecast: 2026={in_summary['forecast_2026_2028_M'][2026]}M | 2027={in_summary['forecast_2026_2028_M'][2027]}M | 2028={in_summary['forecast_2026_2028_M'][2028]}M (R2={in_summary['post_covid_ols_r2']})")
    print(f"Hospitality : {hosp_summary['national_hosp_2025_B_UZS']:,.1f}B UZS (2025) | r={hosp_summary['corr_inbound_vs_hosp_2020_2025']} (2020-2025)")
    print(f"Saved JSON  : {summary_path}")
    print(f"Dashboard   : {dash_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()