"""
=============================================================
PROJECT 1: Sales Performance Dashboard
=============================================================
Goal: Analyze revenue, profit, sales volume, and regional
performance across multiple periods. Build Power BI-ready
KPI visualizations for monthly trends, category performance,
and top products.
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. GENERATE SYNTHETIC SALES DATA
# ─────────────────────────────────────────────
# Simulates a realistic 2-year sales dataset across
# regions, categories, and products.

np.random.seed(42)

regions    = ["Ontario", "Quebec", "BC", "Alberta", "Manitoba"]
categories = ["Electronics", "Clothing", "Home & Garden", "Sports", "Food & Beverage"]
products   = {
    "Electronics":      ["Laptop", "Headphones", "Tablet", "Smartwatch"],
    "Clothing":         ["Jacket", "Sneakers", "T-Shirt", "Jeans"],
    "Home & Garden":    ["Blender", "Lamp", "Plant Pot", "Rug"],
    "Sports":           ["Yoga Mat", "Dumbbell Set", "Bike Helmet", "Water Bottle"],
    "Food & Beverage":  ["Coffee Beans", "Protein Powder", "Olive Oil", "Green Tea"],
}

# Cost margin per category (used to compute profit)
margins = {
    "Electronics": 0.22, "Clothing": 0.45,
    "Home & Garden": 0.38, "Sports": 0.40, "Food & Beverage": 0.30,
}

rows = []
dates = pd.date_range("2024-01-01", "2025-12-31", freq="D")

for _ in range(5000):
    date     = pd.Timestamp(np.random.choice(dates))
    region   = np.random.choice(regions)
    category = np.random.choice(categories)
    product  = np.random.choice(products[category])

    # Revenue varies by category; seasonality bump in Q4
    base_revenue = np.random.uniform(50, 800)
    if category == "Electronics":
        base_revenue *= 3.5
    if date.month in [11, 12]:          # Holiday season spike
        base_revenue *= 1.4

    revenue  = round(base_revenue, 2)
    cost     = round(revenue * (1 - margins[category]), 2)
    profit   = round(revenue - cost, 2)
    units    = max(1, int(np.random.poisson(3)))

    rows.append({
        "Date": date, "Region": region, "Category": category,
        "Product": product, "Revenue": revenue, "Cost": cost,
        "Profit": profit, "Units": units,
    })

df = pd.DataFrame(rows)
df["Month"]   = df["Date"].dt.to_period("M").astype(str)   # e.g. "2024-03"
df["Quarter"] = df["Date"].dt.to_period("Q").astype(str)   # e.g. "2024Q1"
df["Year"]    = df["Date"].dt.year

print("✅ Data generated:", df.shape)
print(df.head(3))

# ─────────────────────────────────────────────
# 2. KPI SUMMARY
# ─────────────────────────────────────────────
# High-level business metrics — the first thing a
# stakeholder looks at on any BI dashboard.

total_revenue = df["Revenue"].sum()
total_profit  = df["Profit"].sum()
total_units   = df["Units"].sum()
profit_margin = (total_profit / total_revenue) * 100
avg_order_val = total_revenue / len(df)

print("\n📊 KPI Summary")
print(f"  Total Revenue : ${total_revenue:,.0f}")
print(f"  Total Profit  : ${total_profit:,.0f}")
print(f"  Profit Margin : {profit_margin:.1f}%")
print(f"  Units Sold    : {total_units:,}")
print(f"  Avg Order Val : ${avg_order_val:.2f}")

# ─────────────────────────────────────────────
# 3. MONTHLY TRENDS
# ─────────────────────────────────────────────
# Aggregates revenue and profit by month so we can
# see seasonality and growth trajectories.

monthly = (
    df.groupby("Month")[["Revenue", "Profit"]]
    .sum()
    .reset_index()
    .sort_values("Month")
)

# ─────────────────────────────────────────────
# 4. CATEGORY PERFORMANCE
# ─────────────────────────────────────────────
# Breaks down how each product category contributes
# to overall revenue and profit.

category_perf = (
    df.groupby("Category")[["Revenue", "Profit", "Units"]]
    .sum()
    .sort_values("Revenue", ascending=False)
    .reset_index()
)
category_perf["Margin%"] = (category_perf["Profit"] / category_perf["Revenue"] * 100).round(1)

# ─────────────────────────────────────────────
# 5. TOP 10 PRODUCTS
# ─────────────────────────────────────────────
top_products = (
    df.groupby("Product")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
    .reset_index()
)

# ─────────────────────────────────────────────
# 6. REGIONAL BREAKDOWN
# ─────────────────────────────────────────────
regional = (
    df.groupby("Region")[["Revenue", "Profit"]]
    .sum()
    .sort_values("Revenue", ascending=False)
    .reset_index()
)

# ─────────────────────────────────────────────
# 7. YEAR-OVER-YEAR COMPARISON
# ─────────────────────────────────────────────
yoy = df.groupby("Year")[["Revenue", "Profit"]].sum().reset_index()

# ─────────────────────────────────────────────
# 8. DASHBOARD VISUALIZATION
# ─────────────────────────────────────────────
# Builds a 6-panel Power BI-style dashboard using
# matplotlib. Each subplot mirrors a common BI visual.

fig = plt.figure(figsize=(20, 16), facecolor="#0f1117")
fig.suptitle("SALES PERFORMANCE DASHBOARD", fontsize=22,
             fontweight="bold", color="white", y=0.98)

gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)
ax1 = fig.add_subplot(gs[0, :])        # Monthly trends — full width
ax2 = fig.add_subplot(gs[1, 0])        # Category revenue bar
ax3 = fig.add_subplot(gs[1, 1])        # Category margin
ax4 = fig.add_subplot(gs[1, 2])        # Regional donut
ax5 = fig.add_subplot(gs[2, :2])       # Top products
ax6 = fig.add_subplot(gs[2, 2])        # YoY comparison

ACCENT  = "#00d4aa"
ACCENT2 = "#ff6b6b"
BG      = "#1a1d2e"
GRID    = "#2a2d3e"

def style_ax(ax, title):
    """Apply consistent dark-theme styling to every axis."""
    ax.set_facecolor(BG)
    ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
    ax.tick_params(colors="#aaaaaa", labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.yaxis.label.set_color("#aaaaaa")
    ax.xaxis.label.set_color("#aaaaaa")

money_fmt = FuncFormatter(lambda x, _: f"${x/1e6:.1f}M")

# ── Panel 1: Monthly Revenue & Profit line chart ──
months_list = monthly["Month"].tolist()
x_idx = range(len(months_list))
ax1.plot(x_idx, monthly["Revenue"], color=ACCENT,  linewidth=2.5, label="Revenue", marker="o", markersize=3)
ax1.plot(x_idx, monthly["Profit"],  color=ACCENT2, linewidth=2,   label="Profit",  marker="s", markersize=3, linestyle="--")
ax1.fill_between(x_idx, monthly["Revenue"], alpha=0.08, color=ACCENT)
ax1.set_xticks(x_idx[::3])
ax1.set_xticklabels(months_list[::3], rotation=30, fontsize=7)
ax1.yaxis.set_major_formatter(money_fmt)
ax1.legend(facecolor=BG, edgecolor=GRID, labelcolor="white", fontsize=9)
style_ax(ax1, "📈 Monthly Revenue vs. Profit")

# ── Panel 2: Category revenue bar chart ──
bars = ax2.barh(category_perf["Category"], category_perf["Revenue"],
                color=ACCENT, edgecolor="none", height=0.6)
ax2.xaxis.set_major_formatter(money_fmt)
for bar, val in zip(bars, category_perf["Revenue"]):
    ax2.text(bar.get_width() * 1.02, bar.get_y() + bar.get_height()/2,
             f"${val/1e6:.1f}M", va="center", color="white", fontsize=7)
style_ax(ax2, "🛒 Revenue by Category")

# ── Panel 3: Category profit margin ──
colors_margin = [ACCENT if m >= 35 else ACCENT2 for m in category_perf["Margin%"]]
ax3.bar(category_perf["Category"], category_perf["Margin%"],
        color=colors_margin, edgecolor="none", width=0.6)
ax3.set_xticklabels(category_perf["Category"], rotation=20, ha="right", fontsize=7)
ax3.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0f}%"))
ax3.axhline(category_perf["Margin%"].mean(), color="white", linewidth=1,
            linestyle="--", alpha=0.5, label=f"Avg {category_perf['Margin%'].mean():.1f}%")
ax3.legend(facecolor=BG, edgecolor=GRID, labelcolor="white", fontsize=7)
style_ax(ax3, "💹 Profit Margin by Category")

# ── Panel 4: Regional donut chart ──
wedge_colors = [ACCENT, ACCENT2, "#f7b731", "#a29bfe", "#74b9ff"]
wedges, texts, autotexts = ax4.pie(
    regional["Revenue"], labels=regional["Region"],
    autopct="%1.0f%%", colors=wedge_colors,
    wedgeprops={"width": 0.5, "edgecolor": "#0f1117", "linewidth": 2},
    pctdistance=0.75
)
for t in texts:
    t.set_color("white"); t.set_fontsize(8)
for at in autotexts:
    at.set_color("#0f1117"); at.set_fontsize(7); at.set_fontweight("bold")
style_ax(ax4, "🗺 Revenue Share by Region")

# ── Panel 5: Top 10 products ──
bar_colors = [ACCENT if i < 3 else "#4a90d9" for i in range(len(top_products))]
ax5.barh(top_products["Product"][::-1], top_products["Revenue"][::-1],
         color=bar_colors[::-1], edgecolor="none", height=0.65)
ax5.xaxis.set_major_formatter(money_fmt)
style_ax(ax5, "🏆 Top 10 Products by Revenue")

# ── Panel 6: Year-over-year ──
x_yoy = np.arange(len(yoy))
w = 0.35
ax6.bar(x_yoy - w/2, yoy["Revenue"], width=w, color=ACCENT,  label="Revenue", edgecolor="none")
ax6.bar(x_yoy + w/2, yoy["Profit"],  width=w, color=ACCENT2, label="Profit",  edgecolor="none")
ax6.set_xticks(x_yoy)
ax6.set_xticklabels(yoy["Year"].astype(str), color="white")
ax6.yaxis.set_major_formatter(money_fmt)
ax6.legend(facecolor=BG, edgecolor=GRID, labelcolor="white", fontsize=8)
style_ax(ax6, "📅 Year-over-Year Comparison")

# ── KPI banner strip across the top ──
kpis = [
    ("Total Revenue",  f"${total_revenue/1e6:.1f}M"),
    ("Total Profit",   f"${total_profit/1e6:.1f}M"),
    ("Profit Margin",  f"{profit_margin:.1f}%"),
    ("Units Sold",     f"{total_units:,}"),
    ("Avg Order",      f"${avg_order_val:.0f}"),
]
for i, (label, val) in enumerate(kpis):
    fig.text(0.05 + i * 0.19, 0.955, val,    fontsize=15, fontweight="bold",
             color=ACCENT,  transform=fig.transFigure)
    fig.text(0.05 + i * 0.19, 0.940, label,  fontsize=8,
             color="#888888", transform=fig.transFigure)

plt.savefig("project1_sales_dashboard.png",
            dpi=150, bbox_inches="tight", facecolor="#0f1117")
print("\n✅ Dashboard saved → project1_sales_dashboard.png")
plt.close()
