"""
=============================================================
PROJECT 3: Healthcare Analytics — Wait Time & Operations
=============================================================
Goal: Analyze hospital operations data to identify trends in
wait times and scheduling. Clean datasets, create visual
reports to highlight service bottlenecks, and support
process improvement recommendations.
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
# 1. GENERATE SYNTHETIC HOSPITAL OPERATIONS DATA
# ─────────────────────────────────────────────
# Simulates 18 months of patient visit records.
# Columns mirror what you'd export from an EMR system.

np.random.seed(21)
n = 8000

departments   = ["Emergency", "Oncology", "Radiology", "Cardiology",
                  "Pediatrics", "Orthopedics", "General Medicine"]
shifts        = ["Morning (7–15)", "Afternoon (15–23)", "Night (23–7)"]
priorities    = ["Critical", "Urgent", "Semi-Urgent", "Non-Urgent"]
days_of_week  = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

# Base wait times by department (minutes) — reflects real-world variance
dept_wait = {
    "Emergency": (25, 40), "Oncology": (35, 25), "Radiology": (20, 15),
    "Cardiology": (30, 20), "Pediatrics": (22, 18),
    "Orthopedics": (40, 30), "General Medicine": (28, 22),
}
# Priority multiplier — critical patients get seen faster
priority_mult = {"Critical": 0.4, "Urgent": 0.75, "Semi-Urgent": 1.2, "Non-Urgent": 1.8}

dates = pd.date_range("2023-07-01", "2024-12-31", freq="D")

rows = []
for _ in range(n):
    date       = pd.Timestamp(np.random.choice(dates))
    dept       = np.random.choice(departments)
    shift      = np.random.choice(shifts, p=[0.45, 0.35, 0.20])
    priority   = np.random.choice(priorities, p=[0.10, 0.30, 0.35, 0.25])
    mu, sigma  = dept_wait[dept]
    mult       = priority_mult[priority]

    # Night shift increases wait time by ~30%; weekends slightly longer
    shift_adj  = 1.30 if "Night" in shift else (1.10 if "Afternoon" in shift else 1.0)
    weekend_adj = 1.15 if date.dayofweek >= 5 else 1.0

    wait_time   = max(2, np.random.normal(mu * mult * shift_adj * weekend_adj, sigma))
    consult_time = max(5, np.random.normal(15, 8))   # time with doctor
    total_los    = round(wait_time + consult_time + np.random.uniform(5, 30), 1)  # length of stay

    admitted   = np.random.choice([True, False], p=[0.18, 0.82])
    satisfied  = max(1, min(5, int(np.random.normal(4 - wait_time/60, 0.8))))  # satisfaction 1–5

    rows.append({
        "Date": date, "Weekday": days_of_week[date.dayofweek],
        "Department": dept, "Shift": shift, "Priority": priority,
        "WaitTime_min": round(wait_time, 1),
        "ConsultTime_min": round(consult_time, 1),
        "LengthOfStay_min": total_los,
        "Admitted": admitted,
        "SatisfactionScore": satisfied,
    })

df = pd.DataFrame(rows)
df["Month"]  = df["Date"].dt.to_period("M").astype(str)
df["Quarter"]= df["Date"].dt.to_period("Q").astype(str)

print("✅ Dataset created:", df.shape)
print(df.head(3))

# ─────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────
# Introduce ~3% dirty records to simulate real-world data,
# then demonstrate the cleaning steps.

dirty_idx = np.random.choice(df.index, size=int(n*0.03), replace=False)
df.loc[dirty_idx[:50], "WaitTime_min"] = np.nan       # missing values
df.loc[dirty_idx[50:80], "WaitTime_min"] = -5         # negative wait (entry error)
df.loc[dirty_idx[80:], "SatisfactionScore"] = 99      # out-of-range score

print("\n🧹 Before cleaning:")
print(f"  Null WaitTime rows     : {df['WaitTime_min'].isna().sum()}")
print(f"  Negative WaitTime rows : {(df['WaitTime_min'] < 0).sum()}")
print(f"  Invalid SatisfScore    : {(df['SatisfactionScore'] > 5).sum()}")

# Fix 1: fill missing wait times with department median
dept_medians = df.groupby("Department")["WaitTime_min"].median()
df["WaitTime_min"] = df.apply(
    lambda r: dept_medians[r["Department"]] if pd.isna(r["WaitTime_min"]) else r["WaitTime_min"], axis=1
)

# Fix 2: clamp negative values to 1 minute
df["WaitTime_min"] = df["WaitTime_min"].clip(lower=1)

# Fix 3: replace invalid satisfaction scores with median (3)
df.loc[df["SatisfactionScore"] > 5, "SatisfactionScore"] = df["SatisfactionScore"].median()

print("\n✅ After cleaning:")
print(f"  Null WaitTime rows     : {df['WaitTime_min'].isna().sum()}")
print(f"  Negative WaitTime rows : {(df['WaitTime_min'] < 0).sum()}")
print(f"  Invalid SatisfScore    : {(df['SatisfactionScore'] > 5).sum()}")

# ─────────────────────────────────────────────
# 3. BOTTLENECK ANALYSIS
# ─────────────────────────────────────────────

# A. Average wait time by department
dept_wait_avg = df.groupby("Department")["WaitTime_min"].agg(["mean","median","std"]).round(1)
print("\n🏥 Average Wait Time by Department (minutes):")
print(dept_wait_avg)

# B. Monthly trend — are wait times improving?
monthly_wait = df.groupby("Month")["WaitTime_min"].mean().reset_index()
monthly_wait.columns = ["Month","AvgWait"]

# C. Shift analysis — which shift has worst performance?
shift_stats = df.groupby("Shift").agg(
    AvgWait=("WaitTime_min","mean"),
    MedianWait=("WaitTime_min","median"),
    Admissions=("Admitted","sum"),
    AvgSatisfaction=("SatisfactionScore","mean")
).round(2)
print("\n⏰ Wait Time & Satisfaction by Shift:")
print(shift_stats)

# D. Priority compliance check — are critical patients being seen fast enough?
#    Target: Critical < 15 min, Urgent < 30 min
priority_stats = df.groupby("Priority")["WaitTime_min"].agg(["mean","median"]).round(1)
priority_stats["Target_min"] = [15, 30, 60, 120]   # based on triage standards
priority_stats["Breached%"] = (
    df.groupby("Priority").apply(
        lambda g: (g["WaitTime_min"] > {"Critical":15,"Urgent":30,"Semi-Urgent":60,"Non-Urgent":120}[g.name]).mean() * 100
    ).round(1).values
)
print("\n🚨 Priority Compliance (% breaching target):")
print(priority_stats)

# E. Satisfaction vs. wait time correlation
corr = df["WaitTime_min"].corr(df["SatisfactionScore"])
print(f"\n📌 Correlation — Wait Time vs. Satisfaction: {corr:.3f}")

# ─────────────────────────────────────────────
# 4. VISUALIZATION
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(20, 14), facecolor="#0a0e1a")
fig.suptitle("HEALTHCARE ANALYTICS — Wait Time & Operations Dashboard",
             fontsize=18, color="white", fontweight="bold", y=0.98)
gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.35)

BG, GREEN, RED, BLUE, GOLD = "#111827", "#10b981", "#ef4444", "#3b82f6", "#f59e0b"

def dark(ax, title):
    ax.set_facecolor(BG)
    ax.set_title(title, color="white", fontsize=10, fontweight="bold", pad=7)
    ax.tick_params(colors="#9ca3af", labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor("#1f2937")

dept_order  = dept_wait_avg.sort_values("mean", ascending=False)

# Panel 1: Department avg wait (full-width bar)
ax1 = fig.add_subplot(gs[0, :])
colors_dept = [RED if v > 35 else (GOLD if v > 25 else GREEN)
               for v in dept_order["mean"]]
bars = ax1.bar(dept_order.index, dept_order["mean"],
               color=colors_dept, edgecolor="none", width=0.6)
ax1.errorbar(range(len(dept_order)), dept_order["mean"], yerr=dept_order["std"],
             fmt="none", color="white", capsize=5, lw=1.5, alpha=0.7)
ax1.axhline(30, color=GOLD, lw=1.5, ls="--", alpha=0.7, label="30-min benchmark")
ax1.set_ylabel("Avg Wait Time (min)", color="#9ca3af")
ax1.legend(facecolor=BG, edgecolor="#1f2937", labelcolor="white", fontsize=8)
for bar in bars:
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
             f"{bar.get_height():.1f}", ha="center", color="white", fontsize=8)
dark(ax1, "🏥 Average Wait Time by Department (error bars = std dev)")

# Panel 2: Monthly wait trend
ax2 = fig.add_subplot(gs[1, :2])
ax2.plot(range(len(monthly_wait)), monthly_wait["AvgWait"],
         color=BLUE, lw=2.5, marker="o", ms=4)
ax2.fill_between(range(len(monthly_wait)), monthly_wait["AvgWait"], alpha=0.1, color=BLUE)
ax2.set_xticks(range(len(monthly_wait)))
ax2.set_xticklabels(monthly_wait["Month"], rotation=40, fontsize=6, ha="right")
ax2.set_ylabel("Avg Wait (min)", color="#9ca3af")
dark(ax2, "📅 Monthly Wait Time Trend")

# Panel 3: Shift comparison
ax3 = fig.add_subplot(gs[1, 2])
shift_labels = [s.split("(")[0].strip() for s in shift_stats.index]
x = np.arange(len(shift_labels))
w = 0.35
ax3.bar(x - w/2, shift_stats["AvgWait"],        width=w, color=BLUE,  edgecolor="none", label="Avg Wait")
ax3.bar(x + w/2, shift_stats["AvgSatisfaction"]*10, width=w, color=GREEN, edgecolor="none", label="Satisf×10")
ax3.set_xticks(x); ax3.set_xticklabels(shift_labels, fontsize=8, color="white")
ax3.legend(facecolor=BG, edgecolor="#1f2937", labelcolor="white", fontsize=7)
dark(ax3, "⏰ Shift: Wait vs. Satisfaction")

# Panel 4: Priority compliance
ax4 = fig.add_subplot(gs[2, 0])
p_order = ["Critical","Urgent","Semi-Urgent","Non-Urgent"]
breach_vals = priority_stats.loc[p_order, "Breached%"]
breach_colors = [RED if v > 20 else (GOLD if v > 10 else GREEN) for v in breach_vals]
ax4.barh(p_order[::-1], breach_vals[::-1], color=breach_colors[::-1],
         edgecolor="none", height=0.55)
ax4.axvline(20, color="white", lw=1, ls="--", alpha=0.5, label="20% threshold")
ax4.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:.0f}%"))
ax4.legend(facecolor=BG, edgecolor="#1f2937", labelcolor="white", fontsize=7)
dark(ax4, "🚨 Triage Target Breach Rate")

# Panel 5: Weekday heatmap (avg wait per dept per weekday)
ax5 = fig.add_subplot(gs[2, 1:])
heatmap_data = df.pivot_table(values="WaitTime_min", index="Department",
                               columns="Weekday", aggfunc="mean")[days_of_week]
im = ax5.imshow(heatmap_data.values, cmap="RdYlGn_r", aspect="auto")
ax5.set_xticks(range(7)); ax5.set_xticklabels(days_of_week, color="white", fontsize=8)
ax5.set_yticks(range(len(heatmap_data.index)))
ax5.set_yticklabels(heatmap_data.index, color="white", fontsize=8)
plt.colorbar(im, ax=ax5, fraction=0.04, label="Avg Wait (min)")
ax5.set_facecolor(BG)
ax5.set_title("🗓 Wait Time Heatmap: Department × Day of Week",
              color="white", fontsize=10, fontweight="bold", pad=7)
# Add cell annotations
for i in range(len(heatmap_data.index)):
    for j in range(7):
        ax5.text(j, i, f"{heatmap_data.values[i,j]:.0f}",
                 ha="center", va="center", color="white", fontsize=7, fontweight="bold")

plt.savefig("project3_healthcare_analytics.png",
            dpi=150, bbox_inches="tight", facecolor="#0a0e1a")
print("\n✅ Healthcare dashboard saved → project3_healthcare_analytics.png")
plt.close()
