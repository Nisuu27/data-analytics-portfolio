"""
=============================================================
PROJECT 2: SQL Business Analysis — Customer & Product Sales
=============================================================
Goal: Use complex SQL (CTEs, window functions, aggregations,
joins) to uncover monthly sales trends, customer purchasing
patterns, and top-performing products from relational data.
=============================================================
"""

import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. BUILD AN IN-MEMORY RELATIONAL DATABASE
# ─────────────────────────────────────────────
# Three normalized tables mirror a real e-commerce schema:
#   customers  → who bought
#   products   → what was sold
#   orders     → the transaction fact table

conn = sqlite3.connect(":memory:")   # no file needed; lives in RAM
cur  = conn.cursor()

cur.executescript("""
-- Customers dimension
CREATE TABLE customers (
    customer_id   INTEGER PRIMARY KEY,
    name          TEXT,
    city          TEXT,
    signup_date   TEXT,
    segment       TEXT       -- Consumer | Corporate | Home Office
);

-- Products dimension
CREATE TABLE products (
    product_id    INTEGER PRIMARY KEY,
    product_name  TEXT,
    category      TEXT,
    unit_price    REAL,
    unit_cost     REAL
);

-- Orders fact table
CREATE TABLE orders (
    order_id      INTEGER PRIMARY KEY,
    customer_id   INTEGER REFERENCES customers(customer_id),
    product_id    INTEGER REFERENCES products(product_id),
    order_date    TEXT,
    quantity      INTEGER,
    discount      REAL       -- 0.0 – 0.3
);
""")

# ── Seed customers ──
np.random.seed(7)
cities    = ["Toronto","Vancouver","Montreal","Calgary","Ottawa","Edmonton"]
segments  = ["Consumer","Corporate","Home Office"]
customers = [(i, f"Customer_{i}", np.random.choice(cities),
              f"202{np.random.randint(2,4)}-{np.random.randint(1,13):02d}-01",
              np.random.choice(segments))
             for i in range(1, 201)]
cur.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", customers)

# ── Seed products ──
cat_products = {
    "Electronics":  [("Laptop",1200,700),("Monitor",400,200),("Keyboard",80,30),("Webcam",60,25)],
    "Furniture":    [("Desk",350,180),("Chair",200,90),("Bookshelf",150,70),("Lamp",45,18)],
    "Office Supplies": [("Paper",15,5),("Stapler",12,4),("Pens Pack",8,2),("Notebook",10,3)],
    "Accessories":  [("Mouse",35,12),("USB Hub",25,8),("Mousepad",15,4),("Headset",90,35)],
}
pid  = 1
prod_rows = []
for cat, items in cat_products.items():
    for name, price, cost in items:
        prod_rows.append((pid, name, cat, price, cost))
        pid += 1
cur.executemany("INSERT INTO products VALUES (?,?,?,?,?)", prod_rows)

# ── Seed orders (2 years of data) ──
dates = pd.date_range("2023-01-01", "2024-12-31", freq="D").strftime("%Y-%m-%d").tolist()
order_rows = []
for oid in range(1, 3001):
    cid  = np.random.randint(1, 201)
    pid2 = np.random.randint(1, pid)
    qty  = int(np.random.choice([1,1,1,2,3,5], p=[0.5,0.2,0.1,0.1,0.06,0.04]))
    disc = round(np.random.choice([0,0,0,0.05,0.10,0.20], p=[0.5,0.2,0.1,0.1,0.06,0.04]), 2)
    date = np.random.choice(dates)
    order_rows.append((oid, cid, pid2, date, qty, disc))
cur.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?)", order_rows)
conn.commit()
print("✅ Database seeded with", len(order_rows), "orders")

# ─────────────────────────────────────────────
# HELPER: run a SQL query → DataFrame + print
# ─────────────────────────────────────────────
def run(label, sql):
    df = pd.read_sql_query(sql, conn)
    print(f"\n{'─'*60}\n📌 {label}\n{'─'*60}")
    print(df.to_string(index=False))
    return df

# ─────────────────────────────────────────────
# 2. QUERY A — MONTHLY REVENUE TREND
# ─────────────────────────────────────────────
# Aggregates revenue per month. The SUBSTR extracts
# YYYY-MM from the ISO date string stored in SQLite.
# Revenue = quantity × unit_price × (1 – discount).

q_monthly = run("Monthly Revenue Trend", """
    SELECT
        SUBSTR(o.order_date, 1, 7)              AS month,
        COUNT(DISTINCT o.order_id)              AS num_orders,
        SUM(o.quantity)                         AS units_sold,
        ROUND(SUM(o.quantity * p.unit_price
              * (1 - o.discount)), 2)           AS revenue,
        ROUND(SUM(o.quantity * (p.unit_price - p.unit_cost)
              * (1 - o.discount)), 2)           AS profit
    FROM orders o
    JOIN products p ON p.product_id = o.product_id
    GROUP BY month
    ORDER BY month
""")

# ─────────────────────────────────────────────
# 3. QUERY B — TOP 10 PRODUCTS BY REVENUE
# ─────────────────────────────────────────────
# Simple aggregation with JOIN to bring in product name
# and category, then sorted descending.

q_top_products = run("Top 10 Products by Revenue", """
    SELECT
        p.product_name,
        p.category,
        COUNT(o.order_id)                       AS order_count,
        SUM(o.quantity)                         AS total_units,
        ROUND(SUM(o.quantity * p.unit_price
              * (1 - o.discount)), 2)           AS total_revenue
    FROM orders o
    JOIN products p ON p.product_id = o.product_id
    GROUP BY p.product_id
    ORDER BY total_revenue DESC
    LIMIT 10
""")

# ─────────────────────────────────────────────
# 4. QUERY C — CUSTOMER SEGMENTS: SPENDING & FREQUENCY
# ─────────────────────────────────────────────
# Groups by customer segment; reveals which segment
# drives the most revenue vs. places most orders.

q_segments = run("Revenue & Orders by Customer Segment", """
    SELECT
        c.segment,
        COUNT(DISTINCT c.customer_id)           AS num_customers,
        COUNT(o.order_id)                       AS total_orders,
        ROUND(AVG(o.quantity * p.unit_price
              * (1 - o.discount)), 2)           AS avg_order_value,
        ROUND(SUM(o.quantity * p.unit_price
              * (1 - o.discount)), 2)           AS total_revenue
    FROM customers c
    JOIN orders o  ON o.customer_id = c.customer_id
    JOIN products p ON p.product_id = o.product_id
    GROUP BY c.segment
    ORDER BY total_revenue DESC
""")

# ─────────────────────────────────────────────
# 5. QUERY D — CTE: CUSTOMER LIFETIME VALUE (CLV)
# ─────────────────────────────────────────────
# Uses a CTE to first compute per-customer totals, then
# ranks them using a window function (RANK OVER).
# This demonstrates CTE + window function together.

q_clv = run("Top 20 Customers by Lifetime Value (CTE + Window)", """
    WITH customer_totals AS (
        -- Step 1: compute each customer's total spend
        SELECT
            c.customer_id,
            c.name,
            c.city,
            c.segment,
            COUNT(o.order_id)                   AS order_count,
            ROUND(SUM(o.quantity * p.unit_price
                  * (1 - o.discount)), 2)       AS lifetime_value
        FROM customers c
        JOIN orders   o ON o.customer_id = c.customer_id
        JOIN products p ON p.product_id  = o.product_id
        GROUP BY c.customer_id
    )
    -- Step 2: rank customers within each segment
    SELECT
        name,
        city,
        segment,
        order_count,
        lifetime_value,
        RANK() OVER (
            PARTITION BY segment
            ORDER BY lifetime_value DESC
        )                                       AS rank_in_segment
    FROM customer_totals
    ORDER BY lifetime_value DESC
    LIMIT 20
""")

# ─────────────────────────────────────────────
# 6. QUERY E — MONTH-OVER-MONTH REVENUE GROWTH
# ─────────────────────────────────────────────
# LAG() window function retrieves the previous month's
# revenue so we can compute growth % inline in SQL.

q_mom = run("Month-over-Month Revenue Growth (LAG Window Function)", """
    WITH monthly_rev AS (
        SELECT
            SUBSTR(o.order_date, 1, 7)          AS month,
            ROUND(SUM(o.quantity * p.unit_price
                  * (1 - o.discount)), 2)       AS revenue
        FROM orders o
        JOIN products p ON p.product_id = o.product_id
        GROUP BY month
    )
    SELECT
        month,
        revenue,
        LAG(revenue) OVER (ORDER BY month)      AS prev_month_rev,
        ROUND(
            (revenue - LAG(revenue) OVER (ORDER BY month))
            / LAG(revenue) OVER (ORDER BY month) * 100, 1
        )                                       AS mom_growth_pct
    FROM monthly_rev
    ORDER BY month
""")

# ─────────────────────────────────────────────
# 7. QUERY F — REPEAT PURCHASE RATE
# ─────────────────────────────────────────────
# Uses a CTE to bucket customers as "One-time" vs
# "Repeat" buyers, then calculates the rate.

q_repeat = run("Repeat Purchase Rate by Segment", """
    WITH order_counts AS (
        SELECT customer_id, COUNT(order_id) AS num_orders
        FROM orders
        GROUP BY customer_id
    ),
    labelled AS (
        SELECT
            c.segment,
            CASE WHEN oc.num_orders > 1 THEN 'Repeat' ELSE 'One-time' END AS buyer_type
        FROM customers c
        JOIN order_counts oc ON oc.customer_id = c.customer_id
    )
    SELECT
        segment,
        buyer_type,
        COUNT(*) AS count,
        ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (PARTITION BY segment), 1) AS pct
    FROM labelled
    GROUP BY segment, buyer_type
    ORDER BY segment, buyer_type
""")

# ─────────────────────────────────────────────
# 8. VISUALIZE KEY RESULTS
# ─────────────────────────────────────────────
fig = plt.figure(figsize=(20, 12), facecolor="#0d1117")
fig.suptitle("SQL BUSINESS ANALYSIS — Customer & Product Insights",
             fontsize=18, color="white", fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.35)

BG, ACCENT, ACC2 = "#161b22", "#58a6ff", "#f78166"

def dark(ax, title):
    ax.set_facecolor(BG)
    ax.set_title(title, color="white", fontsize=10, fontweight="bold", pad=7)
    ax.tick_params(colors="#8b949e", labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor("#30363d")

# Panel 1: Monthly revenue line
ax1 = fig.add_subplot(gs[0, :2])
q_monthly["month_dt"] = pd.to_datetime(q_monthly["month"])
ax1.plot(q_monthly["month_dt"], q_monthly["revenue"], color=ACCENT, lw=2.5, marker="o", ms=3)
ax1.plot(q_monthly["month_dt"], q_monthly["profit"],  color=ACC2,   lw=2,   marker="s", ms=3, ls="--")
ax1.fill_between(q_monthly["month_dt"], q_monthly["revenue"], alpha=0.07, color=ACCENT)
ax1.legend(["Revenue","Profit"], facecolor=BG, edgecolor="#30363d", labelcolor="white", fontsize=9)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"${x/1000:.0f}K"))
dark(ax1, "📈 Monthly Revenue vs. Profit")

# Panel 2: Top products bar
ax2 = fig.add_subplot(gs[0, 2])
ax2.barh(q_top_products["product_name"][::-1], q_top_products["total_revenue"][::-1],
         color=ACCENT, edgecolor="none", height=0.6)
ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"${x/1000:.0f}K"))
dark(ax2, "🏆 Top Products")

# Panel 3: Segment revenue
ax3 = fig.add_subplot(gs[1, 0])
ax3.bar(q_segments["segment"], q_segments["total_revenue"],
        color=[ACCENT, ACC2, "#3fb950"], edgecolor="none", width=0.55)
ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"${x/1000:.0f}K"))
dark(ax3, "👥 Revenue by Segment")

# Panel 4: MoM growth
ax4 = fig.add_subplot(gs[1, 1])
valid = q_mom.dropna(subset=["mom_growth_pct"])
colors_bar = [ACCENT if g >= 0 else ACC2 for g in valid["mom_growth_pct"]]
ax4.bar(range(len(valid)), valid["mom_growth_pct"], color=colors_bar, edgecolor="none", width=0.7)
ax4.axhline(0, color="white", lw=0.8, alpha=0.4)
ax4.set_xticks(range(len(valid)))
ax4.set_xticklabels(valid["month"].str[-2:], fontsize=7)
ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"{x:.0f}%"))
dark(ax4, "📊 MoM Revenue Growth %")

# Panel 5: Repeat vs one-time buyers (stacked bar)
ax5 = fig.add_subplot(gs[1, 2])
pivot = q_repeat.pivot(index="segment", columns="buyer_type", values="pct").fillna(0)
pivot.plot(kind="bar", ax=ax5, color=[ACCENT, ACC2], edgecolor="none", width=0.55)
ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda x,_: f"{x:.0f}%"))
ax5.set_xticklabels(pivot.index, rotation=10, color="white", fontsize=8)
ax5.legend(facecolor=BG, edgecolor="#30363d", labelcolor="white", fontsize=8)
dark(ax5, "🔁 Repeat Purchase Rate")

plt.savefig("project2_sql_analysis.png",
            dpi=150, bbox_inches="tight", facecolor="#0d1117")
print("\n✅ SQL analysis chart saved → project2_sql_analysis.png")
conn.close()
plt.close()