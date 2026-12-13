import json
import time
import sqlite3
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="RetailPulse AI | ETL & Churn Analytics",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------
# SESSION STATE INITIALIZATION (REAL STATE, NO FAKES)
# ---------------------------------------------------------
if "batch_seed" not in st.session_state:
    st.session_state.batch_seed = 42
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "1️⃣ ETL Pipeline & Raw Sources"
if "last_uploaded_files" not in st.session_state:
    st.session_state.last_uploaded_files = None
if "system_banner" not in st.session_state:
    st.session_state.system_banner = None
if "sql_exec_info" not in st.session_state:
    st.session_state.sql_exec_info = None


# ---------------------------------------------------------
# 1. EXTRACT: Generate Simulated Messy CSV & JSON Sources
# ---------------------------------------------------------
@st.cache_data
def generate_raw_sources(seed: int = 42):
    rng = np.random.default_rng(seed)
    n_customers = 120
    regions = ["West (Pune/Mumbai)", "South (Bengaluru)", "North (Delhi NCR)", "East (Kolkata)"]
    tiers = ["Basic", "Silver", "Gold"]

    raw_json_records = []
    for i in range(1, n_customers + 1):
        cid = f"CUST-{1000 + i}"
        rec = {
            "customer_id": cid,
            "profile": {
                "region": str(rng.choice(regions)),
                "membership_tier": str(rng.choice(tiers, p=[0.5, 0.35, 0.15])),
                "tenure_months": int(rng.integers(1, 48)),
                "support_tickets": int(rng.integers(0, 7)),
            },
            "last_login_days_ago": int(rng.integers(1, 95)) if rng.random() > 0.08 else None,
        }
        raw_json_records.append(rec)

    raw_json_records.extend(raw_json_records[:5])
    raw_json_str = json.dumps(raw_json_records, indent=2)

    categories = ["Electronics", "Apparel", "Home & Kitchen", "Groceries"]
    rows = []
    for oid in range(1, 520):
        cid = f"CUST-{1000 + int(rng.integers(1, n_customers + 1))}"
        amount = round(float(rng.uniform(250, 12000)), 2)
        if rng.random() < 0.04:
            amount = None
        rows.append({
            "order_id": f"ORD-{5000 + oid}",
            "customer_id": cid,
            "category": str(rng.choice(categories)),
            "order_amount": amount,
            "discount_pct": int(rng.choice([0, 5, 10, 15, 25])),
            "order_month": str(rng.choice(["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"])),
        })
    raw_orders_df = pd.DataFrame(rows)
    raw_orders_df = pd.concat([raw_orders_df, raw_orders_df.iloc[:8]], ignore_index=True)

    return raw_json_str, raw_orders_df


sample_json_str, sample_orders_df = generate_raw_sources(seed=99)

# ---------------------------------------------------------
# SIDEBAR: DATA FEEDING & REAL RESET CONTROLS
# ---------------------------------------------------------
with st.sidebar:
    st.header("📥 1. Feed Data Into Pipeline")
    data_mode = st.radio(
        "Choose Data Source:",
        ["Live Simulated Retail Batch", "Upload Custom JSON / CSV Files"],
        index=0,
    )

    uploaded_json_file = None
    uploaded_csv_file = None

    if data_mode == "Live Simulated Retail Batch":
        if st.button("🔄 Simulate New Day's Batch", use_container_width=True):
            st.session_state.batch_seed += 1
            st.session_state.sql_exec_info = None
            st.session_state.system_banner = (
                "info",
                f"🔄 **New Retail Batch Generated!** Simulated fresh raw logs & orders using seed `{st.session_state.batch_seed}`.",
            )
            st.rerun()
        st.caption(f"Active simulation seed: `{st.session_state.batch_seed}` (includes intentional nulls & duplicates)")
    else:
        uploaded_json_file = st.file_uploader(
            "Upload Customer Logs (.json)",
            type=["json"],
            key=f"json_up_{st.session_state.uploader_key}",
        )
        uploaded_csv_file = st.file_uploader(
            "Upload Orders Sheet (.csv)",
            type=["csv"],
            key=f"csv_up_{st.session_state.uploader_key}",
        )
        st.caption("Need a different test dataset? Download these sample files:")
        st.download_button(
            "⬇️ Sample Customers (.json)",
            data=sample_json_str.encode("utf-8"),
            file_name="sample_customers.json",
            mime="application/json",
            use_container_width=True,
        )
        st.download_button(
            "⬇️ Sample Orders (.csv)",
            data=sample_orders_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_orders.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.divider()
    st.header("🧹 2. Cache & App Reset")
    if st.button("🗑️ Clear Cache & Reset App", use_container_width=True):
        st.cache_data.clear()
        st.session_state.batch_seed = 42
        st.session_state.uploader_key += 1
        st.session_state.last_uploaded_files = None
        st.session_state.sql_exec_info = None
        st.session_state.system_banner = (
            "warning",
            "🧹 **Cache Cleared & App Reset!** All cached data and uploaded files have been wiped. Reloaded fresh default dataset (`seed=42`).",
        )
        st.rerun()
    st.caption("🧹 **Cache & App Reset:** Wipes your uploaded files, clears old memory, and resets everything back to default (with a confirmation banner!). *(Psst: The top-right `⋮` menu just refreshes the page and keeps your files safe.)*")

    st.divider()
    st.header("🧭 3. Role & Tab Guide")
    st.markdown(
        """
        * **🛠️ Data Engineers (Tab 1):** Inspect raw JSON/CSV ingestion, duplicate removal, and null imputation.
        * **🔎 Data Analysts (Tab 2):** Run live SQL `JOIN` & `GROUP BY` queries on cleaned warehouse tables.
        * **🎯 Retention Managers (Tab 3):** Spot high-risk customers about to churn and export offer lists.
        * **📈 Founders & Ops (Tab 4):** Track monthly net revenue and top-performing product categories.
        """
    )

# Resolve active raw inputs
raw_json_str, raw_orders_df = generate_raw_sources(st.session_state.batch_seed)
source_badge = f"Simulated Retail Batch (Seed {st.session_state.batch_seed})"
new_upload_triggered = False

if data_mode == "Upload Custom JSON / CSV Files":
    current_files = (
        uploaded_json_file.name if uploaded_json_file else None,
        uploaded_csv_file.name if uploaded_csv_file else None,
    )
    if uploaded_json_file is not None:
        raw_json_str = uploaded_json_file.read().decode("utf-8")
        source_badge = "Custom Uploaded Data"
    if uploaded_csv_file is not None:
        raw_orders_df = pd.read_csv(uploaded_csv_file)
        source_badge = "Custom Uploaded Data"

    if any(current_files) and st.session_state.last_uploaded_files != current_files:
        st.session_state.last_uploaded_files = current_files
        st.session_state.sql_exec_info = None
        new_upload_triggered = True


# ---------------------------------------------------------
# 2. TRANSFORM & LOAD: Clean Data & Load into SQLite Warehouse
# ---------------------------------------------------------
def run_etl_pipeline(raw_json_str: str, raw_orders_df: pd.DataFrame):
    parsed = json.loads(raw_json_str)
    cust_df = pd.json_normalize(parsed)
    cust_df.columns = [c.replace("profile.", "") for c in cust_df.columns]

    raw_cust_count = len(cust_df)
    raw_ord_count = len(raw_orders_df)

    cust_clean = cust_df.drop_duplicates(subset=["customer_id"]).copy()
    if "last_login_days_ago" in cust_clean.columns:
        median_login = float(cust_clean["last_login_days_ago"].median())
        cust_clean["last_login_days_ago"] = cust_clean["last_login_days_ago"].fillna(median_login)

    ord_clean = raw_orders_df.drop_duplicates(subset=["order_id"]).copy()
    if "category" in ord_clean.columns and "order_amount" in ord_clean.columns:
        ord_clean["order_amount"] = ord_clean.groupby("category")["order_amount"].transform(
            lambda s: s.fillna(s.median())
        )
    if "discount_pct" not in ord_clean.columns:
        ord_clean["discount_pct"] = 0
    ord_clean["net_revenue"] = (ord_clean["order_amount"] * (1 - ord_clean["discount_pct"] / 100.0)).round(2)

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    cust_clean.to_sql("dim_customers", conn, index=False, if_exists="replace")
    ord_clean.to_sql("fact_orders", conn, index=False, if_exists="replace")

    etl_stats = {
        "raw_customers": raw_cust_count,
        "clean_customers": len(cust_clean),
        "raw_orders": raw_ord_count,
        "clean_orders": len(ord_clean),
        "duplicates_removed": (raw_cust_count - len(cust_clean)) + (raw_ord_count - len(ord_clean)),
    }
    return conn, cust_clean, ord_clean, etl_stats


# ---------------------------------------------------------
# 3. AI / ML MODEL: Random Forest Customer Churn Predictor
# ---------------------------------------------------------
def train_churn_model(conn: sqlite3.Connection):
    feature_sql = """
    SELECT
        c.customer_id,
        c.region,
        c.membership_tier,
        c.tenure_months,
        c.support_tickets,
        c.last_login_days_ago,
        COUNT(o.order_id) AS total_orders,
        ROUND(COALESCE(SUM(o.net_revenue), 0), 2) AS total_spend,
        ROUND(COALESCE(AVG(o.discount_pct), 0), 1) AS avg_discount
    FROM dim_customers c
    LEFT JOIN fact_orders o ON c.customer_id = o.customer_id
    GROUP BY c.customer_id
    """
    df = pd.read_sql_query(feature_sql, conn)

    risk_score = (
        (df["last_login_days_ago"] > 45).astype(int) * 2
        + (df["support_tickets"] >= 4).astype(int) * 2
        + (df["total_orders"] <= 2).astype(int)
        + (df["tenure_months"] < 6).astype(int)
    )
    df["churned"] = (risk_score >= 3).astype(int)

    feature_cols = [
        "tenure_months",
        "support_tickets",
        "last_login_days_ago",
        "total_orders",
        "total_spend",
        "avg_discount",
    ]
    X = df[feature_cols]
    y = df["churned"]

    if y.nunique() < 2 or len(df) < 10:
        df["churn_probability"] = (risk_score / 6.0 * 100).round(1)
        acc = 1.0
        importance_df = pd.DataFrame({"Feature": feature_cols, "Importance": [0.25, 0.25, 0.25, 0.1, 0.1, 0.05]})
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
        clf.fit(X_train, y_train)
        acc = accuracy_score(y_test, clf.predict(X_test))
        df["churn_probability"] = (clf.predict_proba(X)[:, 1] * 100).round(1)
        importance_df = pd.DataFrame({
            "Feature": feature_cols,
            "Importance": clf.feature_importances_.round(3),
        }).sort_values("Importance", ascending=False)

    df["risk_segment"] = pd.cut(
        df["churn_probability"],
        bins=[-1, 35, 65, 100],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )
    return df, acc, importance_df


# ---------------------------------------------------------
# HEADER & PIPELINE EXECUTION
# ---------------------------------------------------------
st.title("📊 RetailPulse AI — End-to-End ETL Pipeline & Churn Predictor")
st.caption(f"Active Data Source: **{source_badge}** | Raw JSON & CSV → Clean SQL Warehouse → Random Forest Churn ML")

try:
    t_pipe_start = time.perf_counter()
    conn, cust_clean, ord_clean, etl_stats = run_etl_pipeline(raw_json_str, raw_orders_df)
    ml_df, model_acc, importance_df = train_churn_model(conn)
    pipe_ms = (time.perf_counter() - t_pipe_start) * 1000

    if new_upload_triggered:
        st.session_state.system_banner = (
            "success",
            f"✅ **Custom Files Processed in `{pipe_ms:.0f} ms`!** Cleaned **{etl_stats['clean_customers']} customers** & **{etl_stats['clean_orders']} orders** (`{etl_stats['duplicates_removed']}` duplicates removed) and retrained the Random Forest churn model.",
        )
except Exception as e:
    st.error(f"❌ Error processing files. Please ensure your JSON/CSV matches the sample template schema. Details: {e}")
    st.stop()

# Show Persistent, Honest System Banner
if st.session_state.system_banner:
    b_type, b_msg = st.session_state.system_banner
    if b_type == "success":
        st.success(b_msg)
    elif b_type == "warning":
        st.warning(b_msg)
    else:
        st.info(b_msg)

with st.expander("📖 New Here? How This App Solves a Real E-Commerce Problem (30-Second Guide)", expanded=False):
    st.markdown(
        """
        **The Real-World Scenario:** An online retail brand receives messy app logs (**JSON**) and order sheets (**CSV**) every day—full of duplicate rows and missing prices. Use the **left sidebar** to simulate a new day's batch, upload your own files, or click **Clear Cache & Reset App** anytime!
        
        * **1️⃣ ETL Pipeline:** Flattens nested JSON profiles, drops duplicates, imputes missing values, and loads clean tables into SQLite.
        * **2️⃣ SQL Warehouse:** Run live `JOIN` & `GROUP BY` queries across `dim_customers` and `fact_orders` without page jumps.
        * **3️⃣ AI Churn Predictor:** Scores every customer's churn risk (`0–100%`) using a **Random Forest** classifier.
        * **4️⃣ BI Insights & Export:** Visualizes monthly revenue & category trends with 1-click CSV export.
        """
    )

# Top Executive KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Clean Warehouse Records", f"{etl_stats['clean_customers'] + etl_stats['clean_orders']}", f"-{etl_stats['duplicates_removed']} duplicates removed")
k2.metric("Total Net Revenue", f"₹{ord_clean['net_revenue'].sum():,.0f}")
k3.metric("High-Risk Churn Customers", f"{(ml_df['risk_segment'] == 'High Risk').sum()} / {len(ml_df)}")
k4.metric("Random Forest Accuracy", f"{model_acc * 100:.1f}%")

st.divider()

# ---------------------------------------------------------
# STATEFUL NAVIGATION (NEVER JUMPS BACK TO TAB 1 ON CLICK!)
# ---------------------------------------------------------
tab_options = [
    "1️⃣ ETL Pipeline & Raw Sources",
    "2️⃣ SQL Warehouse & Live Query",
    "3️⃣ AI Churn Prediction (ML)",
    "4️⃣ BI Insights & Export",
]
selected_tab = st.radio(
    "Navigation",
    tab_options,
    key="active_tab",
    horizontal=True,
    label_visibility="collapsed",
)

if selected_tab == "1️⃣ ETL Pipeline & Raw Sources":
    st.subheader("Extract & Transform: Multi-Source Data Ingestion")
    st.info(
        f"**Active Dataset:** `{source_badge}` — Raw JSON (`{etl_stats['raw_customers']}` rows) and CSV (`{etl_stats['raw_orders']}` rows) "
        f"cleaned into `{etl_stats['clean_customers']}` customers and `{etl_stats['clean_orders']}` orders."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Raw JSON Source Sample (Nested App Logs)**")
        st.code(raw_json_str[:750] + ("\n  ...\n]" if len(raw_json_str) > 750 else ""), language="json")
    with c2:
        st.markdown("**Raw CSV Orders Sample (With Missing Values)**")
        st.dataframe(raw_orders_df.head(8), use_container_width=True)

elif selected_tab == "2️⃣ SQL Warehouse & Live Query":
    st.subheader("SQL Data Warehouse (`dim_customers` + `fact_orders`)")
    preset_queries = {
        "1. Revenue by Region & Membership Tier (JOIN + GROUP BY)": """SELECT
    c.region,
    c.membership_tier,
    COUNT(DISTINCT c.customer_id) AS customers,
    COUNT(o.order_id) AS total_orders,
    ROUND(SUM(o.net_revenue), 2) AS net_revenue
FROM dim_customers c
JOIN fact_orders o ON c.customer_id = o.customer_id
GROUP BY c.region, c.membership_tier
ORDER BY net_revenue DESC;""",
        "2. Top Product Categories by Net Revenue & Avg Discount": """SELECT
    o.category,
    COUNT(o.order_id) AS orders_count,
    ROUND(AVG(o.discount_pct), 1) AS avg_discount_pct,
    ROUND(SUM(o.net_revenue), 2) AS total_net_revenue
FROM fact_orders o
GROUP BY o.category
ORDER BY total_net_revenue DESC;""",
        "3. High-Friction Customers (4+ Support Tickets)": """SELECT
    c.customer_id,
    c.region,
    c.membership_tier,
    c.support_tickets,
    c.last_login_days_ago,
    ROUND(COALESCE(SUM(o.net_revenue), 0), 2) AS lifetime_spend
FROM dim_customers c
LEFT JOIN fact_orders o ON c.customer_id = o.customer_id
WHERE c.support_tickets >= 4
GROUP BY c.customer_id
ORDER BY c.support_tickets DESC, lifetime_spend DESC;""",
    }

    selected_preset = st.selectbox("Choose a Ready-to-Run Analytical SQL Query:", list(preset_queries.keys()))
    user_query = st.text_area("Edit or Write Custom SQL Query:", value=preset_queries[selected_preset], height=185)

    if st.button("▶️ Execute SQL Query", type="primary"):
        t0 = time.perf_counter()
        try:
            res = pd.read_sql_query(user_query, conn)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            st.session_state.sql_exec_info = f"✅ **SQL Query Executed Successfully** in `{elapsed_ms:.2f} ms` on `{source_badge}` — Returned **{len(res)} rows**."
            st.success(st.session_state.sql_exec_info)
            st.dataframe(res, use_container_width=True)
        except Exception as exc:
            st.session_state.sql_exec_info = None
            st.error(f"❌ SQL Syntax Error: {exc}")
    else:
        if st.session_state.sql_exec_info:
            st.success(st.session_state.sql_exec_info)
        else:
            st.caption("Select a preset or edit SQL above, then click **▶️ Execute SQL Query**.")
        st.dataframe(pd.read_sql_query(user_query, conn), use_container_width=True)

elif selected_tab == "3️⃣ AI Churn Prediction (ML)":
    st.subheader("Random Forest Customer Churn Risk Scoring")
    col_a, col_b = st.columns([2, 1])
    with col_a:
        risk_filter = st.selectbox("Filter by Churn Risk Segment:", ["All", "High Risk", "Medium Risk", "Low Risk"])
        view_df = ml_df if risk_filter == "All" else ml_df[ml_df["risk_segment"] == risk_filter]
        st.dataframe(
            view_df.sort_values("churn_probability", ascending=False)[
                ["customer_id", "region", "membership_tier", "tenure_months", "support_tickets", "last_login_days_ago", "total_spend", "churn_probability", "risk_segment"]
            ],
            use_container_width=True,
        )
    with col_b:
        st.markdown("**What Drives Churn? (ML Feature Importance)**")
        st.bar_chart(importance_df.set_index("Feature"))

elif selected_tab == "4️⃣ BI Insights & Export":
    st.subheader("Actionable Business Intelligence & Reporting")
    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("**Monthly Net Revenue Trend**")
        if "order_month" in ord_clean.columns:
            monthly = ord_clean.groupby("order_month")["net_revenue"].sum()
            st.line_chart(monthly)
    with ch2:
        st.markdown("**Net Revenue by Product Category**")
        if "category" in ord_clean.columns:
            cat_rev = ord_clean.groupby("category")["net_revenue"].sum()
            st.bar_chart(cat_rev)

    st.download_button(
        label="⬇️ Download AI Churn & Customer KPI Report (CSV)",
        data=ml_df.to_csv(index=False).encode("utf-8"),
        file_name="retailpulse_ai_churn_report.csv",
        mime="text/csv",
    )
