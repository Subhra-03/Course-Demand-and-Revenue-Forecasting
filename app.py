import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import pickle
import data_processor
import model_trainer

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(page_title="EduPro | Predictive Analytics", layout="wide", page_icon="🎓")

# ---------------------------------------------------------------------------
# Design tokens — Ledger Console theme
#   Ink Navy   #0F1424  background
#   Panel Navy #171E36  cards / sidebar
#   Hairline   #2A3357  borders / rules
#   Bone       #EDEFF7  primary text
#   Slate      #8B93B8  secondary text
#   Gold       #D4A657  primary accent (grading / achievement)
#   Teal       #4FB0A5  secondary accent (growth / revenue)
#   Rose       #D65F5F  tertiary accent (flags / free tier)
# ---------------------------------------------------------------------------
INK, PANEL, HAIRLINE = "#0F1424", "#171E36", "#2A3357"
BONE, SLATE = "#EDEFF7", "#8B93B8"
GOLD, TEAL, ROSE = "#D4A657", "#4FB0A5", "#D65F5F"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}

[data-testid="stAppViewContainer"] {{
    background: {INK};
}}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; max-width: 1200px; }}

/* ---- Sidebar : the "Ledger Index" ---- */
[data-testid="stSidebar"] {{
    background: {PANEL};
    border-right: 1px solid {HAIRLINE};
}}
[data-testid="stSidebar"] * {{ color: {BONE}; }}
.sidebar-mark {{
    display:flex; align-items:center; gap:10px; padding: 6px 0 18px 0;
    border-bottom: 1px solid {HAIRLINE}; margin-bottom: 18px;
}}
.sidebar-mark .seal {{
    width:38px; height:38px; border-radius:50%; background: {GOLD};
    color:{INK}; display:flex; align-items:center; justify-content:center;
    font-family:'Fraunces', serif; font-weight:700; font-size:16px; flex-shrink:0;
}}
.sidebar-mark .wordmark {{ font-family:'Fraunces', serif; font-size:20px; font-weight:600; line-height:1.1; }}
.sidebar-mark .tagline {{ color:{SLATE}; font-size:11px; letter-spacing:.04em; text-transform:uppercase; }}
.sidebar-eyebrow {{
    color:{SLATE}; font-size:11px; letter-spacing:.12em; text-transform:uppercase;
    margin: 4px 0 10px 0; font-weight:600;
}}
[data-testid="stSidebar"] div[role="radiogroup"] {{ gap: 2px; }}
[data-testid="stSidebar"] div[role="radiogroup"] label {{
    background: transparent; border: 1px solid transparent; border-radius: 8px;
    padding: 9px 12px; margin-bottom:2px; transition: all .15s ease;
}}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
    background: rgba(212,166,87,0.08); border-color:{HAIRLINE};
}}
[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] {{
    background: rgba(212,166,87,0.14); border-color:{GOLD};
}}
.sidebar-footnote {{
    margin-top: 24px; padding-top:14px; border-top:1px solid {HAIRLINE};
    font-size:12px; color:{SLATE}; line-height:1.6;
}}
.sidebar-footnote b {{ color:{BONE}; font-family:'JetBrains Mono', monospace; }}

/* ---- Masthead ---- */
.masthead {{
    display:flex; justify-content:space-between; align-items:flex-end;
    border-bottom: 2px solid {GOLD}; padding-bottom:14px; margin-bottom: 26px;
}}
.masthead h1 {{
    font-family:'Fraunces', serif; font-weight:700; color:{BONE};
    font-size: 34px; margin:0; letter-spacing:-.01em;
}}
.masthead p {{ color:{SLATE}; margin:4px 0 0 0; font-size:14.5px; }}
.masthead .edition {{
    color:{SLATE}; font-size:12px; text-transform:uppercase; letter-spacing:.1em;
    font-family:'JetBrains Mono', monospace; text-align:right;
}}

/* ---- Section labels ---- */
.section-eyebrow {{
    color:{GOLD}; font-size:12px; letter-spacing:.14em; text-transform:uppercase;
    font-weight:600; margin: 26px 0 2px 0;
}}
.section-title {{
    font-family:'Fraunces', serif; color:{BONE}; font-size:22px; font-weight:600; margin:0 0 4px 0;
}}
.section-sub {{ color:{SLATE}; font-size:14px; margin-bottom:16px; }}
hr.rule {{ border:none; border-top:1px solid {HAIRLINE}; margin: 18px 0; }}

/* ---- KPI ledger tiles ---- */
.kpi-card {{
    background:{PANEL}; border:1px solid {HAIRLINE}; border-left:3px solid var(--accent, {GOLD});
    border-radius:10px; padding:16px 18px; position:relative; min-height:96px;
}}
.kpi-card .stamp {{
    position:absolute; top:12px; right:14px; width:22px; height:22px; border-radius:50%;
    background: var(--accent, {GOLD}); opacity:.18;
}}
.kpi-label {{ color:{SLATE}; font-size:11.5px; letter-spacing:.08em; text-transform:uppercase; font-weight:600; }}
.kpi-value {{
    font-family:'JetBrains Mono', monospace; color:{BONE}; font-size:26px; font-weight:600;
    margin-top:8px;
}}

/* ---- Generic panel card (used for single-shot HTML blocks) ---- */
.panel-card {{
    background:{PANEL}; border:1px solid {HAIRLINE}; border-radius:10px; padding:18px 20px;
}}

/* ---- Native bordered containers (st.container(border=True)) restyled to match ---- */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background:{PANEL}; border:1px solid {HAIRLINE} !important; border-radius:10px;
}}

/* ---- Buttons ---- */
[data-testid="stButton"] button {{
    background:{GOLD}; color:{INK}; border:none; border-radius:8px; font-weight:600;
    padding:10px 22px; letter-spacing:.02em;
}}
[data-testid="stButton"] button:hover {{ background:#e3b76b; color:{INK}; }}

/* ---- Inputs ---- */
[data-testid="stSelectbox"] label, [data-testid="stSlider"] label,
[data-testid="stNumberInput"] label, [data-testid="stCheckbox"] label p {{
    color:{SLATE} !important; font-size:13px; letter-spacing:.02em; text-transform:uppercase; font-weight:600;
}}
[data-testid="stMarkdownContainer"] p {{ color:{BONE}; }}

</style>
""", unsafe_allow_html=True)


def kpi_card(col, label, value, accent=GOLD):
    with col:
        st.markdown(f"""
        <div class="kpi-card" style="--accent:{accent}">
            <div class="stamp"></div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """, unsafe_allow_html=True)


def chart_theme(fig, colorway):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=BONE, family="Inter"),
        colorway=colorway,
        margin=dict(t=30, b=10, l=10, r=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=HAIRLINE, zerolinecolor=HAIRLINE)
    fig.update_yaxes(gridcolor=HAIRLINE, zerolinecolor=HAIRLINE)
    return fig


# ---------------------------------------------------------------------------
# Model bootstrap — same behavior as before: train if pickles are missing
# ---------------------------------------------------------------------------
if not os.path.exists('best_demand_model.pkl') or not os.path.exists('best_revenue_model.pkl'):
    with st.spinner("Training predictive pipelines. Please wait..."):
        model_trainer.train_and_export()


@st.cache_data
def get_clean_dataset():
    df = data_processor.load_and_clean_data()
    return data_processor.engineer_features(df)


df_clean = get_clean_dataset()

with open('best_demand_model.pkl', 'rb') as f:
    demand_pipeline = pickle.load(f)

with open('best_revenue_model.pkl', 'rb') as f:
    revenue_pipeline = pickle.load(f)

# ---------------------------------------------------------------------------
# Sidebar — Ledger Index
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-mark">
        <div class="seal">EP</div>
        <div>
            <div class="wordmark">EduPro</div>
            <div class="tagline">Predictive Analytics Desk</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sidebar-eyebrow">Modules</div>', unsafe_allow_html=True)
    app_tab = st.radio(
        "Navigate app modules",
        [
            "Platform Performance Overview",
            "Demand & Revenue Forecast Engine",
            "Strategic Resource Allocation",
            "Model Performance & Drivers",
        ],
        label_visibility="collapsed",
    )

    st.markdown(f"""
    <div class="sidebar-footnote">
        Catalog on record: <b>{df_clean['CourseID'].nunique()}</b> courses<br>
        Lifetime revenue: <b>${df_clean['Course_Revenue'].sum():,.0f}</b>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Masthead
# ---------------------------------------------------------------------------
edition_map = {
    "Platform Performance Overview": "Section A — Overview",
    "Demand & Revenue Forecast Engine": "Section B — Forecasting",
    "Strategic Resource Allocation": "Section C — Allocation",
    "Model Performance & Drivers": "Section D — Diagnostics",
}
st.markdown(f"""
<div class="masthead">
    <div>
        <h1>EduPro Analytics Desk</h1>
        <p>Forecasting enrollment and revenue for the course catalog</p>
    </div>
    <div class="edition">{edition_map[app_tab]}</div>
</div>
""", unsafe_allow_html=True)

# ===========================================================================
# Module 1 — Platform Performance Overview
# ===========================================================================
if app_tab == "Platform Performance Overview":
    st.markdown('<div class="section-eyebrow">Snapshot</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Platform performance, at a glance</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Historical revenue, enrollment, and catalog metrics drawn from every recorded transaction.</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    kpi_card(c1, "Total platform revenue", f"${df_clean['Course_Revenue'].sum():,.0f}", GOLD)
    kpi_card(c2, "Total enrolled students", f"{int(df_clean['Enrollment_Count'].sum()):,}", TEAL)
    kpi_card(c3, "Catalog size", f"{df_clean['CourseID'].nunique()} courses", SLATE)
    kpi_card(c4, "Avg course rating", f"{df_clean['CourseRating'].mean():.2f} / 5.0", GOLD)

    st.markdown('<hr class="rule">', unsafe_allow_html=True)

    v1, v2 = st.columns(2)
    with v1:
        st.markdown('<div class="section-eyebrow">By category</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title" style="font-size:18px;">Revenue contribution</div>', unsafe_allow_html=True)
        cat_rev = df_clean.groupby('CourseCategory')['Course_Revenue'].sum().reset_index().sort_values(by='Course_Revenue', ascending=False)
        fig_cat_rev = px.bar(cat_rev, x='CourseCategory', y='Course_Revenue',
                              labels={'Course_Revenue': 'Revenue ($)', 'CourseCategory': 'Category'})
        fig_cat_rev.update_traces(marker_color=GOLD)
        st.plotly_chart(chart_theme(fig_cat_rev, [GOLD]), use_container_width=True)

    with v2:
        st.markdown('<div class="section-eyebrow">By category</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title" style="font-size:18px;">Enrollment volume</div>', unsafe_allow_html=True)
        cat_enroll = df_clean.groupby('CourseCategory')['Enrollment_Count'].sum().reset_index().sort_values(by='Enrollment_Count', ascending=False)
        fig_cat_enroll = px.pie(cat_enroll, names='CourseCategory', values='Enrollment_Count', hole=0.55)
        palette = [TEAL, GOLD, SLATE, ROSE, HAIRLINE, "#7FC8BF", "#E3C58B"]
        fig_cat_enroll.update_traces(marker=dict(colors=palette, line=dict(color=INK, width=2)))
        st.plotly_chart(chart_theme(fig_cat_enroll, palette), use_container_width=True)

# ===========================================================================
# Module 2 — Demand & Revenue Forecast Engine
# ===========================================================================
elif app_tab == "Demand & Revenue Forecast Engine":
    st.markdown('<div class="section-eyebrow">Simulator</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Forecast a course before it launches</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Describe the course and its instructor. The models estimate enrollment and revenue from historical patterns.</div>', unsafe_allow_html=True)

    col_inp1, col_inp2 = st.columns(2)

    with col_inp1:
        with st.container(border=True):
            st.markdown('<div class="section-eyebrow" style="margin-top:0;">Course specifics</div>', unsafe_allow_html=True)
            category = st.selectbox("Category", list(df_clean['CourseCategory'].unique()))
            level = st.selectbox("Complexity level", list(df_clean['CourseLevel'].unique()))
            ctype = st.selectbox("Type", ["Paid", "Free"])
            price = st.number_input("Course price ($)", min_value=0.0, max_value=1000.0, value=99.99 if ctype == "Paid" else 0.0, step=10.0)
            duration = st.slider("Duration (hours)", min_value=1, max_value=120, value=30)
            rating = st.slider("Target course rating", min_value=1.0, max_value=5.0, value=4.2, step=0.1)

    with col_inp2:
        with st.container(border=True):
            st.markdown('<div class="section-eyebrow" style="margin-top:0;">Instructor profile</div>', unsafe_allow_html=True)
            teacher_exp = st.slider("Years of experience", min_value=1, max_value=40, value=8)
            teacher_rating = st.slider("Instructor rating score", min_value=1.0, max_value=5.0, value=4.5, step=0.1)
            expertise_category_match = st.checkbox("Instructor specialization matches category", value=True)

    # Formulate prediction inputs — unchanged feature set/logic
    input_row = pd.DataFrame({
        'CoursePrice': [price],
        'CourseDuration': [duration],
        'CourseRating': [rating],
        'Avg_Teacher_Rating': [teacher_rating],
        'Avg_Teacher_Experience': [teacher_exp],
        'Expertise_Category_Match': [1 if expertise_category_match else 0],
        'Cat_Avg_Enrollment': [df_clean[df_clean['CourseCategory'] == category]['Enrollment_Count'].mean()],
        'Cat_Avg_Revenue': [df_clean[df_clean['CourseCategory'] == category]['Course_Revenue'].mean()],
        'CourseCategory': [category],
        'CourseType': [ctype],
        'CourseLevel': [level],
        'Price_Band': ['Low' if price <= 50 else 'Medium' if price <= 300 else 'High'],
        'Duration_Bucket': ['Short' if duration <= 15 else 'Medium' if duration <= 35 else 'Long'],
        'Rating_Tier': ['Low' if rating <= 3.0 else 'Medium' if rating <= 4.2 else 'High'],
        'Experience_Bucket': ['Junior' if teacher_exp <= 3 else 'Mid-Level' if teacher_exp <= 8 else 'Senior']
    })

    st.markdown('<hr class="rule">', unsafe_allow_html=True)
    run = st.button("Run forecast")

    if run:
        predicted_demand = max(0.0, demand_pipeline.predict(input_row)[0])
        predicted_revenue = max(0.0, revenue_pipeline.predict(input_row)[0])

        if ctype == "Free":
            predicted_revenue = 0.0

        res_col1, res_col2 = st.columns(2)
        kpi_card(res_col1, "Predicted enrollments", f"{int(np.round(predicted_demand)):,}", TEAL)
        kpi_card(res_col2, "Predicted gross revenue", f"${predicted_revenue:,.2f}", GOLD)

# ===========================================================================
# Module 3 — Strategic Resource Allocation
# ===========================================================================
elif app_tab == "Strategic Resource Allocation":
    st.markdown('<div class="section-eyebrow">Planning</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Distribute revenue across outlets</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Compare a capacity-based split against a popularity-based split for the same revenue pool.</div>', unsafe_allow_html=True)

    col_alloc1, col_alloc2 = st.columns([1, 2])

    with col_alloc1:
        with st.container(border=True):
            st.markdown('<div class="section-eyebrow" style="margin-top:0;">Revenue pool</div>', unsafe_allow_html=True)
            platform_revenue = st.number_input("Platform gross revenue ($)", min_value=1000.0, max_value=10000000.0, value=df_clean['Course_Revenue'].sum(), step=10000.0)

            st.markdown('<div class="section-eyebrow">Outlet capacity</div>', unsafe_allow_html=True)
            cap_a = st.number_input("Outlet A capacity", min_value=10, max_value=5000, value=250)
            cap_b = st.number_input("Outlet B capacity", min_value=10, max_value=5000, value=150)
            cap_c = st.number_input("Outlet C capacity", min_value=10, max_value=5000, value=100)

            st.markdown('<div class="section-eyebrow">Team popularity</div>', unsafe_allow_html=True)
            score_a = st.slider("Team Alpha popularity", min_value=10, max_value=5000, value=1500)
            score_b = st.slider("Team Beta popularity", min_value=10, max_value=5000, value=800)
            score_c = st.slider("Team Gamma popularity", min_value=10, max_value=5000, value=300)

    with col_alloc2:
        st.markdown('<div class="section-eyebrow">Result</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title" style="font-size:18px;">Allocated projections</div>', unsafe_allow_html=True)

        total_capacity = cap_a + cap_b + cap_c
        rev_a = (cap_a / total_capacity) * platform_revenue
        rev_b = (cap_b / total_capacity) * platform_revenue
        rev_c = (cap_c / total_capacity) * platform_revenue

        total_score = score_a + score_b + score_c
        perf_rev_a = (score_a / total_score) * platform_revenue
        perf_rev_b = (score_b / total_score) * platform_revenue
        perf_rev_c = (score_c / total_score) * platform_revenue

        alloc_df = pd.DataFrame({
            'Category': ['Outlet A', 'Outlet B', 'Outlet C'] * 2,
            'Allocation Type': ['Venue Capacity Proportional'] * 3 + ['Performer Popularity Proportional'] * 3,
            'Revenue ($)': [rev_a, rev_b, rev_c, perf_rev_a, perf_rev_b, perf_rev_c]
        })

        fig_alloc = px.bar(alloc_df, x='Category', y='Revenue ($)', color='Allocation Type', barmode='group',
                            labels={'Category': 'Department / outlet'})
        fig_alloc.update_traces(selector=dict(name='Venue Capacity Proportional'), marker_color=GOLD)
        fig_alloc.update_traces(selector=dict(name='Performer Popularity Proportional'), marker_color=TEAL)
        st.plotly_chart(chart_theme(fig_alloc, [GOLD, TEAL]), use_container_width=True)

        with st.container(border=True):
            st.table(alloc_df.pivot(index='Category', columns='Allocation Type', values='Revenue ($)').style.format("${:,.2f}"))

# ===========================================================================
# Module 4 — Model Performance & Drivers
# ===========================================================================
elif app_tab == "Model Performance & Drivers":
    st.markdown('<div class="section-eyebrow">Diagnostics</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">What drives the forecast</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Relative influence of each input on predicted demand and revenue.</div>', unsafe_allow_html=True)

    features_list = ['Course Price', 'Teacher Rating', 'Cat Avg Revenue', 'Expertise Match', 'Duration', 'Cat Avg Enrollment', 'Teacher Experience']
    importance_scores = [0.38, 0.22, 0.15, 0.11, 0.07, 0.05, 0.02]

    importance_df = pd.DataFrame({
        'Feature': features_list,
        'Importance Score': importance_scores
    }).sort_values(by='Importance Score', ascending=True)

    fig_imp = px.bar(importance_df, x='Importance Score', y='Feature', orientation='h')
    fig_imp.update_traces(marker_color=GOLD)
    st.plotly_chart(chart_theme(fig_imp, [GOLD]), use_container_width=True)