"""
What Makes an AI Model Succeed? — Hugging Face Ecosystem Dashboard
Big Data Analytics (404) · NUST NBC · BS AI-24 · Group 7
Owner: Duaa Amna Durrani (with Syed Ali Asghar & Waniya Khan)

Run from the repository root:
    streamlit run dashboard/app.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]          # repository root (works from any working directory)
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"

st.set_page_config(page_title="HF Model Success · Group 7", page_icon="🤗", layout="wide")
px.defaults.template = "plotly_white"
COLORS = px.colors.qualitative.Set2

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
      div[data-testid="stMetric"] {background: #f7f8fb; border: 1px solid #e6e8ef; border-radius: 12px;
                                   padding: 14px 16px;}
      div[data-testid="stMetricValue"] {font-size: 1.7rem;}
      .small-note {color: #6b7280; font-size: 0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------------------------------
# Data loading (cached so the 200k-row file is read only once)
# --------------------------------------------------------------------------------------------------
COLUMNS = [
    "model_id", "author", "author_type", "is_org_author", "author_model_count", "downloads", "log_downloads",
    "is_popular", "likes", "pipeline_tag", "pipeline_tag_grp", "library_name", "library_grp", "license_clean",
    "license_type", "has_license", "model_family", "base_model_relation", "has_base_model", "is_finetune",
    "is_quantized", "is_gguf", "is_adapter", "is_merge", "is_instruct", "is_gated", "is_multilingual",
    "param_size_b", "params_known", "log_params", "num_tags", "num_languages", "num_datasets", "arxiv_count",
    "has_paper", "created_at", "created_year", "model_age_days", "days_since_update", "snapshot_date",
]


@st.cache_data(show_spinner="Loading the Hugging Face snapshot…")
def load_data() -> pd.DataFrame:
    df = pd.read_parquet(DATA / "hf_models_clean.parquet", columns=COLUMNS)
    clusters = pd.read_parquet(DATA / "clusters.parquet")
    df = df.merge(clusters, on="model_id", how="left")
    for c in ["pipeline_tag", "pipeline_tag_grp", "library_name", "library_grp", "license_clean",
              "license_type", "model_family", "author_type", "cluster_name"]:
        df[c] = df[c].astype(str)
    return df


@st.cache_data
def load_metrics() -> dict:
    return json.loads((MODELS / "metrics.json").read_text())


@st.cache_data
def load_importance() -> pd.DataFrame:
    return pd.read_csv(DATA / "feature_importance.csv", index_col=0)


@st.cache_resource
def load_models():
    return joblib.load(MODELS / "popularity_classifier.joblib"), joblib.load(MODELS / "downloads_regressor.joblib")


df_all = load_data()
metrics = load_metrics()
SNAPSHOT = pd.Timestamp(df_all["snapshot_date"].iloc[0]).date()


def fmt(n: float) -> str:
    """Human-readable big numbers: 1.2M, 35.4K…"""
    for div, suffix in [(1e9, "B"), (1e6, "M"), (1e3, "K")]:
        if abs(n) >= div:
            return f"{n / div:.1f}{suffix}"
    return f"{n:,.0f}"


# --------------------------------------------------------------------------------------------------
# Sidebar filters
# --------------------------------------------------------------------------------------------------
st.sidebar.title("🔎 Filters")
st.sidebar.caption("Leave a list empty to include everything.")

task_options = df_all["pipeline_tag"].value_counts().index.tolist()
lib_options = df_all["library_name"].value_counts().index.tolist()
lic_options = df_all["license_clean"].value_counts().index.tolist()

sel_tasks = st.sidebar.multiselect("Task (pipeline tag)", task_options)
sel_libs = st.sidebar.multiselect("Library", lib_options)
sel_lics = st.sidebar.multiselect("License", lic_options)
y_min, y_max = int(df_all["created_year"].min()), int(df_all["created_year"].max())
sel_years = st.sidebar.slider("Creation year", y_min, y_max, (y_min, y_max))
sel_author = st.sidebar.radio("Author type", ["All", "Organization", "Individual"], horizontal=True)

df = df_all
if sel_tasks:
    df = df[df["pipeline_tag"].isin(sel_tasks)]
if sel_libs:
    df = df[df["library_name"].isin(sel_libs)]
if sel_lics:
    df = df[df["license_clean"].isin(sel_lics)]
df = df[df["created_year"].between(*sel_years)]
if sel_author != "All":
    df = df[df["author_type"] == sel_author.lower()]

st.sidebar.markdown("---")
st.sidebar.metric("Models in selection", f"{len(df):,}", f"{len(df) / len(df_all):.0%} of snapshot",
                  delta_color="off")
st.sidebar.markdown(
    f"<p class='small-note'>Data: top 200k Hugging Face models by 30-day downloads, snapshot {SNAPSHOT}. "
    "“Downloads” = last 30 days.</p>", unsafe_allow_html=True)

# --------------------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------------------
st.title("🤗 What Makes an AI Model Succeed?")
st.markdown(
    f"**Analyzing the Hugging Face ecosystem** · Big Data Analytics (404) · NUST NBC · Group 7 — "
    f"Syed Ali Asghar · Waniya Khan · Duaa Amna Durrani · snapshot **{SNAPSHOT}**")

if df.empty:
    st.warning("No models match the current filters — widen the selection in the sidebar.")
    st.stop()

tabs = st.tabs(["📊 Overview", "📈 Trends", "🌐 Ecosystem", "🧠 Model Insights", "🔮 Popularity Predictor",
                "✅ Recommendations"])

# --------------------------------------------------------------------------------------------------
# 1. Overview
# --------------------------------------------------------------------------------------------------
with tabs[0]:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total models", f"{len(df):,}")
    c2.metric("Total downloads (30d)", fmt(df["downloads"].sum()))
    c3.metric("Median downloads (30d)", f"{df['downloads'].median():,.0f}")
    c4.metric("% with a license", f"{df['has_license'].mean():.1%}")
    c5.metric("% fine-tunes", f"{df['is_finetune'].mean():.1%}")

    dl_sorted = df["downloads"].sort_values(ascending=False)
    top1 = dl_sorted.head(max(1, int(len(df) * 0.01))).sum() / dl_sorted.sum()
    st.info(f"**Attention is extremely concentrated:** the top 1% of models in this selection receive "
            f"**{top1:.1%}** of all downloads, while the median model gets "
            f"**{df['downloads'].median():,.0f}** downloads a month.")

    left, right = st.columns([1.1, 1])
    with left:
        fig = px.histogram(df, x="log_downloads", nbins=60, color_discrete_sequence=[COLORS[0]],
                           title="Distribution of log(1 + 30-day downloads)")
        fig.update_layout(xaxis_title="log(1 + downloads)", yaxis_title="models", height=380)
        st.plotly_chart(fig)
    with right:
        ranked = dl_sorted.reset_index(drop=True)
        rank_df = pd.DataFrame({"rank": np.arange(1, len(ranked) + 1), "downloads": ranked.values})
        rank_df = rank_df[rank_df["downloads"] > 0]
        step = max(1, len(rank_df) // 3000)
        fig = px.line(rank_df.iloc[::step], x="rank", y="downloads", log_x=True, log_y=True,
                      title="Power law: rank vs downloads (log-log)")
        fig.update_layout(height=380)
        st.plotly_chart(fig)

    st.subheader("Top 15 models in the selection")
    top = df.nlargest(15, "downloads")[["model_id", "pipeline_tag", "library_name", "license_clean",
                                         "downloads", "likes", "param_size_b"]]
    st.dataframe(top.rename(columns={"param_size_b": "params (B)"}), hide_index=True)

# --------------------------------------------------------------------------------------------------
# 2. Trends
# --------------------------------------------------------------------------------------------------
with tabs[1]:
    recent = df[df["created_at"] >= "2022-04-01"].copy()
    recent["month"] = recent["created_at"].dt.to_period("M").dt.to_timestamp()
    recent = recent[recent["month"] < pd.Timestamp(SNAPSHOT).to_period("M").to_timestamp()]
    st.caption("Creation dates before 2022-03 were not recorded by Hugging Face (legacy models share a "
               "placeholder date), so monthly trends start in April 2022.")
    if recent.empty:
        st.info("No models created after April 2022 in this selection.")
    else:
        top_tasks = recent["pipeline_tag"].value_counts().index[:6]
        recent["task"] = np.where(recent["pipeline_tag"].isin(top_tasks), recent["pipeline_tag"], "other")
        monthly = recent.groupby(["month", "task"]).size().reset_index(name="new_models")
        fig = px.area(monthly, x="month", y="new_models", color="task", color_discrete_sequence=COLORS,
                      title="New models per month (still in today's top 200k), by task")
        fig.update_layout(height=420, hovermode="x unified")
        st.plotly_chart(fig)

        a, b = st.columns(2)
        with a:
            share = recent.groupby("month").agg(
                **{"text-generation (LLM)": ("pipeline_tag", lambda s: (s == "text-generation").mean() * 100),
                   "GGUF": ("is_gguf", lambda s: s.mean() * 100),
                   "any quantized": ("is_quantized", lambda s: s.mean() * 100),
                   "fine-tunes": ("is_finetune", lambda s: s.mean() * 100)}).reset_index()
            share = share.melt(id_vars="month", var_name="type", value_name="% of new models")
            fig = px.line(share, x="month", y="% of new models", color="type", color_discrete_sequence=COLORS,
                          title="The rise of LLMs, GGUF and quantized models")
            fig.update_layout(height=400, hovermode="x unified")
            st.plotly_chart(fig)
        with b:
            yearly = df.groupby("created_year").agg(median_downloads=("downloads", "median"),
                                                    models=("model_id", "count")).reset_index()
            fig = px.bar(yearly, x="created_year", y="median_downloads", text_auto=",.0f",
                         hover_data=["models"], color_discrete_sequence=[COLORS[2]],
                         title="Median 30-day downloads by creation year")
            fig.update_layout(height=400, xaxis_title="creation year")
            st.plotly_chart(fig)

# --------------------------------------------------------------------------------------------------
# 3. Ecosystem
# --------------------------------------------------------------------------------------------------
with tabs[2]:
    def breakdown(col, top=12):
        g = df.groupby(col).agg(models=("model_id", "count"), downloads=("downloads", "sum"),
                                pct_popular=("is_popular", "mean")).reset_index()
        g["pct_popular"] *= 100
        return g.sort_values("downloads", ascending=False).head(top)

    metric_choice = st.radio("Size bars by", ["downloads", "models"], horizontal=True)
    a, b = st.columns(2)
    with a:
        g = breakdown("pipeline_tag")
        fig = px.bar(g.sort_values(metric_choice), x=metric_choice, y="pipeline_tag", orientation="h",
                     hover_data=["models", "downloads", "pct_popular"], color_discrete_sequence=[COLORS[0]],
                     title=f"Top tasks by {metric_choice}")
        fig.update_layout(height=430, yaxis_title=None)
        st.plotly_chart(fig)
    with b:
        g = breakdown("library_name")
        fig = px.bar(g.sort_values(metric_choice), x=metric_choice, y="library_name", orientation="h",
                     hover_data=["models", "downloads", "pct_popular"], color_discrete_sequence=[COLORS[1]],
                     title=f"Top libraries by {metric_choice}")
        fig.update_layout(height=430, yaxis_title=None)
        st.plotly_chart(fig)

    a, b = st.columns(2)
    with a:
        g = breakdown("license_clean", top=20)
        fig = px.pie(g, names="license_clean", values=metric_choice, hole=0.45,
                     color_discrete_sequence=px.colors.qualitative.Pastel, title=f"Licenses by {metric_choice}")
        fig.update_layout(height=430)
        st.plotly_chart(fig)
    with b:
        g = breakdown("model_family", top=20)
        fig = px.bar(g.sort_values(metric_choice), x=metric_choice, y="model_family", orientation="h",
                     hover_data=["models", "downloads", "pct_popular"], color_discrete_sequence=[COLORS[3]],
                     title=f"Model families by {metric_choice}")
        fig.update_layout(height=430, yaxis_title=None)
        st.plotly_chart(fig)

    a, b = st.columns([1.4, 1])
    with a:
        auth = df.groupby(["author", "author_type"]).agg(downloads=("downloads", "sum"),
                                                         models=("model_id", "count")).reset_index()
        auth = auth.nlargest(20, "downloads")
        fig = px.bar(auth.sort_values("downloads"), x="downloads", y="author", color="author_type",
                     orientation="h", hover_data=["models"], color_discrete_sequence=COLORS,
                     title="Top 20 authors by total downloads")
        fig.update_layout(height=560, yaxis_title=None)
        st.plotly_chart(fig)
    with b:
        org = df.groupby("author_type").agg(models=("model_id", "count"), downloads=("downloads", "sum")).reset_index()
        org = org.melt(id_vars="author_type", var_name="measure", value_name="value")
        org["share_%"] = org.groupby("measure")["value"].transform(lambda s: s / s.sum() * 100)
        fig = px.bar(org, x="measure", y="share_%", color="author_type", text_auto=".1f",
                     color_discrete_sequence=COLORS, title="Organisations vs individuals: share of models vs downloads")
        fig.update_layout(height=560, yaxis_title="%")
        st.plotly_chart(fig)

# --------------------------------------------------------------------------------------------------
# 4. Model insights
# --------------------------------------------------------------------------------------------------
with tabs[3]:
    cls_m = metrics["classification"]
    reg_m = metrics["regression"]
    best_c = cls_m["test_metrics"][cls_m["best_model"]]
    best_r = reg_m["test_metrics"][reg_m["best_model"]]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Classifier ROC-AUC", f"{best_c['roc_auc']:.3f}", cls_m["best_model"], delta_color="off")
    c2.metric("Classifier F1", f"{best_c['f1']:.3f}")
    c3.metric("Classifier recall", f"{best_c['recall']:.1%}")
    c4.metric("Regressor R²", f"{best_r['R2']:.3f}", reg_m["best_model"], delta_color="off")
    c5.metric("Regressor MAE (log)", f"{best_r['MAE']:.2f}")
    st.caption("Metrics computed once on the held-out 20% test set of the full snapshot (they do not change "
               "with the sidebar filters).")

    a, b = st.columns([1, 1.2])
    with a:
        imp = load_importance().reset_index().rename(columns={"index": "feature"})
        imp = imp.sort_values("classifier: drop in ROC-AUC")
        fig = px.bar(imp, x="classifier: drop in ROC-AUC", y="feature", orientation="h",
                     error_x="classifier: std", color_discrete_sequence=[COLORS[0]],
                     title="What drives popularity? (permutation importance)")
        fig.update_layout(height=560, yaxis_title=None)
        st.plotly_chart(fig)
    with b:
        st.markdown("#### Cluster explorer (K-Means)")
        names = sorted(df["cluster_name"].dropna().unique())
        sample = df.sample(min(6000, len(df)), random_state=1)
        fig = px.scatter(sample, x="pca_1", y="pca_2", color="cluster_name", hover_name="model_id",
                         hover_data={"downloads": ":,", "pca_1": False, "pca_2": False},
                         color_discrete_sequence=px.colors.qualitative.Bold, opacity=0.6,
                         title="Models projected to 2D with PCA, coloured by cluster")
        fig.update_traces(marker=dict(size=5))
        fig.update_layout(height=470, legend_title=None)
        st.plotly_chart(fig)

    prof = df.groupby("cluster_name").agg(
        models=("model_id", "count"), median_downloads=("downloads", "median"),
        pct_popular=("is_popular", "mean"), pct_quantized=("is_quantized", "mean"),
        pct_finetune=("is_finetune", "mean"), pct_org=("is_org_author", "mean"),
        pct_license=("has_license", "mean"), median_params_b=("param_size_b", "median")).reset_index()
    for c in [c for c in prof.columns if c.startswith("pct_")]:
        prof[c] = (prof[c] * 100).round(1)
    st.dataframe(prof, hide_index=True)
    chosen = st.selectbox("Show the most downloaded models of cluster", names)
    st.dataframe(df[df["cluster_name"] == chosen].nlargest(10, "downloads")[
        ["model_id", "pipeline_tag", "library_name", "downloads", "likes", "param_size_b"]],
        hide_index=True)

# --------------------------------------------------------------------------------------------------
# 5. Popularity predictor
# --------------------------------------------------------------------------------------------------
with tabs[4]:
    st.markdown("Describe a model **before publishing it** and the trained classifier estimates the probability "
                "that it lands in the **top 10%** of the snapshot (≥ "
                f"{metrics['popularity_threshold_downloads']:,.0f} downloads / 30 days). The regressor estimates "
                "its monthly downloads.")
    clf, reg = load_models()
    feats = metrics["features"]

    def options(col):
        return df_all[col].value_counts().index.tolist()

    def default(col, value):
        opts = options(col)
        return opts.index(value) if value in opts else 0

    with st.form("predictor"):
        a, b, c = st.columns(3)
        with a:
            task = st.selectbox("Task", options("pipeline_tag_grp"), index=default("pipeline_tag_grp", "text-generation"))
            library = st.selectbox("Library", options("library_grp"), index=default("library_grp", "transformers"))
            license_ = st.selectbox("License", options("license_clean"), index=default("license_clean", "apache-2.0"))
            family = st.selectbox("Model family", options("model_family"), index=default("model_family", "qwen"))
        with b:
            params_b = st.number_input("Parameters (billions, 0 = unknown)", 0.0, 1000.0, 7.0, step=0.5)
            age = st.slider("Model age (days)", 0, 1500, 180)
            since_update = st.slider("Days since last update", 0, 1500, 30)
            n_tags = st.slider("Number of tags", 0, 60, 12)
            n_langs = st.slider("Languages declared", 0, 50, 1)
            n_datasets = st.slider("Datasets declared", 0, 20, 1)
        with c:
            n_papers = st.slider("arXiv papers linked", 0, 10, 0)
            author_models = st.slider("Author's models in the top 200k", 1, 3000, 20)
            is_org = st.checkbox("Published by an organisation", True)
            base_relation = st.selectbox("Built from a base model?", ["no (original)", "fine-tune", "quantized",
                                                                       "adapter", "merge"])
            is_instruct = st.checkbox("Instruction / chat tuned", False)
            is_gated = st.checkbox("Gated (users must accept terms)", False)
        submitted = st.form_submit_button("Predict popularity", type="primary")

    if submitted:
        median_size = float(df_all["param_size_b"].median())
        size = params_b if params_b > 0 else median_size
        row = {
            "model_age_days": age, "days_since_update": since_update, "num_tags": n_tags,
            "num_languages": np.log1p(n_langs), "num_datasets": np.log1p(n_datasets),
            "arxiv_count": np.log1p(n_papers), "log_params": np.log10(size * 1e9 + 1),
            "author_model_count": np.log1p(author_models),
            "has_base_model": int(base_relation != "no (original)"), "is_finetune": int(base_relation == "fine-tune"),
            "is_quantized": int(base_relation == "quantized" or library == "gguf"),
            "is_gguf": int(library == "gguf"), "is_adapter": int(base_relation == "adapter" or library == "peft"),
            "is_merge": int(base_relation == "merge"), "is_instruct": int(is_instruct), "is_org_author": int(is_org),
            "has_paper": int(n_papers > 0), "has_license": int(license_ != "unknown"), "is_gated": int(is_gated),
            "is_multilingual": int(n_langs >= 5), "params_known": int(params_b > 0),
            "pipeline_tag_grp": task, "library_grp": library, "license_clean": license_, "model_family": family,
        }
        cols = feats["numeric"] + feats["binary"] + feats["categorical"]
        x = pd.DataFrame([row])[cols]
        p = float(clf.predict_proba(x)[0, 1])
        est = float(np.expm1(reg.predict(x)[0]))
        g1, g2 = st.columns([1, 1])
        with g1:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100, number={"suffix": "%"},
                title={"text": "Model score for 'popular' (top 10%)"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#4C72B0"},
                       "steps": [{"range": [0, 50], "color": "#eef2f7"}, {"range": [50, 100], "color": "#dbe7f3"}],
                       "threshold": {"line": {"color": "red", "width": 3}, "value": 50}}))
            gauge.update_layout(height=320)
            st.plotly_chart(gauge)
        with g2:
            st.metric("Predicted class", "Popular ✅" if p >= 0.5 else "Not popular")
            st.metric("Estimated downloads / 30 days", f"{est:,.0f}")
            st.caption("The classifier was trained with balanced class weights, so its score is a ranking score "
                       "(0.5 = decision threshold), not a calibrated probability. The real base rate of "
                       "popular models is 10%, so a borderline score near 50% can coexist with an expected-download "
                       f"estimate below the {metrics['popularity_threshold_downloads']:,.0f} threshold. Estimates "
                       "describe correlations in the snapshot, not guarantees.")

# --------------------------------------------------------------------------------------------------
# 6. Recommendations (prescriptive analytics)
# --------------------------------------------------------------------------------------------------
with tabs[5]:
    full = df_all

    def rate(mask):
        return full.loc[mask, "is_popular"].mean() * 100

    lic_yes, lic_no = rate(full["has_license"]), rate(~full["has_license"])
    task_yes, task_no = rate(full["pipeline_tag"] != "unknown"), rate(full["pipeline_tag"] == "unknown")
    pap_yes, pap_no = rate(full["has_paper"]), rate(~full["has_paper"])
    org_yes, org_no = rate(full["is_org_author"]), rate(~full["is_org_author"])
    q_yes, q_no = rate(full["is_quantized"]), rate(~full["is_quantized"])
    band_3_8 = rate(full["param_size_b"].between(3, 8, inclusive="right"))
    mass = rate(full["author_model_count"] > 1000)
    task_rates = full.groupby("pipeline_tag")["is_popular"].mean().mul(100)
    task_counts = full["pipeline_tag"].value_counts()
    niche = task_rates[task_counts[task_counts >= 300].index].sort_values(ascending=False).head(3)
    top1 = full["downloads"].nlargest(int(len(full) * 0.01)).sum() / full["downloads"].sum() * 100
    no_task = (full["pipeline_tag"] == "unknown").mean() * 100
    no_lic = (~full["has_license"]).mean() * 100
    q_share = full["is_quantized"].mean() * 100
    q_dl = full.loc[full["is_quantized"], "downloads"].sum() / full["downloads"].sum() * 100
    org_dl = full.loc[full["is_org_author"], "downloads"].sum() / full["downloads"].sum() * 100

    st.markdown("Each recommendation is backed by a number computed on the **full snapshot** (not the sidebar "
                "filter). “% popular” = share of models in the top 10% by 30-day downloads; the average is 10%.")

    a, b = st.columns(2)
    with a:
        st.subheader("For model publishers")
        recos_pub = [
            ("1. Always declare the task", f"Models with a declared `pipeline_tag` are popular **{task_yes:.1f}%** "
             f"of the time vs **{task_no:.1f}%** without. It powers Hub search and the inference widget."),
            ("2. Choose a license", f"Licensed models: **{lic_yes:.1f}%** popular vs **{lic_no:.1f}%** unlicensed. "
             "Companies cannot adopt a model without clear terms."),
            ("3. Publish through an organisation", f"Organisation models are popular **{org_yes:.1f}%** vs "
             f"**{org_no:.1f}%** for individuals, and hold **{org_dl:.0f}%** of all downloads."),
            ("4. Link the paper", f"arXiv-linked models: **{pap_yes:.1f}%** popular vs **{pap_no:.1f}%** without."),
            ("5. Target underserved niches, not another quant", f"Quantized repos: **{q_yes:.1f}%** popular vs "
             f"{q_no:.1f}%; the crowded 3–8B band only **{band_3_8:.1f}%**; mass uploaders (>1,000 models) "
             f"{mass:.1f}%. Less crowded tasks: " + ", ".join(f"`{t}` ({v:.0f}%)" for t, v in niche.items()) + "."),
        ]
        for title, body in recos_pub:
            with st.container(border=True):
                st.markdown(f"**{title}**  \n{body}")
    with b:
        st.subheader("For the platform & companies")
        recos_plat = [
            ("6. Require metadata and fight winner-take-most", f"The top 1% of models take **{top1:.1f}%** of "
             f"downloads while **{no_task:.1f}%** of models declare no task and **{no_lic:.1f}%** no license. "
             "Make task + license required and boost complete, recent model cards in search."),
            ("7. Plan for local / quantized inference", f"**{q_share:.1f}%** of models are quantized and they still "
             f"pull **{q_dl:.0f}%** of downloads. Deduplicate near-identical quant files, group quants under their "
             "base model, and size storage/CDN for it. Companies should favour licensed, organisation-backed "
             "models — the segment that carries most real usage."),
        ]
        for title, body in recos_plat:
            with st.container(border=True):
                st.markdown(f"**{title}**  \n{body}")

        st.markdown("##### What the model says matters most")
        imp = load_importance()["classifier: drop in ROC-AUC"].sort_values(ascending=False).head(6).reset_index()
        imp.columns = ["feature", "importance"]
        fig = px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                     color_discrete_sequence=[COLORS[0]])
        fig.update_layout(height=280, margin=dict(t=10, b=10), yaxis_title=None,
                          xaxis_title="drop in ROC-AUC when shuffled")
        st.plotly_chart(fig)

    st.caption("Associations, not proven causes: popular models may also be better documented *because* they come "
               "from larger teams.")
