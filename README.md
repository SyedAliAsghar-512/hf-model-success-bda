# What Makes an AI Model Succeed? Analyzing the Hugging Face Ecosystem

**Big Data Analytics (404) · NUST NBC · BS AI-24 · Group 7**

An end-to-end big-data analytics project on **199,995 AI models** from the Hugging Face Hub: data collection from
the official API, cleaning and preprocessing, exploratory analysis, machine learning (classification, regression,
clustering) and an interactive Streamlit dashboard.

## Team and ownership

| Member | Owns | Files |
|---|---|---|
| **Syed Ali Asghar** | Data collection · Modeling (predictive + prescriptive analytics) | `notebooks/01_data_collection.ipynb`, `notebooks/04_modeling.ipynb` |
| **Waniya Khan** | Data cleaning & preprocessing | `notebooks/02_cleaning_preprocessing.ipynb` |
| **Duaa Amna Durrani** | EDA (descriptive analytics) · Dashboard | `notebooks/03_eda.ipynb`, `dashboard/app.py`, `notebooks/05_dashboard_colab.ipynb` |

## Problem statement

More than two million models are published on the Hugging Face Hub by big companies, research labs and
individuals, but attention is extremely unequal: a handful of models are downloaded tens of millions of times a
month while most are barely used. **What separates a model that gets adopted from one that is ignored?**
Model publishers want to invest their GPU time and engineering effort wisely, and the platform and the companies
that choose models need to understand where the ecosystem is going (for example the rise of quantized GGUF
models for local inference). Analytics turns 200k rows of public metadata into evidence for those decisions.

### Analytics types

| Type | Question | Where |
|---|---|---|
| **Descriptive** | *What happened?* Which tasks, libraries, licenses, families and authors dominate downloads; how the Hub changed over time | `03_eda.ipynb`, dashboard (Overview, Trends, Ecosystem) |
| **Predictive** | *What is likely?* Will a model reach the top 10%? How many downloads should it expect? Which segments exist? | `04_modeling.ipynb`, dashboard (Model Insights, Popularity Predictor) |
| **Prescriptive** | *What should stakeholders do?* Number-backed recommendations for publishers and for the platform | end of `04_modeling.ipynb`, dashboard (Recommendations) |

## Dataset

* **Source:** official Hugging Face Hub API through the `huggingface_hub` Python library
  (`HfApi().list_models(sort="downloads", expand=[...])`) — public metadata, no login needed.
* **Sampling frame:** the **top 200,000 models ranked by downloads in the last 30 days**, one snapshot taken on
  **2026-12-07** (199,995 unique models after removing 5 duplicates).
* **Size:** raw file 21 columns (28.9 MB parquet); clean file 58 columns; model-ready file 35 features + 2 targets.
* Raw snapshot: `data/raw/hf_models_raw.parquet` (+ `collection_info.json`). Processed: `data/processed/`.

### Data dictionary (main columns of `hf_models_clean.parquet`)

| Column | Type | Description |
|---|---|---|
| `model_id` | text | Unique repository id `author/name` |
| `author`, `author_type`, `is_org_author` | text / bool | Publisher and whether it is an organisation (heuristic: known orgs + name patterns) |
| `downloads` | int | Downloads in the **last 30 days** at snapshot time |
| `log_downloads` | float | `log1p(downloads)` — **regression target** |
| `is_popular` | 0/1 | Top 10% by 30-day downloads (≥ 2,979) — **classification target** |
| `downloads_all_time`, `likes`, `trending_score` | int / float | Popularity signals (used in EDA only — leakage for prediction) |
| `pipeline_tag` | category | Task, e.g. `text-generation`, `sentence-similarity` (`unknown` if not declared) |
| `library_name` | category | Framework, e.g. `transformers`, `diffusers`, `gguf` |
| `license`, `license_clean`, `license_type` | category | Declared license, top licenses + `other`, and broad family (permissive, non-commercial, …) |
| `model_family` | category | llama, qwen, mistral, gemma, bert, gpt2, t5, whisper, stable-diffusion, … (regex on name / base model) |
| `base_model`, `base_model_relation` | text / category | Parent model and relation: finetune, quantized, adapter, merge |
| `has_base_model`, `is_finetune`, `is_quantized`, `is_gguf`, `is_adapter`, `is_merge` | bool | Derivative-model flags |
| `num_parameters`, `param_size_b`, `param_source` | float / category | Size from safetensors metadata, else parsed from the name (`7B`, `350M`) |
| `num_tags`, `num_languages`, `num_datasets`, `arxiv_count`, `has_paper`, `has_license` | int / bool | Documentation richness |
| `created_at`, `last_modified`, `model_age_days`, `days_since_update` | datetime / int | Time features relative to the snapshot |
| `likes_per_1k_downloads` | float | Engagement ratio (EDA only) |

## Pipeline

```mermaid
flowchart LR
    A[Hugging Face Hub API<br/>huggingface_hub] --> B[01 Data collection<br/>200k models → raw parquet]
    B --> C[02 Cleaning & preprocessing<br/>missing values · types · dedup<br/>outliers · encoding · scaling · selection]
    C --> D[03 EDA<br/>descriptive analytics]
    C --> E[04 Modeling<br/>classification · regression · clustering]
    D --> F[Streamlit + Plotly dashboard]
    E --> F
    E --> G[Prescriptive recommendations]
```

```
Raw (API) ──► Cleaning ──► EDA ──► Modeling ──► Dashboard
```

## How to run

### Locally

```bash
git clone https://github.com/SyedAliAsghar-512/hf-model-success-bda.git
cd hf-model-success-bda
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/          # run 02 → 05 in order (01 re-uses the saved snapshot)
streamlit run dashboard/app.py       # dashboard at http://localhost:8501
```

### In Google Colab

Each notebook starts with a Colab cell that installs what is missing, clones this repository and moves into it.
Notebooks 02–05 read the saved parquet files and never call the API.

| Notebook | Owner | Open |
|---|---|---|
| 01 Data collection | Syed Ali Asghar | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/hf-model-success-bda/blob/main/notebooks/01_data_collection.ipynb) |
| 02 Cleaning & preprocessing | Waniya Khan | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/hf-model-success-bda/blob/main/notebooks/02_cleaning_preprocessing.ipynb) |
| 03 EDA | Duaa Amna Durrani | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/hf-model-success-bda/blob/main/notebooks/03_eda.ipynb) |
| 04 Modeling | Syed Ali Asghar | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/hf-model-success-bda/blob/main/notebooks/04_modeling.ipynb) |
| 05 Dashboard in Colab | Duaa Amna Durrani | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SyedAliAsghar-512/hf-model-success-bda/blob/main/notebooks/05_dashboard_colab.ipynb) |

Notebook 05 starts the Streamlit app inside Colab and opens a public link through a Cloudflare quick tunnel
(or localtunnel as a fallback).

## Key findings

1. **Winner-take-most.** 199,995 models shared 2.82 billion downloads in 30 days, but the **top 1% took 84.6%**
   (Gini 0.970). Downloads follow a power law (slope −1.47 on a log-log rank plot).
2. **Organisations dominate.** They publish 13.6% of the models but receive **71.8% of downloads** and are
   **3.5× more likely** to be in the top 10% (26.0% vs 7.5%).
3. **Infrastructure beats chat.** Text-generation is 26.6% of models but 15.7% of downloads; BERT-family encoders are
   5.4% of models but 22.8% of downloads. Qwen variants now outnumber Llama 2.3 to 1.
4. **A flood of quantized copies.** 62.4% of models are quantized; GGUF went from 0% (2022) to 69% (2024) of new
   uploads — yet quantized repos are less likely to be popular (8.5% vs 12.5%).
5. **Popularity is predictable from metadata.** A Random Forest identifies top-10% models with **ROC-AUC 0.871**
   (5-fold CV 0.870 ± 0.004); exact downloads are harder (R² 0.401). Author portfolio, model age, library, task and
   organisation status drive the predictions. K-Means finds 5 segments; *Big-org flagships & infrastructure*
   (8.8% of models) carries 93.4% of downloads.
6. **Documentation pays.** Declared task 13.2% vs 6.0% popular; license 12.0% vs 5.0%; arXiv paper 17.2% vs 8.5%.

| | |
|---|---|
| ![Power law](reports/figures/03_loglog_rank_powerlaw.png) | ![Organisations vs individuals](reports/figures/03_org_vs_individual.png) |
| ![Rise of GGUF and quantized models](reports/figures/03_rise_llm_gguf_quantized.png) | ![Permutation importance](reports/figures/04_permutation_importance.png) |

### Prescriptive recommendations (details in `04_modeling.ipynb` §11)

* **Publishers:** always declare the task · choose a license · publish through (or partner with) an organisation ·
  link the paper · target underserved niches instead of another quantized copy of a crowded 7–8B base.
* **Platform & companies:** make task + license required and surface complete, recent model cards to counter
  winner-take-most · plan storage/CDN and tooling for quantized local-inference models.

## Dashboard

**Live dashboard:** https://hf-model-success.streamlit.app (Streamlit Community Cloud; dependencies in
`dashboard/requirements.txt`)

`streamlit run dashboard/app.py` → six tabs (Overview, Trends, Ecosystem, Model Insights, Popularity Predictor,
Recommendations) with sidebar filters for task, library, license, creation year and organisation vs individual.

| Overview | Trends |
|---|---|
| ![Overview](reports/figures/dashboard_overview.png) | ![Trends](reports/figures/dashboard_trends.png) |
| **Model Insights** | **Popularity Predictor** |
| ![Model insights](reports/figures/dashboard_model_insights.png) | ![Predictor](reports/figures/dashboard_predictor.png) |
| **Ecosystem** | **Recommendations** |
| ![Ecosystem](reports/figures/dashboard_ecosystem.png) | ![Recommendations](reports/figures/dashboard_recommendations.png) |

## Deliverables

| Deliverable | Location |
|---|---|
| Report (Word) | [`reports/BDA_Group7_Report.docx`](reports/BDA_Group7_Report.docx) |
| Presentation (PowerPoint) | [`reports/BDA_Group7_Presentation.pptx`](reports/BDA_Group7_Presentation.pptx) |
| Source code | `notebooks/`, `dashboard/app.py` |
| Dashboard | `dashboard/app.py` (+ `notebooks/05_dashboard_colab.ipynb` for Colab) |
| Figures | `reports/figures/` |
| Trained models + metrics | `models/` |


## Limitations

* **Downloads are a 30-day window.** `downloads` counts the last 30 days at snapshot time, so very new models with
  a launch spike and old models with steady use are measured on the same short window.
* **Top-N sampling frame.** We only see the top 200,000 models by 30-day downloads (≥ 111 downloads). The long tail
  of models with almost no downloads is not in the data, so "popular" means top 10% *of already-used models*.
* **Single snapshot (2026-12-07).** Rankings change daily; results describe the Hub at that date.
* **Self-declared metadata.** Tags, licenses, datasets and base models are what authors declared; missing tags do
  not always mean the property is absent. Creation dates before March 2022 are a placeholder.
* **Heuristic labels.** `is_org_author` and `model_family` come from name lists and regular expressions.
* **Associations, not causation.** The models show which characteristics go with popularity, not that changing
  one would cause more downloads.

## Tools

Python 3.10 · `huggingface_hub` · Pandas · NumPy · PyArrow (Parquet) · Matplotlib · Seaborn · Plotly (+ Kaleido) ·
scikit-learn · joblib · Streamlit · Jupyter / nbconvert · Playwright (dashboard screenshots).

## Repository structure

```
hf-model-success/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/hf_models_raw.parquet              # API snapshot (+ collection_info.json)
│   └── processed/                             # hf_models_clean, model_ready, clusters, feature importance
├── notebooks/                                 # 01 → 05, executed with outputs saved
├── dashboard/app.py                           # Streamlit + Plotly dashboard
├── models/                                    # joblib pipelines + metrics.json
└── reports/                                   # figures/, Word report, PowerPoint deck
```
