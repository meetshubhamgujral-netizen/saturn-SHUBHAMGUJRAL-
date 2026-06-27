# 🪐 Saturn – AI Market Understanding Dashboard

A colourful, interactive **Streamlit** analytics platform that performs descriptive
analytics, diagnostic analytics, machine learning, explainable AI and
dataset-grounded conversational analysis — **exclusively on the dataset you
upload**. No sample data is bundled and no insight is ever invented from outside
knowledge.

Built to look like a modern BI tool (Power BI / Tableau / Looker Studio) rather
than a notebook: gradient hero, KPI cards, tabs, hover effects and Plotly
visuals throughout.

---

## ✨ Features

| Module | What it does |
| --- | --- |
| 🏠 **Home** | Hero landing + live KPI overview of the loaded dataset |
| 📁 **Upload Dataset** | CSV / Excel / JSON upload, auto type detection, target suggestions |
| 🔎 **Data Explorer** | Profiling, dtypes, missing-value map, filter & preview |
| 🧹 **Data Cleaning** | Missing values, duplicates, outliers, encoding, scaling, feature selection — with an audit trail and reset |
| 📊 **Descriptive Analytics** | Summary stats, correlation & covariance, distributions, pivots, frequency tables, top/bottom, trends |
| 📈 **Diagnostic Analytics** | Random-forest drivers, Chi-Square, ANOVA, T-Test, PCA, segment analysis — each with a plain-English interpretation |
| 🤖 **Machine Learning** | Auto classification/regression/clustering detection, a full model zoo, single-model training and side-by-side comparison |
| 🧠 **Explainable AI** | Native importance, permutation importance, optional SHAP, single-prediction breakdown |
| 💬 **AI Data Chat** | Deterministic, dataset-grounded Q&A — **no API key, no outside knowledge** |
| 📑 **Reports** | Export cleaned data (CSV/Excel), predictions, summary stats and a PDF/HTML report |
| ⚙️ **Settings** | Reset, clear session, theme & about |

---

## 🚀 Quick start

```bash
# 1. Clone
git clone <your-repo-url>.git
cd saturn-dashboard

# 2. (Recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
streamlit run app.py
```

The app opens at <http://localhost:8501>. Upload a file on the **Upload Dataset**
page and the rest of the modules unlock automatically.

> **Python 3.11 or 3.12 recommended.**

---

## ☁️ Deploy to Streamlit Community Cloud

1. Push this folder to a public GitHub repository.
2. On <https://share.streamlit.io> click **New app**.
3. Point it at your repo, branch and `app.py`.
4. Deploy — `requirements.txt` is detected automatically. No code changes needed.

---

## 🧩 Optional dependencies

The core app runs on the required packages alone. Three extras unlock more when
present, and the app **degrades gracefully** (hides the relevant control with a
note) when they are absent:

| Package | Unlocks |
| --- | --- |
| `xgboost` | XGBoost classifier / regressor in the model zoo |
| `shap` | SHAP feature-impact plots on the Explainable AI page |
| `reportlab` | True PDF report export (otherwise a styled HTML report is produced) |

---

## 🗂️ Project structure

```
saturn-dashboard/
├── app.py                     # Home / entry point
├── pages/                     # One file per sidebar module (Streamlit multipage)
│   ├── 1_📁_Upload_Dataset.py
│   ├── 2_🔎_Data_Explorer.py
│   ├── 3_🧹_Data_Cleaning.py
│   ├── 4_📊_Descriptive_Analytics.py
│   ├── 5_📈_Diagnostic_Analytics.py
│   ├── 6_🤖_Machine_Learning.py
│   ├── 7_🧠_Explainable_AI.py
│   ├── 8_💬_AI_Data_Chat.py
│   ├── 9_📑_Reports.py
│   └── 10_⚙️_Settings.py
├── utils/                     # Streamlit-free computation core (unit-testable)
│   ├── data_loader.py         #   loading, type inference, profiling
│   ├── cleaning.py            #   cleaning transforms
│   ├── analytics.py           #   descriptive analytics + Plotly figures
│   ├── diagnostics.py         #   statistical tests, PCA, drivers
│   ├── ml.py                  #   task detection, model zoo, evaluation
│   ├── explain.py             #   permutation / SHAP / breakdown
│   ├── chat.py                #   deterministic NL query engine
│   ├── reporting.py           #   CSV / Excel / PDF exports
│   └── theme.py               #   CSS + session-state helpers (only ST-aware util)
├── components/                # Presentational widgets (KPI cards)
├── assets/                    # Reference stylesheet
├── data/  models/  exports/   # Runtime folders (git-ignored)
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE
```

### Why the `utils/` layer avoids Streamlit
All heavy logic lives in `utils/` as plain functions over pandas/NumPy/Plotly.
That keeps the computation **testable without a running Streamlit server** and
makes the pages thin, readable UI wrappers.

---

## 💬 A note on the "AI Data Chat"

The chat is a **deterministic intent engine**, not an LLM. It parses your
question, maps it to columns in your dataframe, and answers from the data
(summaries, rankings, averages, comparisons, correlations and charts). This is a
deliberate design choice so the app:

- needs **no API key** and works fully offline,
- **never uses outside knowledge**, and
- keeps your data on your own machine.

If you want free-text LLM-style answers, you can later wire `utils/chat.py` to an
LLM provider of your choice — the page UI will not need to change.

---

## 📜 License

MIT — see [LICENSE](LICENSE).
