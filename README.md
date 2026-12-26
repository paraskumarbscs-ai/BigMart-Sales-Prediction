# BigMart Sales Prediction Using Decision Tree and AdaBoost Regression

An end-to-end, production-style full-stack machine learning web application for retail sales forecasting across BigMart products and outlets. Built with a decoupled **Streamlit** analytics frontend, a **FastAPI** REST API backend, and a **Scikit-Learn** preprocessing + regression pipeline comparing **Decision Tree Regressor** and **AdaBoost Regressor**.

---

## Live Links & Repository

- **GitHub Repository:** https://github.com/paraskumarbscs-ai/BigMart-Sales-Prediction
- **Live Frontend (Streamlit Community Cloud):** https://bigmart-sales-prediction-paras.streamlit.app/
- **Live Backend API (FastAPI on Vercel):** https://bigmart-sales-api.vercel.app
- **Interactive API Docs (Swagger UI):** https://bigmart-sales-api.vercel.app/docs

---

## Key Features

- **Executive Analytics Dashboard:** Dataset KPIs (`8,523` records, average sales, average Item MRP, top outlet `OUT027`), sales distribution histogram, outlet-wise & category-wise performance, MRP vs. sales relationships, and dynamically computed business insights.
- **Real-Time Sales Prediction:** Validated item & outlet form supporting quick scenario presets, side-by-side predictions from Decision Tree and AdaBoost models, and plain-language forecast explanations.
- **Model Comparison & Diagnostics:** Side-by-side comparison of **MAE**, **MSE**, **RMSE**, and **R² Score**, tuned hyperparameters, actual-vs-predicted parity scatter plots, and residual error diagnostics.
- **Interactive Data Explorer:** Schema inspection, missing-value breakdown (`Item_Weight`, `Outlet_Size`), duplicate check, multi-dimensional interactive filtering, live distribution histograms, and optional labeled CSV upload/retrain workflow.
- **Bulk CSV Prediction:** Upload multi-row CSV files (up to 10,000 rows), validate schema automatically, generate predictions with both models, preview results, and download an enriched output CSV.
- **Feature Importance Analysis:** Grouped original-feature and encoded-feature importance charts for both models, clearly distinguishing predictive contribution from causal claims.
- **Prediction History:** Session + SQLite-backed prediction audit log with trajectory charts, CSV export, and one-click clear history.
- **Live API Health Status:** Real-time FastAPI connectivity indicator and configurable `BACKEND_URL` in the Streamlit sidebar.

---

## Architecture

```text
┌───────────────────────────┐     HTTP / JSON      ┌──────────────────────────────┐
│   Streamlit Frontend      │ ───────────────────▶ │   FastAPI REST Backend       │
│   (Plotly + Custom CSS)   │ ◀─────────────────── │   (Pydantic + CORS + Docs)   │
└───────────────────────────┘                      └──────────────┬───────────────┘
                                                                  │
                                                                  ▼
                                                   ┌──────────────────────────────┐
                                                   │   ML Prediction Engine       │
                                                   │   Joblib Pipeline + Models   │
                                                   │   (DecisionTree & AdaBoost)  │
                                                   └──────────────────────────────┘
```

The Streamlit frontend **never** imports backend ML modules directly; every dashboard chart, dataset query, single forecast, bulk CSV job, and history entry flows over REST HTTP calls to FastAPI.

---

## Technology Stack

- **Frontend:** Python 3.12, Streamlit, Plotly, Pandas, Requests, Custom Dark Navy/Teal CSS
- **Backend:** FastAPI, Uvicorn, Pydantic v2, Python-Multipart, SQLite (Prediction History)
- **Machine Learning:** Scikit-Learn (`DecisionTreeRegressor`, `AdaBoostRegressor`, `ColumnTransformer`, `Pipeline`, `GridSearchCV`), Pandas, NumPy, Joblib
- **Testing:** Pytest, FastAPI `TestClient`, Streamlit `AppTest`

---

## Project Structure

```text
BigMart-Sales-Prediction/
├── frontend/
│   ├── .streamlit/config.toml        # Dark navy theme configuration
│   ├── assets/styles.css             # Custom responsive UI styling
│   ├── components/ui.py              # Reusable KPI cards, Plotly theme, sidebar status
│   ├── services/api_client.py        # Configurable HTTP client for FastAPI
│   ├── pages/
│   │   ├── 1_dashboard.py
│   │   ├── 2_sales_prediction.py
│   │   ├── 3_model_comparison.py
│   │   ├── 4_data_explorer.py
│   │   ├── 5_bulk_prediction.py
│   │   ├── 6_feature_importance.py
│   │   ├── 7_prediction_history.py
│   │   └── 8_about_project.py
│   ├── app.py                        # Streamlit navigation entrypoint
│   └── requirements.txt
│
├── backend/
│   ├── app/
│   │   ├── core/config.py            # Environment-based settings
│   │   ├── routes/prediction.py      # REST API endpoints
│   │   ├── schemas/prediction.py     # Pydantic input/output validation
│   │   ├── services/analytics.py     # EDA, dashboard metrics, dynamic insights
│   │   ├── services/history.py       # SQLite prediction history persistence
│   │   └── main.py                   # FastAPI app & CORS setup
│   ├── ml/
│   │   ├── preprocessing.py          # BigMartFeatureEngineer + ColumnTransformer
│   │   ├── train.py                  # Cross-validated training & Joblib export
│   │   ├── evaluate.py               # Regression metrics & residual diagnostics
│   │   ├── predict.py                # Inference engine loading saved artifacts
│   │   └── models/                   # Persisted .joblib artifacts & evaluation_report.json
│   ├── data/
│   │   ├── Train.csv                 # Labeled BigMart training dataset (8,523 rows)
│   │   └── Test.csv                  # Unlabeled BigMart test dataset (5,681 rows)
│   ├── tests/test_api.py             # Pytest suite for backend endpoints & ML pipeline
│   └── requirements.txt
│
├── .env.example
├── .gitignore
├── .python-version
├── render.yaml
└── README.md
```

---

## Dataset & Preprocessing

- **Source Dataset:** BigMart Sales Data (`brijbhushannanda1979/bigmart-sales-data` on Kaggle) — `Train.csv` (`8,523` rows × `12` columns) with target `Item_Outlet_Sales`, and `Test.csv` (`5,681` rows × `11` columns, unlabeled, used only for inference demos—never supervised training).
- **Reference Workflow:** Informed by [hiralmshah/bigmart-sales-prediction](https://www.kaggle.com/code/hiralmshah/bigmart-sales-prediction) with leakage-free engineering inside `BigMartFeatureEngineer`:
  1. Normalize `Item_Fat_Content` variants (`LF`, `low fat` → `Low Fat`; `reg` → `Regular`).
  2. Derive `Item_Category` (`Food`, `Drinks`, `Non-Consumable`) from `Item_Identifier` prefix with `Item_Type` fallback when `Item_Identifier` is omitted; assign `Non-Edible` fat content to `Non-Consumable` items.
  3. Impute missing `Item_Weight` (`1,463` missing in raw `Train.csv`) using training-set medians per `Item_Identifier` → `Item_Type` → global median.
  4. Replace zero `Item_Visibility` values with positive means learned strictly from the training split.
  5. Impute missing `Outlet_Size` (`2,410` missing in raw `Train.csv`) using training-set mode per `Outlet_Type`.
  6. Compute `Outlet_Years` (`2013 - Outlet_Establishment_Year`).
  7. Scale numerical features (`StandardScaler`) and one-hot encode categorical features (`OneHotEncoder(handle_unknown="ignore")`) into `46` model features.

---

## Model Evaluation Results (Actual Validation Split: 20% = 1,705 rows)

| Model | Validation MAE | Validation MSE | Validation RMSE | Validation R² | Best Tuned Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Decision Tree Regressor** | `719.40` | `1,052,302.00` | `1,025.82` | `0.6128` | `max_depth=6`, `min_samples_leaf=50`, `min_samples_split=10` |
| **AdaBoost Regressor** | `717.70` | `1,043,623.15` | `1,021.58` | `0.6160` | `base_depth=5`, `min_samples_leaf=20`, `n_estimators=40`, `learning_rate=0.03`, `loss='linear'` |

**Result:** **AdaBoost Regressor** outperforms the standalone Decision Tree Regressor on every validation metric (lower MAE, MSE, and RMSE; higher R²).

---

## Local Setup & Running on Windows (PowerShell)

### 1. Clone and Create a Virtual Environment

```powershell
git clone https://github.com/paraskumarbscs-ai/BigMart-Sales-Prediction.git
cd BigMart-Sales-Prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
pip install -r backend\requirements.txt
pip install -r frontend\requirements.txt
```

### 3. (Optional) Retrain ML Models

Pre-trained `.joblib` models are already included in `backend/ml/models/`. To retrain from scratch:

```powershell
cd backend
python -m ml.train
cd ..
```

### 4. Start the FastAPI Backend (Terminal 1)

```powershell
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Verify Swagger API docs at `http://127.0.0.1:8000/docs`.

### 5. Start the Streamlit Frontend (Terminal 2)

```powershell
$env:BACKEND_URL="http://127.0.0.1:8000"
streamlit run frontend\app.py --server.port 8501
```

Open `http://localhost:8501` in your browser.

---

## API Endpoints Summary

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, loaded models, and dataset row count |
| `GET` | `/api/dashboard` | KPIs, distributions, category/outlet analytics, insights |
| `GET` | `/api/model-metrics` | Validation/train MAE, MSE, RMSE, R², and residual diagnostics |
| `GET` | `/api/feature-importance` | Grouped and encoded feature importances for both models |
| `POST` | `/api/predict` | Single item-outlet prediction with validation and explanation |
| `POST` | `/api/predict/bulk` | Batch CSV upload prediction returning JSON predictions |
| `GET` | `/api/dataset/summary` | Dataset shape, schema, missing values, and numeric stats |
| `GET` | `/api/dataset/records` | Filtered dataset rows and dynamic chart distributions |
| `GET` | `/api/dataset/sample-bulk-csv` | Sample unlabeled rows from `Test.csv` for bulk demo |
| `POST` | `/api/dataset/upload-and-train` | Upload labeled training CSV and retrain both models |
| `GET` | `/api/history` | List recorded predictions |
| `DELETE` | `/api/history` | Clear stored prediction history |

---

## Running Tests

```powershell
cd backend
pytest tests -v
```

---

## Cloud Deployment

- **Backend (FastAPI on Vercel Hobby Free Tier):** Root Directory `backend`, Python `3.12` (`backend/.python-version`), environment variables `APP_ENV=production`, `CORS_ORIGINS=*`, `DATASET_PATH=data/Train.csv`, `MODEL_DIR=ml/models`. Live URL: `https://bigmart-sales-api.vercel.app`. *(Also includes `render.yaml` if deploying on Render.)*
- **Frontend (Streamlit Community Cloud):** Repository `paraskumarbscs-ai/BigMart-Sales-Prediction`, branch `main`, entrypoint `frontend/app.py`, Python `3.12`, Secret `BACKEND_URL = "https://bigmart-sales-api.vercel.app"`. Live URL: `https://bigmart-sales-prediction-paras.streamlit.app/`.
- **Note on Free-Tier Ephemeral Storage:** Vercel serverless `/tmp` storage for prediction history resets across cold starts; the Streamlit UI also tracks predictions inside the active user session.

---

## Screenshots

*(Live deployed views verified across Dashboard, Sales Prediction, Model Comparison, Data Explorer, Bulk Prediction, Feature Importance, Prediction History, and About Project.)*
