# Credit Scoring Project

```
credit_scoring_project/
├── backend/
│   ├── app.py            ← Flask API
│   └── requirements.txt
└── frontend/
    └── index.html        ← Dashboard (open in browser)
```

## Quick Start

### Step 1 — Start the Backend
```bash
cd backend
pip install -r requirements.txt
python app.py
```
API runs at http://localhost:5000

### Step 2 — Open the Frontend
Open `frontend/index.html` directly in your browser (double-click it).

### Step 3 — Use the Dashboard
1. Click **Train Models** on the Overview tab
2. View metrics on the **Model Metrics** tab
3. Predict new applicants on the **Predict** tab

## API Endpoints
| Method | Endpoint       | Description              |
|--------|---------------|--------------------------|
| GET    | /             | Health check             |
| POST   | /api/train    | Train all 3 models       |
| GET    | /api/results  | All metrics + charts data|
| GET    | /api/models   | Model summary            |
| POST   | /api/predict  | Predict one applicant    |
