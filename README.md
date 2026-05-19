# AI-Powered Smart Energy Intelligence & Sustainability Analytics Platform

A Flask-based enterprise AI analytics platform for electricity consumption
prediction, explainable AI (SHAP), forecasting, sustainability scoring,
and PDF report generation.

## Quick Start

```bash
pip install -r requirements.txt
python train_model.py        # generates dataset + model.pkl + analytics charts
python app.py                # starts the Flask web app at http://localhost:5000
```

## Stack
- Python, Flask
- pandas, numpy, scikit-learn, XGBoost
- SHAP for explainable AI
- matplotlib / seaborn
- ReportLab (PDF)
- HTML / CSS / JavaScript / Chart.js (frontend)

## Project Structure
```
AI_Energy_Intelligence_Platform/
├── app.py
├── train_model.py
├── dataset.ipynb
├── model.pkl                (created by train_model.py)
├── requirements.txt
├── README.md
├── reports/
├── static/
│   ├── style.css
│   ├── script.js
│   └── charts/              (model accuracy, R², error, SHAP graphs)
└── templates/
    └── index.html
```
