"""
Trains regression models for electricity consumption prediction.
Generates synthetic dataset (~15,000 rows), trains 6 models, picks best,
saves model.pkl and pre-renders analytics charts in static/charts/.
"""
import os
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
np.random.seed(42)

BASE = os.path.dirname(os.path.abspath(__file__))
CHARTS = os.path.join(BASE, "static", "charts")
os.makedirs(CHARTS, exist_ok=True)

DAYS = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
PRICE_PER_UNIT = 8.0


# ---------------------------------------------------------------- dataset
def build_dataset(n=15000):
    temperature   = np.random.uniform(18, 42, n)
    humidity      = np.random.uniform(35, 85, n)
    devices       = np.random.randint(1, 13, n)
    occupancy     = np.random.randint(1, 16, n)
    ac_hours      = np.random.uniform(0, 12, n)
    day_idx       = np.random.randint(0, 7, n)
    day_names     = np.array(DAYS)[day_idx]

    weekend_boost = np.where(day_idx >= 5, 1.15, 1.0)
    base = (
        0.35 * (temperature - 18)
        + 0.05 * (humidity - 35)
        + 0.55 * devices
        + 0.45 * occupancy
        + 0.95 * ac_hours
    )
    noise = np.random.normal(0, 1.2, n)
    power = (base * weekend_boost) + noise + 6
    power = np.clip(power, 8, 40)

    df = pd.DataFrame({
        "Temperature": temperature.round(2),
        "Humidity": humidity.round(2),
        "DevicesUsed": devices,
        "Occupancy": occupancy,
        "ACUsageHours": ac_hours.round(2),
        "DayName": day_names,
        "PowerConsumption": power.round(2),
    })
    return df


# ---------------------------------------------------------------- training
def train(df):
    le = LabelEncoder().fit(DAYS)
    X = df.drop(columns=["PowerConsumption"]).copy()
    X["DayName"] = le.transform(X["DayName"])
    y = df["PowerConsumption"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression":      LinearRegression(),
        "Decision Tree":          DecisionTreeRegressor(random_state=42, max_depth=12),
        "Random Forest":          RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1),
        "Gradient Boosting":      GradientBoostingRegressor(random_state=42),
        "XGBoost":                XGBRegressor(n_estimators=250, learning_rate=0.08,
                                               max_depth=6, random_state=42,
                                               verbosity=0, n_jobs=-1),
        "Extra Trees":            ExtraTreesRegressor(n_estimators=150, random_state=42, n_jobs=-1),
    }

    results, trained = {}, {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        mae  = mean_absolute_error(y_te, pred)
        mse  = mean_squared_error(y_te, pred)
        rmse = float(np.sqrt(mse))
        r2   = r2_score(y_te, pred)
        results[name] = {"R2": r2, "MAE": mae, "MSE": mse, "RMSE": rmse}
        trained[name] = m
        print(f"{name:20s}  R2={r2:.4f}  MAE={mae:.3f}  RMSE={rmse:.3f}")

    best_name = max(results, key=lambda k: results[k]["R2"])
    return trained, results, best_name, le, X.columns.tolist(), (X_te, y_te)


# ---------------------------------------------------------------- charts
NEON = "#00e5ff"
PINK = "#ff3df0"
PURPLE = "#7c4dff"
BG = "#0b1020"

def _style():
    plt.rcParams.update({
        "axes.facecolor": BG, "figure.facecolor": BG,
        "savefig.facecolor": BG, "axes.edgecolor": "#2a3358",
        "axes.labelcolor": "#cfd6ff", "xtick.color": "#cfd6ff",
        "ytick.color": "#cfd6ff", "text.color": "#e6ecff",
        "axes.titleweight": "bold", "axes.titlesize": 13,
        "font.size": 10,
    })

def render_charts(results, best_name):
    _style()
    names = list(results.keys())
    r2s   = [results[n]["R2"]  for n in names]
    maes  = [results[n]["MAE"] for n in names]
    rmses = [results[n]["RMSE"] for n in names]

    # Accuracy chart
    fig, ax = plt.subplots(figsize=(9, 4.6))
    colors = [NEON if n == best_name else PURPLE for n in names]
    bars = ax.bar(names, [r * 100 for r in r2s], color=colors, edgecolor="white", linewidth=0.6)
    for b, v in zip(bars, r2s):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6,
                f"{v*100:.2f}%", ha="center", color="white", fontsize=9, fontweight="bold")
    ax.set_title(f"Model Accuracy (R² × 100)  —  BEST MODEL: {best_name}")
    ax.set_ylim(0, 105); ax.set_ylabel("Accuracy %")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout(); plt.savefig(os.path.join(CHARTS, "accuracy.png"), dpi=120); plt.close()

    # R² line
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(names, r2s, color=NEON, marker="o", linewidth=2.4, markersize=8)
    ax.fill_between(range(len(names)), r2s, color=NEON, alpha=0.18)
    for i, v in enumerate(r2s):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", color="white", fontsize=9, fontweight="bold")
    ax.set_title("R² Score by Model"); ax.set_ylabel("R²"); ax.set_ylim(min(r2s) - 0.02, 1.0)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout(); plt.savefig(os.path.join(CHARTS, "r2.png"), dpi=120); plt.close()

    # Error metrics
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(names)); w = 0.36
    b1 = ax.bar(x - w/2, maes,  w, color=NEON,  label="MAE",  edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x + w/2, rmses, w, color=PINK,  label="RMSE", edgecolor="white", linewidth=0.5)
    for bars, vals in [(b1, maes), (b2, rmses)]:
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.05,
                    f"{v:.2f}", ha="center", color="white", fontsize=8, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_title("Error Metrics — Lower is Better"); ax.legend(facecolor=BG, edgecolor="#2a3358", labelcolor="white")
    plt.tight_layout(); plt.savefig(os.path.join(CHARTS, "errors.png"), dpi=120); plt.close()


def render_shap_charts(model, X_sample, feature_names):
    """Generate SHAP summary + feature-importance + waterfall plots."""
    import shap
    _style()
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
    except Exception:
        explainer = shap.Explainer(model.predict, X_sample)
        shap_values = explainer(X_sample).values

    # summary
    plt.figure(figsize=(8, 4.6))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
    fig = plt.gcf(); fig.set_facecolor(BG)
    for ax in fig.axes:
        ax.set_facecolor(BG)
        for t in ax.get_xticklabels() + ax.get_yticklabels(): t.set_color("white")
    plt.tight_layout(); plt.savefig(os.path.join(CHARTS, "shap_summary.png"), dpi=120,
                                    facecolor=BG); plt.close()

    # feature importance bar
    importance = np.abs(shap_values).mean(axis=0)
    order = np.argsort(importance)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.barh(np.array(feature_names)[order][::-1], importance[order][::-1],
            color=NEON, edgecolor="white", linewidth=0.6)
    for i, v in enumerate(importance[order][::-1]):
        ax.text(v + max(importance) * 0.01, i, f"{v:.2f}",
                color="white", va="center", fontsize=9, fontweight="bold")
    ax.set_title("Mean |SHAP value| — Feature Importance")
    plt.tight_layout(); plt.savefig(os.path.join(CHARTS, "shap_importance.png"), dpi=120); plt.close()

    # waterfall for one row
    try:
        ev = explainer.expected_value
        if hasattr(ev, "__len__"): ev = float(ev[0])
        sv = shap_values[0] if shap_values.ndim == 2 else shap_values[0].values
        exp = shap.Explanation(values=sv, base_values=ev,
                               data=X_sample.iloc[0].values, feature_names=feature_names)
        plt.figure(figsize=(8, 4.6))
        shap.plots.waterfall(exp, show=False, max_display=8)
        fig = plt.gcf(); fig.set_facecolor(BG)
        for ax in fig.axes:
            ax.set_facecolor(BG)
            for t in ax.get_xticklabels() + ax.get_yticklabels(): t.set_color("white")
        plt.tight_layout(); plt.savefig(os.path.join(CHARTS, "shap_waterfall.png"),
                                        dpi=120, facecolor=BG); plt.close()
    except Exception as e:
        print("waterfall skipped:", e)


# ---------------------------------------------------------------- main
def main():
    print("Building dataset ...")
    df = build_dataset(15000)
    df.to_csv(os.path.join(BASE, "energy_dataset.csv"), index=False)
    print("Dataset shape:", df.shape)

    print("Training models ...")
    trained, results, best_name, le, feat_cols, (X_te, y_te) = train(df)
    print("BEST MODEL:", best_name)

    print("Rendering analytics charts ...")
    render_charts(results, best_name)

    print("Rendering SHAP charts ...")
    sample = X_te.sample(min(400, len(X_te)), random_state=1).reset_index(drop=True)
    try:
        render_shap_charts(trained[best_name], sample, feat_cols)
    except Exception as e:
        print("SHAP chart generation failed (continuing):", e)

    bundle = {
        "model": trained[best_name],
        "label_encoder": le,
        "feature_columns": feat_cols,
        "best_model_name": best_name,
        "results": results,
        "price_per_unit": PRICE_PER_UNIT,
        "feature_means": df.drop(columns=["PowerConsumption","DayName"]).mean().to_dict(),
        "day_avg": df.groupby("DayName")["PowerConsumption"].mean().reindex(DAYS).to_dict(),
    }
    with open(os.path.join(BASE, "model.pkl"), "wb") as f:
        pickle.dump(bundle, f)

    with open(os.path.join(BASE, "static", "charts", "results.json"), "w") as f:
        json.dump({"results": results, "best": best_name,
                   "day_avg": bundle["day_avg"]}, f, indent=2)

    print("Saved model.pkl and analytics. Done.")


if __name__ == "__main__":
    main()
