"""Trains models, prints metrics, saves charts and the best model."""
import pandas as pd, numpy as np, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

FEATURES = ["study_hours_per_day","attendance_percent","previous_exam_score",
            "sleep_hours","assignment_score","tutoring","extracurricular"]

def get_importance(model, X, y):
    from sklearn.inspection import permutation_importance
    r = permutation_importance(model, X, y, n_repeats=10, random_state=42)
    return pd.Series(r.importances_mean, index=FEATURES)

def train():
    df = pd.read_csv("student_performance.csv")
    X, y = df[FEATURES], df["final_score"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {"Linear Regression": LinearRegression(),
              "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42)}
    results = {}
    for name, m in models.items():
        m.fit(Xtr, ytr); p = m.predict(Xte)
        results[name] = {"R2": r2_score(yte, p), "MAE": mean_absolute_error(yte, p),
                         "RMSE": np.sqrt(mean_squared_error(yte, p))}
    best = max(results, key=lambda k: results[k]["R2"])
    joblib.dump(models[best], "model.pkl")
    return df, models, results, best, Xte, yte

if __name__ == "__main__":
    df, models, results, best, Xte, yte = train()
    print(pd.DataFrame(results).T.round(3)); print("Best:", best)
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7,5)); sns.heatmap(df.drop(columns="result").corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation Heatmap"); plt.tight_layout(); plt.savefig("chart_corr.png", dpi=130); plt.close()
    pred = models[best].predict(Xte)
    plt.figure(figsize=(6,5)); plt.scatter(yte, pred, alpha=.6); plt.plot([0,100],[0,100],"r--")
    plt.xlabel("Actual score"); plt.ylabel("Predicted score"); plt.title(f"Actual vs Predicted ({best})")
    plt.tight_layout(); plt.savefig("chart_pred.png", dpi=130); plt.close()
    imp = get_importance(models[best], Xte, yte).sort_values()
    plt.figure(figsize=(7,4)); imp.plot.barh(color="teal"); plt.title("Feature Importance (permutation)")
    plt.tight_layout(); plt.savefig("chart_imp.png", dpi=130); plt.close()
