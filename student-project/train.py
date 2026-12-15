import pandas as pd, joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("data/students.csv")
TARGET = "final_marks"
FEATURES = [c for c in df.columns if c != TARGET]
df = df.dropna()
X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df[TARGET], test_size=0.2, random_state=42)

models = {"Linear Regression": LinearRegression(),
          "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
          "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42)}
results, best_name, best_r2 = [], None, -9
for name, m in models.items():
    m.fit(X_train, y_train)
    p = m.predict(X_test)
    r2, mae = r2_score(y_test, p), mean_absolute_error(y_test, p)
    results.append((name, r2, mae)); print(f"{name:18s} R2={r2:.3f}  MAE={mae:.2f}")
    if r2 > best_r2: best_name, best_r2 = name, r2

best = models[best_name]
joblib.dump({"model": best, "features": FEATURES, "name": best_name}, "model.joblib")
print("Best model:", best_name)

fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(y_test, best.predict(X_test), s=12, alpha=.6)
ax.plot([0, 100], [0, 100], "r--"); ax.set_xlabel("Actual marks"); ax.set_ylabel("Predicted marks")
ax.set_title(f"{best_name}: actual vs predicted"); fig.tight_layout(); fig.savefig("results.png", dpi=120)
