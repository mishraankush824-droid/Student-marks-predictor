"""Creates data/students.csv (synthetic practice data).
To use a real dataset (e.g. from Kaggle), skip this file and put your CSV in data/students.csv
with the same column names, or edit FEATURES/TARGET in train.py."""
import numpy as np, pandas as pd, os
rng = np.random.default_rng(42)
n = 1000
study = rng.uniform(0, 10, n).round(1)
attend = rng.uniform(40, 100, n).round(0)
sleep = rng.uniform(4, 9, n).round(1)
prev = rng.uniform(30, 95, n).round(0)
tuition = rng.integers(0, 2, n)
marks = (4*study + 0.25*attend + 1.5*sleep + 0.35*prev + 4*tuition - 8 + rng.normal(0, 4, n)).clip(0, 100).round(1)
os.makedirs("data", exist_ok=True)
pd.DataFrame({"study_hours": study, "attendance": attend, "sleep_hours": sleep,
              "previous_marks": prev, "tuition": tuition, "final_marks": marks}).to_csv("data/students.csv", index=False)
print("Saved data/students.csv")
