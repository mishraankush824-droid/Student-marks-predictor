# Student Marks Predictor

A machine learning project that predicts a student's final marks from study habits.

## Problem
Can we estimate final exam marks from study hours, attendance, sleep, previous marks and tuition?

## Data
`data/students.csv` has 1000 rows and 5 input columns. **This is synthetic practice data** created by `make_data.py`, not real student records. To use a real dataset (for example from Kaggle), replace the CSV with the same column names and run `train.py` again.

## Method
1. Split data 80% train / 20% test.
2. Train three models with scikit-learn: Linear Regression, Decision Tree, Random Forest.
3. Compare them using R2 score and Mean Absolute Error (MAE), and save the best one.

## Results (test set)
| Model | R2 | MAE (marks) |
|---|---|---|
| Linear Regression | 0.936 | 3.11 |
| Random Forest | 0.904 | 3.79 |
| Decision Tree | 0.844 | 4.96 |

Linear Regression won because the synthetic data was generated with a mostly linear rule. On real data a Random Forest may do better.

![Actual vs predicted](results.png)

## Run it
```
pip install -r requirements.txt
python make_data.py
python train.py
streamlit run app.py
```

## What I learned
- The full ML workflow: load data, split, train, evaluate, deploy a demo.
- Why comparing several models matters.

## Next steps
- Use a real Kaggle dataset.
- Try cross-validation and feature importance.
