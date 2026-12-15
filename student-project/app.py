import streamlit as st, joblib, pandas as pd
st.title("Student Marks Predictor")
st.write("Enter details to get a predicted final mark.")
bundle = joblib.load("model.joblib")
study = st.slider("Study hours per day", 0.0, 10.0, 4.0, 0.5)
attend = st.slider("Attendance (%)", 40, 100, 75)
sleep = st.slider("Sleep hours", 4.0, 9.0, 7.0, 0.5)
prev = st.slider("Previous exam marks", 30, 95, 60)
tuition = st.checkbox("Takes tuition")
if st.button("Predict"):
    row = pd.DataFrame([[study, attend, sleep, prev, int(tuition)]], columns=bundle["features"])
    st.success(f"Predicted marks: {bundle['model'].predict(row)[0]:.1f} / 100")
    st.caption(f"Model used: {bundle['name']}")
