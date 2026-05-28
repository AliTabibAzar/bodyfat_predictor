import streamlit as st
import pandas as pd
import pickle

with open('bodyfatpredictor.pkl', 'rb') as f:
    model = pickle.load(f)

if hasattr(model, 'feature_names_in_'):
    feature_order = list(model.feature_names_in_)
else:
    feature_order = ['Density', 'Abdomen', 'Chest', 'Hip', 'Weight']

st.set_page_config(page_title="Body Fat Predictor")
st.title("Body Fat Percentage Predictor")
st.markdown("Enter the 5 measurements below to estimate your body fat percentage.")

col1, col2, col3, col4, col5 = st.columns(5)
inputs = {}
for i, feature in enumerate(feature_order):
    with [col1, col2, col3, col4, col5][i]:
        inputs[feature] = st.number_input(feature, value=0.0, format="%.4f")

if st.button("Predict"):
    input_df = pd.DataFrame([inputs])[feature_order]
    prediction = model.predict(input_df)[0]
    st.success(f"Estimated Body Fat: **{prediction:.2f}%**")