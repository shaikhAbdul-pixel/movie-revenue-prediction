import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
import matplotlib.pyplot as plt

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Movie Revenue Prediction",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Movie Revenue Prediction App")
st.write("Enter movie details to predict revenue")

# ================= LOAD MODEL =================
MODEL_PATH = "movie_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("❌ movie_model.pkl file not found")
    st.stop()

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

# ================= INPUTS =================
st.sidebar.header("🎥 Movie Inputs")

budget = st.sidebar.number_input("Budget (Million $)", min_value=1.0, value=50.0)
runtime = st.sidebar.number_input("Runtime (minutes)", min_value=50.0, value=120.0)
popularity = st.sidebar.number_input("Popularity Score", min_value=1.0, value=60.0)

# Rating sirf UI ke liye (model me use nahi)
rating = st.sidebar.slider("Average Rating (UI only)", 1.0, 10.0, 7.5)

# ================= PREDICTION =================
if st.sidebar.button("🚀 Predict Revenue"):

    # ⚠️ MODEL KO SIRF 3 FEATURES
    features = np.array([[budget, runtime, popularity]])
    prediction = model.predict(features)[0]

    st.success(f"💰 Predicted Revenue: **${prediction:.2f} Million**")

    # ================= TABLE =================
    st.subheader("📊 Input Summary")
    df = pd.DataFrame({
        "Feature": ["Budget", "Runtime", "Popularity", "Rating (UI)"],
        "Value": [budget, runtime, popularity, rating]
    })
    st.table(df)

    # ================= GRAPH =================
    st.subheader("📈 Revenue Visualization")

    fig, ax = plt.subplots()
    ax.bar(["Predicted Revenue"], [prediction])
    ax.set_ylabel("Revenue (Million $)")
    ax.set_title("Movie Revenue Prediction")

    st.pyplot(fig)

# ================= FOOTER =================
st.divider()
st.caption("🎓 College ML Project | Movie Revenue Prediction using Streamlit")
