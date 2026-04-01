import streamlit as st
import pickle
import numpy as np
import pandas as pd
import time
import random
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
from model import predict

# -----------------------------
# LOAD MODEL & DATA
# -----------------------------
model = pickle.load(open("model.pkl", "rb"))
df = pd.read_csv("data/creditcard.csv")

st.title("Real-Time Fraud Detection System")

# -----------------------------
# MODEL EVALUATION
# -----------------------------
X = df[['Amount', 'Time']]
y = df['Class']

y_pred = model.predict(X)

accuracy = accuracy_score(y, y_pred)
conf_matrix = confusion_matrix(y, y_pred)

# -----------------------------
# DASHBOARD METRICS
# -----------------------------
st.subheader("Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Accuracy", f"{accuracy:.2f}")

with col2:
    st.metric("Fraud Rate", f"{df['Class'].mean():.4f}")

# -----------------------------
# CONFUSION MATRIX
# -----------------------------
st.subheader("Confusion Matrix")

fig_cm, ax_cm = plt.subplots()
sns.heatmap(conf_matrix, annot=True, fmt='d', ax=ax_cm)
st.pyplot(fig_cm)

# -----------------------------
# INPUT SECTION
# -----------------------------
st.subheader("Check Transaction")

amount = st.number_input("Transaction Amount", min_value=0.0)
time_input = st.number_input("Transaction Time", min_value=0.0)

if st.button("Check Fraud"):
    data = np.array([[amount, time_input]])
    result = predict(model, data)

    if result[0] == 1:
        st.error("⚠️ Fraud Detected!")
    else:
        st.success("✅ Normal Transaction")

# -----------------------------
# REAL-TIME SIMULATION
# -----------------------------
st.subheader("Live Simulation")

if st.button("Start Simulation"):
    for i in range(10):
        fake_amount = random.uniform(1, 5000)
        fake_time = random.uniform(0, 100000)

        data = np.array([[fake_amount, fake_time]])
        result = predict(model, data)

        if result[0] == 1:
            st.error(f"Fraud: ₹{fake_amount:.2f}")

            # Save fraud data
            new_data = pd.DataFrame([[fake_amount, fake_time]], columns=['Amount', 'Time'])
            new_data.to_csv("fraud_results.csv", mode='a', header=False, index=False)

        else:
            st.write(f"✅ Normal: ₹{fake_amount:.2f}")

        time.sleep(1)

# -----------------------------
# FRAUD TREND
# -----------------------------
st.subheader("Fraud Trend Over Time")

fig_trend, ax_trend = plt.subplots()
df.groupby('Time')['Class'].sum().plot(ax=ax_trend)
st.pyplot(fig_trend)

# -----------------------------
# HISTOGRAM
# -----------------------------
st.subheader("Transaction Distribution")

fig_hist, ax_hist = plt.subplots()
ax_hist.hist(df['Amount'], bins=50)
ax_hist.set_xlabel("Amount")
ax_hist.set_ylabel("Frequency")
st.pyplot(fig_hist)