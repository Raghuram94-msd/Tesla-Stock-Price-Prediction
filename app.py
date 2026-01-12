import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

# --------------------------------------------------
# App Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Stock Price Prediction (RNN vs LSTM)",
    layout="centered"
)

st.title("📈 Stock Price Prediction")
st.write(
    "Predict the **next day's Adjusted Close price** using either "
    "**SimpleRNN** or **LSTM**, after **any selected 60-day window**."
)

WINDOW_SIZE = 60

# --------------------------------------------------
# Model Selection
# --------------------------------------------------
st.subheader("🧠 Select Model")

model_choice = st.radio(
    "Choose a model:",
    ("LSTM", "SimpleRNN")
)

# --------------------------------------------------
# Load Models & Scaler
# --------------------------------------------------
@st.cache_resource
def load_assets():
    lstm_model = load_model("lstm_stock_model.keras")
    rnn_model = load_model("simple_rnn_stock_model.keras")
    scaler = joblib.load("minmax_scaler.save")
    return lstm_model, rnn_model, scaler

lstm_model, rnn_model, scaler = load_assets()
model = lstm_model if model_choice == "LSTM" else rnn_model

# --------------------------------------------------
# File Upload
# --------------------------------------------------
st.subheader("📂 Upload Stock Data")

uploaded_file = st.file_uploader(
    "Upload CSV file with an 'Adj Close' column",
    type=["csv"]
)

# --------------------------------------------------
# Prediction Logic
# --------------------------------------------------
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    if "Adj Close" not in df.columns:
        st.error("❌ CSV must contain an 'Adj Close' column.")
    else:
        prices = df["Adj Close"].values.reshape(-1, 1)

        if len(prices) < WINDOW_SIZE + 1:
            st.error(f"❌ Dataset must contain at least {WINDOW_SIZE + 1} rows.")
        else:
            # --------------------------------------------------
            # Slider: Choose 60-day window position
            # --------------------------------------------------
            max_start = len(prices) - WINDOW_SIZE - 1

            start_day = st.slider(
                "📆 Select start index of 60-day window",
                min_value=0,
                max_value=max_start,
                value=max_start
            )

            end_day = start_day + WINDOW_SIZE
            predicted_day = end_day

            # --------------------------------------------------
            # Prepare Selected Window
            # --------------------------------------------------
            selected_window = prices[start_day:end_day]

            scaled_window = scaler.transform(selected_window)
            X_input = scaled_window.reshape(1, WINDOW_SIZE, 1)

            # --------------------------------------------------
            # Prediction
            # --------------------------------------------------
            scaled_prediction = model.predict(X_input)
            prediction = scaler.inverse_transform(scaled_prediction)

            # --------------------------------------------------
            # Display Prediction
            # --------------------------------------------------
            st.success(
                f"📌 **{model_choice} Prediction for day index {predicted_day}:** "
                f"${prediction[0][0]:.2f}"
            )

            # --------------------------------------------------
            # Visualization
            # --------------------------------------------------
            st.subheader("📊 Prediction Visualization")

            fig, ax = plt.subplots(figsize=(10, 4))

            ax.plot(prices, label="Full Price Series", alpha=0.5)
            ax.plot(
                range(start_day, end_day),
                selected_window,
                linewidth=2,
                label="Selected 60-Day Window"
            )
            ax.scatter(
                predicted_day,
                prediction[0][0],
                color="red",
                zorder=5,
                label="Predicted Day"
            )

            ax.set_xlabel("Time Index")
            ax.set_ylabel("Price ($)")
            ax.legend()
            st.pyplot(fig)

            st.info(
                "ℹ️ The model always predicts **one day ahead** of the selected "
                "60-day input window."
            )

# --------------------------------------------------
# Footer
# --------------------------------------------------
st.markdown("---")
st.markdown(
    f"🔍 **Model:** {model_choice} | "
    "📐 **Scaling:** MinMaxScaler | "
    "⏱ **Window Size:** 60 days"
)


