import os
import pickle
import pandas as pd

# Load the model
model_path = "phone_sales_data.sav"
if not os.path.exists(model_path):
    raise FileNotFoundError("Model file not found!")

with open(model_path, "rb") as f:
    model = pickle.load(f)
print("✅ Model loaded.")

# Predict a new phone
new_phone = pd.DataFrame([{
    'Screen Size (inches)': 6.2,
    'RAM (GB)': 4,
    'Storage (GB)': 64,
    'Battery Capacity (mAh)': 4000,
    'Camera Quality (MP)': 48
}])

predicted_price = model.predict(new_phone)[0]
print("💰 Predicted Price:", predicted_price)
## ✅ Part 3: Streamlit app (app.py) – CORRECTED ✅
##This version fixes the st.set_page_config error and loads the model properly.

##python
##Copy_code
# app.py

import streamlit as st
import pandas as pd
import pickle
import os

# ✅ MUST BE THE FIRST STREAMLIT COMMAND
st.set_page_config(page_title="Phone Price Predictor", page_icon="📱", layout="centered")

# Title
st.title("📱 Phone Price Prediction App")
st.write("Enter phone specifications to predict the price.")

# Load model
@st.cache_resource
def load_model():
    sav_file = "phone_sales_data.sav"
    pkl_file = "phone_sales_data.pkl"
    if os.path.exists(sav_file):
        with open(sav_file, "rb") as f:
            return pickle.load(f)
    elif os.path.exists(pkl_file):
        with open(pkl_file, "rb") as f:
            return pickle.load(f)
    else:
        return None

model = load_model()

if model is None:
    st.error("❌ Model not found. Please ensure 'phone_sales_data.sav' or .pkl is in the app directory.")
    st.stop()

# Input form
screen_size = st.text_input("Screen Size (inches)", "6.2")
ram = st.text_input("RAM (GB)", "4")
storage = st.text_input("Storage (GB)", "64")
battery = st.text_input("Battery Capacity (mAh)", "4000")
camera = st.text_input("Camera Quality (MP)", "48")

if st.button("🔮 Predict Price"):
    try:
        input_data = pd.DataFrame([{
            'Screen Size (inches)': float(screen_size),
            'RAM (GB)': int(ram),
            'Storage (GB)': int(storage),
            'Battery Capacity (mAh)': int(battery),
            'Camera Quality (MP)': int(camera)
        }])
        price = model.predict(input_data)[0]
        st.success(f"💰 Predicted Price: **${price:.2f}**")
    except Exception as e:
        st.error(f"⚠️ Error: {e}")
