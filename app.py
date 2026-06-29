import streamlit as st
import pandas as pd
import pickle
import numpy as np

# --- Page Config ---
st.set_page_config(page_title="Abalone Predictor 🐚", layout="wide")

# --- Custom CSS ---
st.markdown("""
<style>
.main {
    background-color: #f4f6f9;
}
h1 {
    color: #2c3e50;
    text-align: center;
}
.stButton>button {
    background: linear-gradient(90deg, #4CAF50, #2ecc71);
    color: white;
    border-radius: 12px;
    height: 50px;
    width: 100%;
    font-size: 18px;
}
.card {
    padding: 15px;
    border-radius: 10px;
    background-color: white;
    box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

# --- Title ---
st.title("🐚 Abalone Age Prediction Dashboard")

# --- Load dataset ---
try:
    df = pd.read_csv('abalone.csv')
except Exception as e:
    st.error(f"Error loading dataset: {e}")
    st.stop()

# --- Load model ---
try:
    with open('abalone_model.pkl', 'rb') as f:
        model = pickle.load(f)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

desc = df.describe()

# --- Function ---
def get_stats(feature):
    return (
        float(desc.loc['min', feature]),
        float(desc.loc['max', feature]),
        float(desc.loc['mean', feature])
    )

# --- Features ---
features = [
    'Length', 'Diameter', 'Height',
    'Whole weight', 'Shucked weight',
    'Viscera weight', 'Shell weight'
]

st.markdown("### 📥 Enter Measurements")

inputs = {}

# --- Layout in 2 columns ---
col1, col2 = st.columns(2)

for i, feature in enumerate(features):
    min_v, max_v, mean_v = get_stats(feature)

    col = col1 if i % 2 == 0 else col2

    with col:
        st.markdown(f"""
        <div class="card">
        <b>{feature}</b><br>
        <small>Min: {min_v:.3f} | Max: {max_v:.3f}</small>
        </div>
        """, unsafe_allow_html=True)

        value = st.slider(
            f"{feature}",
            min_value=min_v,
            max_value=max_v,
            value=mean_v
        )

        inputs[feature] = value

# --- Predict ---
st.markdown("---")

if st.button("🔍 Predict Rings"):

    try:
        input_data = np.array([[ 
            inputs['Length'],
            inputs['Diameter'],
            inputs['Height'],
            inputs['Whole weight'],
            inputs['Shucked weight'],
            inputs['Viscera weight'],
            inputs['Shell weight']
        ]])

        prediction = model.predict(input_data)[0]

        st.markdown("### 📊 Prediction Result")

        # --- Stylish result ---
        if prediction < 10:
            st.success(f"🟢 Young Abalone\n\nPredicted Rings: {prediction:.2f}")
        elif prediction < 20:
            st.warning(f"🟡 Medium Age Abalone\n\nPredicted Rings: {prediction:.2f}")
        else:
            st.error(f"🔴 Old Abalone\n\nPredicted Rings: {prediction:.2f}")

        # --- Progress bar ---
        normalized = min(prediction / 30, 1.0)
        st.progress(int(normalized * 100))

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# --- Sidebar ---
st.sidebar.title("📊 Dataset Insights")
st.sidebar.dataframe(desc.loc[['min', 'max', 'mean']])