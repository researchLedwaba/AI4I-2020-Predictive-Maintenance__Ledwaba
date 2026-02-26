import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
from pathlib import Path

# ==========================================
# 0. PATH CONFIGURATION (Fixes ModuleNotFoundError)
# ==========================================
# Get the absolute path to the project root (up one level from 'UI')
current_dir = Path(__file__).parent
project_root = current_dir.parent

# Add 'Models' directory to sys.path so Joblib can find your classes
models_path = str(project_root / "Models")
if models_path not in sys.path:
    sys.path.append(models_path)

# Now we can safely import your custom logic
try:
    from Data_Loader import DataLoader
    from Feature_Engineer import FeatureEngineer
    from Failure_Classifier import FailureClassifier
except ImportError as e:
    st.error(f"Could not find model classes in {models_path}. Error: {e}")
    st.stop()

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Industrial AI - Live Diagnostic", layout="wide")

st.title("🛠️ AI4I 2020 Predictive Maintenance Dashboard")
st.markdown("### Real-time Sensor Simulation & Risk Assessment")

# ==========================================
# 2. ASSET LOADING
# ==========================================
@st.cache_resource
def load_assets():
    # Loading from the Data folder using absolute paths
    base_path = Path(r"C:\Ledwaba Projects\AI4I 2020 Predictive Maintenance__Ledwaba\Data")
    
    model_path = base_path / "trained_rf_model.joblib"
    engineer_path = base_path / "feature_engineer.joblib"
    
    # Load the serialized objects
    model = joblib.load(str(model_path))
    engineer = joblib.load(str(engineer_path))
    return model, engineer

try:
    model, engineer = load_assets()
except Exception as e:
    st.error(f"Error loading model files from the Data folder: {e}")
    st.info("Check if 'trained_rf_model.joblib' and 'feature_engineer.joblib' exist in your Data folder.")
    st.stop()

# ==========================================
# 3. SIDEBAR - LIVE SENSOR INPUT SIMULATION
# ==========================================
st.sidebar.header("📡 Live Sensor Streams")
st.sidebar.info("Adjust sliders to simulate machine behavior in real-time.")

input_data = {
    'type': st.sidebar.selectbox("Machine Quality Type", options=['L', 'M', 'H']),
    'air_temp_k': st.sidebar.slider("Air Temperature [K]", 295.0, 305.0, 300.0),
    'process_temp_k': st.sidebar.slider("Process Temperature [K]", 305.0, 315.0, 310.0),
    'rotational_speed_rpm': st.sidebar.slider("Rotational Speed [RPM]", 1100, 2900, 1500),
    'torque_nm': st.sidebar.slider("Torque [Nm]", 3.0, 77.0, 40.0),
    'tool_wear_min': st.sidebar.slider("Tool Wear [min]", 0, 250, 50)
}

# ==========================================
# 4. PROCESSING AND INFERENCE
# ==========================================
# 1. Wrap input in DataFrame
raw_df = pd.DataFrame([input_data])

# 2. Transform using the loaded FeatureEngineer
processed_df = engineer.transform(raw_df)

# 3. Run Inference
prediction = model.predict(processed_df)[0]
probability = model.predict_proba(processed_df)[0][1]

# ==========================================
# 5. UI LAYOUT - RESULTS & VISUALS
# ==========================================
col1, col2 = st.columns([1, 1.5])

with col1:
    st.subheader("Diagnostic Status")
    if prediction == 1:
        st.error("🚨 FAILURE PREDICTED")
        st.metric("Risk Level", f"{probability:.2%}", delta="CRITICAL", delta_color="inverse")
        st.warning("**Recommendation:** Immediate inspection. Machine stress exceeds safe limits.")
    else:
        st.success("✅ NORMAL OPERATION")
        st.metric("Risk Level", f"{probability:.2%}", delta="STABLE")
        st.info("**Recommendation:** Continue production. Sensor patterns are within baseline.")

with col2:
    st.subheader("Model Decision Drivers (Feature Importance)")
    
    # Extract feature importance from the Random Forest model
    importances = model.feature_importances_
    feature_names = processed_df.columns
    feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feat_df = feat_df.sort_values(by='Importance', ascending=False)

    # Visualization
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=feat_df, x='Importance', y='Feature', palette='viridis', ax=ax)
    ax.set_title("Which sensors is the AI watching most?")
    plt.tight_layout()
    st.pyplot(fig)

# ==========================================
# 6. TECHNICAL TRANSPARENCY
# ==========================================
with st.expander("🔍 View Engineered Feature Vector"):
    st.write("This shows the scaled and engineered data currently being analyzed by the AI:")
    st.dataframe(processed_df)