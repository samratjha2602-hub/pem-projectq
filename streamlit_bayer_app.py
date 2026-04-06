# ==============================
# IMPORT LIBRARIES
# ==============================
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

# ==============================
# LOAD DATA
# ==============================
data = pd.read_csv("bayer_process_ml_dataset.csv")

# ==============================
# FEATURES & TARGET
# ==============================
X = data.drop("Alumina Recovery (%)", axis=1)
y = data["Alumina Recovery (%)"]

# ==============================
# TRAIN MODEL
# ==============================
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
model.fit(X, y)

# ==============================
# STREAMLIT UI
# ==============================
st.set_page_config(page_title="Bayer Process ML App", layout="wide")

st.title("🔬 Alumina Recovery Prediction (Bayer Process)")
st.markdown("Interactive ML model for metallurgical process optimization")

# ==============================
# SIDEBAR INPUTS
# ==============================
st.sidebar.header("⚙️ Process Parameters")

temp = st.sidebar.slider("Digestion Temperature (°C)", 140, 240, 180)
pressure = st.sidebar.slider("Digestion Pressure (atm)", 4, 30, 10)
naoh = st.sidebar.slider("NaOH Concentration (g/L)", 120, 220, 180)
gibbsite = st.sidebar.slider("Gibbsite Content (%)", 10, 80, 50)
boehmite = st.sidebar.slider("Boehmite/Diaspore Content (%)", 10, 75, 30)
silica = st.sidebar.slider("Reactive Silica Content (%)", 1.0, 5.0, 2.5)

# ==============================
# PREDICTION
# ==============================
input_data = pd.DataFrame({
    "Digestion Temperature (°C)": [temp],
    "Digestion Pressure (atm)": [pressure],
    "NaOH Concentration (g/L)": [naoh],
    "Gibbsite Content (%)": [gibbsite],
    "Boehmite/Diaspore Content (%)": [boehmite],
    "Reactive Silica Content (%)": [silica]
})

prediction = model.predict(input_data)[0]

# ==============================
# DISPLAY RESULT
# ==============================
st.subheader("📊 Predicted Alumina Recovery")
st.success(f"Estimated Recovery: **{prediction:.2f}%**")

# ==============================
# FEATURE IMPORTANCE
# ==============================
st.subheader("📈 Feature Importance")

importances = model.feature_importances_
feature_names = X.columns

indices = np.argsort(importances)

fig, ax = plt.subplots()
ax.barh(range(len(indices)), importances[indices])
ax.set_yticks(range(len(indices)))
ax.set_yticklabels(feature_names[indices])
ax.set_xlabel("Importance")
ax.set_title("Feature Importance (Random Forest)")

st.pyplot(fig)

# ==============================
# PROCESS EXPLANATION
# ==============================
st.subheader("🏭 Bayer Process Insights")

st.markdown("""
### American Bayer Process (Low Temperature Digestion)
- Operates at **140–180°C**
- Suitable for **Gibbsite-rich bauxite**
- Lower pressure requirement
- Faster dissolution kinetics
- Energy efficient

### European Bayer Process (High Temperature Digestion)
- Operates at **200–240°C**
- Requires **high pressure (15–30 atm)**
- Used for **Boehmite/Diaspore ores**
- Slower kinetics → needs harsher conditions

### Role of Reactive Silica
- Reacts with NaOH → forms insoluble sodium aluminosilicate
- Causes:
  - Loss of caustic soda
  - Reduced alumina recovery
  - Increased red mud formation

👉 Higher silica = Lower recovery
""")

st.markdown("---")
st.caption("Built using Random Forest Regression for Metallurgical Process Modeling")
