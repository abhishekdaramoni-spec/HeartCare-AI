import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="HeartCare AI",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0F172A;
    color: #F8FAFC;
}

[data-testid="stSidebar"] {
    background-color: #1E293B;
    border-right: 1px solid #334155;
}

.main-header {
    background: linear-gradient(135deg, #0369A1, #0D9488);
    padding: 30px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 8px 20px rgba(0,0,0,0.3);
}

.main-header h1 {
    color: white;
    font-size: 42px;
    margin: 0;
}

.main-header p {
    color: #E0F2FE;
    font-size: 18px;
}

[data-testid="stMetric"] {
    background: #1E293B;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #334155;
    box-shadow: 0 4px 10px rgba(0,0,0,0.2);
}

.result-high {
    background: linear-gradient(135deg, #7F1D1D, #B91C1C);
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    color: white;
}

.result-low {
    background: linear-gradient(135deg, #065F46, #0D9488);
    padding: 25px;
    border-radius: 18px;
    text-align: center;
    color: white;
}

.stButton > button {
    background: linear-gradient(90deg, #0284C7, #0D9488);
    color: white;
    border: none;
    border-radius: 12px;
    font-size: 20px;
    font-weight: bold;
    height: 55px;
    width: 100%;
}

.stButton > button:hover {
    border: 1px solid #38BDF8;
    color: white;
}

.footer {
    text-align: center;
    color: #94A3B8;
    padding: 15px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = joblib.load("KNN_heart.pkl")
    scaler = joblib.load("scaler.pkl")
    columns = joblib.load("columns.pkl")
    return model, scaler, list(columns)

try:
    model, scaler, expected_columns = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# ==========================================
# MAIN HEADER
# ==========================================

st.markdown("""
<div class="main-header">
    <h1>❤️ HeartCare AI</h1>
    <p>Heart Disease Prediction System</p>
    <p>Machine Learning | K-Nearest Neighbors</p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR - PATIENT INPUTS
# ==========================================

st.sidebar.title("👤 Patient Details")
st.sidebar.markdown("Enter patient information")
st.sidebar.divider()

age = st.sidebar.slider(
    "Age", 18, 100, 40
)

sex = st.sidebar.selectbox(
    "Sex", ["M", "F"]
)

chest_pain = st.sidebar.selectbox(
    "Chest Pain Type",
    ["ATA", "NAP", "TA", "ASY"]
)

resting_bp = st.sidebar.number_input(
    "Resting Blood Pressure (mmHg)",
    min_value=80,
    max_value=200,
    value=120
)

cholesterol = st.sidebar.number_input(
    "Cholesterol (mg/dL)",
    min_value=100,
    max_value=600,
    value=200
)

fasting_bs = st.sidebar.selectbox(
    "Fasting Blood Sugar > 120 mg/dL",
    [0, 1]
)

resting_ecg = st.sidebar.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

max_hr = st.sidebar.slider(
    "Maximum Heart Rate",
    60, 220, 150
)

exercise_angina = st.sidebar.selectbox(
    "Exercise-Induced Angina",
    ["Y", "N"]
)

oldpeak = st.sidebar.slider(
    "Oldpeak (ST Depression)",
    0.0, 6.0, 1.0, 0.1
)

st_slope = st.sidebar.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)

st.sidebar.divider()
st.sidebar.caption("HeartCare AI | KNN Model")

# ==========================================
# PATIENT DASHBOARD
# ==========================================

st.subheader("📊 Patient Health Dashboard")

c1, c2, c3, c4 = st.columns(4)

c1.metric("👤 Age", f"{age} Years")
c2.metric("🩺 Blood Pressure", f"{resting_bp} mmHg")
c3.metric("🧪 Cholesterol", f"{cholesterol} mg/dL")
c4.metric("❤️ Max Heart Rate", f"{max_hr} BPM")

st.divider()

# ==========================================
# PATIENT INFORMATION
# ==========================================

st.subheader("📋 Patient Information")

left, right = st.columns(2)

with left:
    st.markdown("**Basic Information**")

    st.write(f"Sex: {sex}")
    st.write(f"Chest Pain Type: {chest_pain}")
    st.write(f"Fasting Blood Sugar: {fasting_bs}")
    st.write(f"Resting ECG: {resting_ecg}")

with right:
    st.markdown("**Clinical Parameters**")

    st.write(f"Exercise Angina: {exercise_angina}")
    st.write(f"Oldpeak: {oldpeak}")
    st.write(f"ST Slope: {st_slope}")
    st.write(f"Maximum Heart Rate: {max_hr}")

st.divider()

# ==========================================
# PREDICTION BUTTON
# ==========================================

if st.button("🔍 Predict Heart Disease"):

    # Create raw input
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
        "ExerciseAngina_" + exercise_angina: 1,
        "ST_Slope_" + st_slope: 1
    }

    # Convert to dataframe
    input_df = pd.DataFrame([raw_input])

    # Match training columns
    input_df = input_df.reindex(
        columns=expected_columns,
        fill_value=0
    )

    # Apply saved scaler
    scaled_input = scaler.transform(input_df)

    # Model prediction
    prediction = model.predict(scaled_input)[0]

    # Get class probabilities
    probabilities = model.predict_proba(scaled_input)[0]

    class_index = list(model.classes_).index(1)

    risk = float(probabilities[class_index]) * 100

    st.divider()
    st.subheader("🩺 Prediction Result")

    # ======================================
    # RESULT CARD
    # ======================================

    if prediction == 1:

        st.markdown("""
        <div class="result-high">
            <h2>⚠️ Heart Disease Detected by Model</h2>
            <p>Class 1 prediction</p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result-low">
            <h2>✅ No Heart Disease Predicted</h2>
            <p>Class 0 prediction</p>
        </div>
        """, unsafe_allow_html=True)

    # ======================================
    # GAUGE CHART
    # ======================================

    st.subheader("📊 Model Prediction Analysis")

    col1, col2 = st.columns(2)

    with col1:

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk,
            number={
                "suffix": "%",
                "font": {"color": "white"}
            },
            title={
                "text": "Class 1 Model Score",
                "font": {"color": "white"}
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickcolor": "white"
                },
                "bar": {
                    "color": "#38BDF8"
                },
                "bgcolor": "#1E293B",
                "steps": [
                    {
                        "range": [0, 50],
                        "color": "#0D9488"
                    },
                    {
                        "range": [50, 100],
                        "color": "#DC2626"
                    }
                ]
            }
        ))

        fig.update_layout(
            paper_bgcolor="#0F172A",
            font={"color": "white"},
            height=350,
            margin=dict(l=25, r=25, t=60, b=20)
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # ======================================
    # DONUT CHART
    # ======================================

    with col2:

        fig2 = go.Figure(go.Pie(
            labels=["Class 0", "Class 1"],
            values=[100 - risk, risk],
            hole=0.7,
            marker={
                "colors": ["#14B8A6", "#EF4444"]
            },
            textinfo="label+percent"
        ))

        fig2.update_layout(
            title="Prediction Distribution",
            paper_bgcolor="#0F172A",
            font={"color": "white"},
            height=350,
            showlegend=True,
            annotations=[
                dict(
                    text=f"{risk:.1f}%",
                    x=0.5,
                    y=0.5,
                    font_size=26,
                    showarrow=False
                )
            ]
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    # ======================================
    # PROBABILITY BAR CHART
    # ======================================

    st.subheader("📈 Class Probability Comparison")

    fig3 = go.Figure(go.Bar(
        x=["Class 0", "Class 1"],
        y=[100 - risk, risk],
        marker_color=["#14B8A6", "#EF4444"],
        text=[
            f"{100-risk:.1f}%",
            f"{risk:.1f}%"
        ],
        textposition="auto"
    ))

    fig3.update_layout(
        paper_bgcolor="#0F172A",
        plot_bgcolor="#1E293B",
        font={"color": "white"},
        yaxis={
            "title": "Probability (%)",
            "range": [0, 100]
        },
        height=350
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    # ======================================
    # PATIENT REPORT
    # ======================================

    st.subheader("📄 Patient Health Report")

    report = pd.DataFrame({
        "Parameter": [
            "Age",
            "Sex",
            "Chest Pain Type",
            "Resting BP",
            "Cholesterol",
            "Fasting Blood Sugar",
            "Resting ECG",
            "Maximum Heart Rate",
            "Exercise Angina",
            "Oldpeak",
            "ST Slope"
        ],

        "Value": [
            age,
            sex,
            chest_pain,
            resting_bp,
            cholesterol,
            fasting_bs,
            resting_ecg,
            max_hr,
            exercise_angina,
            oldpeak,
            st_slope
        ]
    })

    st.dataframe(
        report,
        use_container_width=True,
        hide_index=True
    )

    # Download report
    csv = report.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Patient Report",
        data=csv,
        file_name="patient_report.csv",
        mime="text/csv"
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Educational ML project only. Model predictions "
    "are not a medical diagnosis or validated clinical risk score."
)

st.markdown("""
<div class="footer">
    ❤️ HeartCare AI | Developed by ABHISHEK DARAMONI
    <br>
    Powered by KNN Machine Learning
</div>
""", unsafe_allow_html=True)
