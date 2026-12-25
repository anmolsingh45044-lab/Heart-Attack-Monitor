import streamlit as st
import pandas as pd
import joblib
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f8f9fc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #c62845;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: #777;
    font-size: 16px;
    margin-bottom: 30px;
}

.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #c62845;
    margin-top: 20px;
    margin-bottom: 15px;
}

div.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #e63956, #c62845);
    color: white;
    font-size: 18px;
    font-weight: bold;
    border-radius: 12px;
    height: 50px;
    border: none;
}

div.stButton > button:hover {
    background: #a91d38;
    color: white;
    border: none;
}

[data-testid="stSidebar"] {
    background-color: #fff0f3;
}

[data-testid="stSidebar"] h1 {
    color: #c62845;
}

.result-card {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 20px;
}

.safe {
    background-color: #e5f7ed;
    border: 2px solid #28a745;
    color: #155724;
}

.danger {
    background-color: #fde8eb;
    border: 2px solid #dc3545;
    color: #842029;
}

.footer {
    text-align: center;
    color: #888;
    font-size: 13px;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "KNN_heart.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
expected_columns = joblib.load(os.path.join(BASE_DIR, "columns.pkl"))


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("❤️ HeartCare AI")

    st.markdown("---")

    st.subheader("About Project")

    st.write(
        "An AI-powered Heart Disease Prediction "
        "system using Machine Learning."
    )

    st.markdown("---")

    st.subheader("Model Information")

    st.info("Algorithm: K-Nearest Neighbors")

    st.info("Framework: Streamlit")

    st.info("Library: Scikit-learn")

    st.markdown("---")

    st.caption("Machine Learning Project")

    st.caption("For educational purposes only.")


# ==========================================
# HEADER
# ==========================================

st.markdown(
    '<div class="main-title">❤️ Heart Disease Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered preliminary heart disease risk prediction'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# INPUT FORM
# ==========================================

with st.form("heart_prediction_form"):

    st.markdown(
        '<div class="section-title">👤 Patient Information</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", 18, 100, 40)

    with col2:
        sex = st.selectbox("Sex", ["M", "F"])

    with col3:
        chest_pain = st.selectbox(
            "Chest Pain Type",
            ["ATA", "NAP", "TA", "ASY"]
        )

    st.divider()

    st.markdown(
        '<div class="section-title">🩺 Medical Measurements</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        resting_bp = st.number_input(
            "Resting Blood Pressure (mm Hg)",
            min_value=80,
            max_value=200,
            value=120
        )

        cholesterol = st.number_input(
            "Cholesterol (mg/dL)",
            min_value=100,
            max_value=600,
            value=200
        )

        fasting_bs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        resting_ecg = st.selectbox(
            "Resting ECG",
            ["Normal", "ST", "LVH"]
        )

    with col2:

        max_hr = st.slider(
            "Maximum Heart Rate",
            60,
            220,
            150
        )

        exercise_angina = st.selectbox(
            "Exercise-Induced Angina",
            ["Y", "N"],
            format_func=lambda x: "Yes" if x == "Y" else "No"
        )

        oldpeak = st.slider(
            "Oldpeak (ST Depression)",
            0.0,
            6.0,
            1.0,
            step=0.1
        )

        st_slope = st.selectbox(
            "ST Slope",
            ["Up", "Flat", "Down"]
        )

    st.divider()

    submitted = st.form_submit_button(
        "❤️  Predict Heart Disease Risk"
    )


# ==========================================
# PREDICTION
# ==========================================

if submitted:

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

    input_df = pd.DataFrame([raw_input])

    # Add missing dummy columns
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Maintain training column order
    input_df = input_df[expected_columns]

    # Scale input
    scaled_input = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(scaled_input)[0]

    st.divider()

    st.markdown(
        '<div class="section-title">📊 Prediction Results</div>',
        unsafe_allow_html=True
    )

    if prediction == 1:

        st.markdown("""
        <div class="result-card danger">
            <h1>⚠️ Higher Predicted Risk</h1>
            <h3>Heart Disease Prediction: Positive</h3>
            <p>
                The model predicts that this patient belongs
                to the heart disease class.
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class="result-card safe">
            <h1>✅ Lower Predicted Risk</h1>
            <h3>Heart Disease Prediction: Negative</h3>
            <p>
                The model predicts that this patient belongs
                to the non-heart-disease class.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.warning(
        "This prediction is generated by a machine learning "
        "model and is not a medical diagnosis. Consult a "
        "qualified healthcare professional for medical advice."
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    ❤️ HeartCare AI | Powered by Machine Learning<br>
    Built with Python, Scikit-learn and Streamlit
</div>
""", unsafe_allow_html=True)