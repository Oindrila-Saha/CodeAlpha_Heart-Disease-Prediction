
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="HeartCare AI | Legacy Prediction Dashboard",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = Path(__file__).parent / "heart_disease_model.joblib"


# ==========================================
# 2. CUSTOM CSS - MODERN LIGHT UI
# ==========================================

st.markdown("""
<style>
:root {
    color-scheme: light;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #f3f6fc !important;
    color: #172033 !important;
}

.main .block-container {
    max-width: 1250px;
    padding: 2rem 2.5rem 3rem;
}

/* Main headings */
.stApp h1, .stApp h2, .stApp h3,
.stApp h4, .stApp h5, .stApp h6 {
    color: #14213d !important;
    font-weight: 750 !important;
}

/* Normal text */
.stApp p,
.stApp li,
.stApp label,
.stApp [data-testid="stMarkdownContainer"] {
    color: #263449;
}

/* Hero banner */
.hero {
    background: linear-gradient(120deg, #102a56, #4338ca);
    padding: 36px;
    border-radius: 20px;
    margin-bottom: 25px;
    box-shadow: 0 10px 28px rgba(30, 55, 110, 0.16);
}

.hero h1 {
    color: #ffffff !important;
    font-size: 2.35rem !important;
    margin-bottom: 10px;
}

.hero p {
    color: #e8edff !important;
    font-size: 1.05rem;
    line-height: 1.65;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #17243b !important;
}

[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}

[data-testid="stSidebar"] hr {
    border-color: #40516d;
}

/* Form card */
div[data-testid="stForm"] {
    background: #ffffff !important;
    border: 1px solid #dce4f0;
    border-radius: 18px;
    padding: 28px;
    box-shadow: 0 8px 25px rgba(25, 45, 80, 0.07);
}

/* Input labels */
div[data-testid="stWidgetLabel"] p,
div[data-testid="stWidgetLabel"] label {
    color: #172033 !important;
    font-size: 0.98rem !important;
    font-weight: 700 !important;
}

/* Number inputs */
.stNumberInput input {
    background: #ffffff !important;
    color: #172033 !important;
    border: 1px solid #aebdd1 !important;
    border-radius: 10px !important;
    min-height: 46px;
}

/* Dropdowns */
.stSelectbox div[data-baseweb="select"] > div {
    background: #ffffff !important;
    color: #172033 !important;
    border: 1px solid #aebdd1 !important;
    border-radius: 10px !important;
    min-height: 46px;
}

/* Dropdown menu */
[data-baseweb="menu"] {
    background: #ffffff !important;
}

[data-baseweb="menu"] * {
    color: #172033 !important;
}

/* Number input buttons */
.stNumberInput button {
    color: #172033 !important;
    background: #edf2f8 !important;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 12px;
}

[data-testid="stAlert"] p {
    color: #172033 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid #dce4f0;
    border-radius: 15px;
    padding: 20px !important;
    box-shadow: 0 5px 18px rgba(25, 45, 80, 0.06);
}

[data-testid="stMetricLabel"] {
    color: #52627a !important;
    font-weight: 700 !important;
}

[data-testid="stMetricValue"] {
    color: #14213d !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button,
.stDownloadButton button {
    border-radius: 11px !important;
    min-height: 48px;
    font-weight: 750 !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #52627a !important;
    padding: 24px 10px;
    font-size: 0.9rem;
    line-height: 1.8;
}

/* Divider */
hr {
    border-color: #d8e1ee !important;
}

/* Mobile responsive */
@media (max-width: 768px) {
    .main .block-container {
        padding: 1rem;
    }

    .hero {
        padding: 24px;
    }

    .hero h1 {
        font-size: 1.7rem !important;
    }
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error("Unable to load the trained model.")
    st.exception(error)
    st.stop()


# ==========================================
# 4. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("❤️ HeartCare AI")
    st.caption("Machine Learning Prediction System")

    st.divider()

    st.subheader("About this project")

    st.write(
        "This application uses a Logistic Regression "
        "machine learning model trained on the Cleveland "
        "Heart Disease dataset."
    )

    st.divider()

    st.subheader("Technology")

    st.markdown("""
    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - Streamlit
    - Logistic Regression
    """)

    st.divider()

    st.info(
        "Educational project only. This application "
        "does not provide medical diagnosis or treatment advice."
    )


# ==========================================
# 5. MAIN HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <h1>❤️ Heart Disease Prediction</h1>
    <p>
        An AI-powered educational dashboard demonstrating
        machine learning classification using heart-health
        dataset features.
    </p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Important: This application is for educational purposes only. "
    "Its predictions must not be used to diagnose, rule out, "
    "or treat heart disease."
)


# ==========================================
# 6. PATIENT DATA INPUT FORM
# ==========================================

st.header("Patient Dataset Information")

st.write(
    "Enter the 13 dataset features below to generate a model prediction."
)

with st.form("heart_prediction_form"):

    # PERSONAL INFORMATION
    st.subheader("👤 Personal Information")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age (years)",
            min_value=1,
            max_value=120,
            value=50
        )

    with col2:
        sex = st.selectbox(
            "Sex (dataset coding)",
            [0, 1],
            format_func=lambda x:
            "Female (0)" if x == 0 else "Male (1)"
        )

    st.divider()

    # HEALTH MEASUREMENTS
    st.subheader("🩺 Health Measurements")

    col1, col2, col3 = st.columns(3)

    with col1:
        trestbps = st.number_input(
            "Resting blood pressure (mm Hg)",
            min_value=50,
            max_value=250,
            value=120
        )

    with col2:
        chol = st.number_input(
            "Serum cholesterol (mg/dl)",
            min_value=50,
            max_value=700,
            value=200
        )

    with col3:
        fbs = st.selectbox(
            "Fasting blood sugar > 120 mg/dl",
            [0, 1],
            format_func=lambda x:
            "No (0)" if x == 0 else "Yes (1)"
        )

    col1, col2 = st.columns(2)

    with col1:
        cp = st.selectbox(
            "Chest pain type (cp)",
            [1, 2, 3, 4],
            format_func=lambda x: f"Type {x}"
        )

    with col2:
        restecg = st.selectbox(
            "Resting ECG result",
            [0, 1, 2],
            format_func=lambda x: f"Category {x}"
        )

    st.divider()

    # EXERCISE INFORMATION
    st.subheader("🏃 Exercise & Cardiac Measurements")

    col1, col2, col3 = st.columns(3)

    with col1:
        thalach = st.number_input(
            "Maximum heart rate achieved",
            min_value=50,
            max_value=250,
            value=150
        )

    with col2:
        exang = st.selectbox(
            "Exercise-induced angina",
            [0, 1],
            format_func=lambda x:
            "No (0)" if x == 0 else "Yes (1)"
        )

    with col3:
        oldpeak = st.number_input(
            "ST depression (oldpeak)",
            min_value=0.0,
            max_value=10.0,
            value=1.0,
            step=0.1
        )

    col1, col2, col3 = st.columns(3)

    with col1:
        slope = st.selectbox(
            "Slope of peak exercise ST segment",
            [1, 2, 3],
            format_func=lambda x: f"Category {x}"
        )

    with col2:
        ca = st.selectbox(
            "Number of major vessels (ca)",
            [0, 1, 2, 3]
        )

    with col3:
        thal = st.selectbox(
            "Thalassemia category (thal)",
            [3, 6, 7],
            format_func=lambda x: f"Category {x}"
        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Generate Prediction",
        type="primary",
        use_container_width=True
    )


# ==========================================
# 7. GENERATE PREDICTION
# ==========================================

if submitted:

    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    try:

        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]

        positive_score = float(probabilities[1]) * 100
        negative_score = float(probabilities[0]) * 100

        st.divider()

        st.header("📊 Prediction Dashboard")

        # RESULT
        if prediction == 1:

            st.error(
                "Model result: Classified as the disease-present class."
            )

        else:

            st.success(
                "Model result: Classified as the no-disease class."
            )

        # METRICS
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Predicted class",
                str(prediction)
            )

        with col2:
            st.metric(
                "Positive-class model score",
                f"{positive_score:.2f}%"
            )

        with col3:
            st.metric(
                "Negative-class model score",
                f"{negative_score:.2f}%"
            )

        # CHART
        st.subheader("Model Output Visualization")

        col1, col2 = st.columns(2)

        with col1:
            st.write("No disease (class 0)")
            st.progress(
                negative_score / 100,
                text=f"{negative_score:.2f}%"
            )

        with col2:
            st.write("Disease present (class 1)")
            st.progress(
                positive_score / 100,
                text=f"{positive_score:.2f}%"
            )

        st.caption(
            "These are model-estimated class scores, not "
            "clinically validated probabilities or an individual's actual risk."
        )

        # INPUT DETAILS
        with st.expander("📋 View submitted input information"):

            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True
            )

        # DOWNLOAD REPORT
        report = input_data.copy()

        report["predicted_class"] = prediction

        report["positive_class_model_score_percent"] = round(
            positive_score, 2
        )

        csv_data = report.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction Report (CSV)",
            data=csv_data,
            file_name="heart_disease_prediction_report.csv",
            mime="text/csv",
            use_container_width=True
        )

    except Exception as error:

        st.error("Prediction could not be generated.")

        st.exception(error)


# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="footer">
    <b>HeartCare AI</b>
    <br>
    CodeAlpha Machine Learning Internship Project
    <br>
    Built with Python, Pandas, Scikit-learn and Streamlit
    <br><br>
    Educational demonstration only — not a medical diagnosis tool.
</div>
""", unsafe_allow_html=True)
