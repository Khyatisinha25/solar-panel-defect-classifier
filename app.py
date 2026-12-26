
import json

import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np


# ---------------- SETTINGS ----------------
MODEL_PATH = "effnetb0_transfer.keras"
CLASSES_PATH = "class_names.json"
CONF_THRESHOLD = 0.60   # below this confidence the app answers "Uncertain"


# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Solar Panel Defect Classifier",
    page_icon="☀️",
    layout="centered"
)


# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(135deg, #0b1120, #14243a);
    color: #f8fafc;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 900px;
}

/* Global text visibility */
.stApp,
.stApp p,
.stApp label,
.stApp li,
.stApp span {
    color: #e2e8f0;
}

/* Main title */
.main-title {
    text-align: center;
    color: #facc15 !important;
    font-size: 36px;
    font-weight: 800;
    letter-spacing: 0.5px;
}

/* Subtitle */
.sub-title {
    text-align: center;
    color: #cbd5e1 !important;
    font-size: 17px;
    margin-bottom: 25px;
}

/* Section headings */
.section-heading {
    color: #facc15 !important;
    font-size: 23px;
    font-weight: 700;
}

/* Prediction card */
.result-card {
    background: linear-gradient(135deg, #1e293b, #263d59);
    border: 1px solid #facc15;
    padding: 28px;
    border-radius: 18px;
    text-align: center;
    margin-top: 20px;
    margin-bottom: 20px;
    box-shadow: 0 6px 25px rgba(0,0,0,0.25);
}

.result-card h2 {
    color: #facc15 !important;
    font-size: 30px;
}

.result-card p {
    color: #f8fafc !important;
    font-size: 18px;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background-color: #1e293b;
    padding: 18px;
    border-radius: 15px;
    border: 1px dashed #facc15;
}

/* Upload button */
div[data-testid="stFileUploader"] button {
    background-color: #facc15;
    color: #0b1120 !important;
    border: none;
    border-radius: 8px;
    font-weight: 700;
}

div[data-testid="stFileUploader"] button:hover {
    background-color: #fde047;
}

/* Expander */
div[data-testid="stExpander"] {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
}

div[data-testid="stExpander"] summary {
    color: #facc15 !important;
}

/* Progress bars */
div[data-testid="stProgress"] div[role="progressbar"] {
    background-color: #334155;
}

div[data-testid="stProgress"] div[role="progressbar"] > div {
    background-color: #facc15;
}

/* Success messages */
div[data-testid="stAlert"][kind="success"] {
    background-color: #064e3b;
    color: #d1fae5;
}

/* Warning messages */
div[data-testid="stAlert"][kind="warning"] {
    background-color: #78350f;
    color: #fef3c7;
}

/* Info messages */
div[data-testid="stAlert"][kind="info"] {
    background-color: #172554;
    color: #dbeafe;
}

/* Divider */
hr {
    border-color: #334155;
}

/* Footer */
.stCaption {
    color: #94a3b8 !important;
}

/* Links */
a {
    color: #facc15 !important;
}

</style>
""", unsafe_allow_html=True)


# ---------------- HEADER ----------------
st.markdown(
    '<div class="main-title">☀️ Solar Panel Defect Classifier</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">'
    'AI-powered solar panel inspection using EfficientNet'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("---")

st.write(
    "Upload an image of a solar panel to detect defects "
    "and analyze its condition using your trained ML model."
)


# ---------------- LOAD MODEL + CLASS NAMES ----------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(CLASSES_PATH) as f:
        classes = json.load(f)
    return model, classes


try:
    with st.spinner("Loading EfficientNet model..."):
        model, CLASSES = load_model()

    st.success("Model loaded successfully!")

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# ---------------- FILE UPLOADER ----------------
uploaded_file = st.file_uploader(
    "📤 Upload a solar panel image",
    type=["jpg", "jpeg", "png"],
    help="Upload a clear image of a solar panel."
)


# ---------------- IMAGE PROCESSING ----------------
if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.markdown(
            '<p class="section-heading">📷 Uploaded Image</p>',
            unsafe_allow_html=True
        )

        st.image(
            image,
            caption="Solar Panel Image",
            use_container_width=True
        )

        st.markdown("---")

        # ---------------- PREPROCESS IMAGE ----------------
        # Raw 0-255 pixels: EfficientNet normalizes internally.
        img = image.resize((224, 224), Image.Resampling.BILINEAR)
        img_array = np.expand_dims(np.array(img, dtype=np.float32), axis=0)

        # ---------------- PREDICTION ----------------
        with st.spinner("🔍 Analyzing the solar panel..."):

            predictions = model.predict(
                img_array,
                verbose=0
            )

            probabilities = predictions[0]

            predicted_idx = int(np.argmax(probabilities))

            confidence = float(probabilities[predicted_idx])

        predicted_class = CLASSES[predicted_idx]

        # ---------------- MAIN RESULT + CONDITION STATUS ----------------
        if confidence < CONF_THRESHOLD:

            st.markdown(
                f"""
                <div class="result-card">
                    <p>🤔 Not confident enough</p>
                    <h2>Uncertain</h2>
                    <p>Best guess: {predicted_class} ({confidence:.1%}).<br>
                    Try a clearer, closer photo of a single panel.</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.info(
                "The model isn't confident enough to give a reliable answer."
            )

        else:

            st.markdown(
                f"""
                <div class="result-card">
                    <p>🎯 Primary Prediction</p>
                    <h2>{predicted_class}</h2>
                    <p>Confidence: {confidence:.1%}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            if predicted_class == "Clean":

                st.success(
                    "✅ The panel appears to be in good condition!"
                )

            else:

                st.warning(
                    "⚠️ A defect or contamination has been detected!"
                )

        st.markdown("---")

        # ---------------- TOP 3 PREDICTIONS ----------------
        st.markdown(
            '<p class="section-heading">🏆 Top 3 Predictions</p>',
            unsafe_allow_html=True
        )

        top_indices = np.argsort(probabilities)[-3:][::-1]

        for i, idx in enumerate(top_indices):

            class_name = CLASSES[idx]
            prob = float(probabilities[idx])

            if i == 0:
                st.markdown(
                    f"🥇 **1st: {class_name} — {prob:.1%}**"
                )

            elif i == 1:
                st.markdown(
                    f"🥈 **2nd: {class_name} — {prob:.1%}**"
                )

            else:
                st.markdown(
                    f"🥉 **3rd: {class_name} — {prob:.1%}**"
                )

            st.progress(
                min(max(prob, 0.0), 1.0)
            )

        # ---------------- ALL PROBABILITIES ----------------
        with st.expander("📊 View all class probabilities"):

            st.write(
                "Detailed prediction scores for all defect classes:"
            )

            for i, prob in enumerate(probabilities):

                st.markdown(
                    f"**{CLASSES[i]}** — {float(prob):.1%}"
                )

                st.progress(
                    min(max(float(prob), 0.0), 1.0)
                )

        # ---------------- FOOTER ----------------
        st.markdown("---")

        st.caption(
            "Powered by EfficientNet | Solar Panel Defect Classification"
        )

        st.caption(
            "Note: Predictions are AI-generated screening results "
            "and should be verified through professional inspection."
        )

    except Exception as e:

        st.error(f"Error processing the image: {e}")

else:

    st.info(
        "👆 Upload a solar panel image to start classification."
    )

    st.markdown("---")

    st.markdown("""
    ### 🔬 Application Features

    - ☀️ Solar panel defect classification
    - 🤖 EfficientNet-based deep learning model
    - 🏆 Top 3 prediction results
    - 📊 Detailed class probability analysis
    - 📷 Image-based defect screening
    """)