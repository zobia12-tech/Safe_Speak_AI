
import streamlit as st
import numpy as np
import librosa
import joblib
import tempfile
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ML Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "safespeak_svm_model.pkl"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #111C32;
    border-right: 1px solid #263650;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #FFFFFF;
    margin-bottom: 5px;
}

.subtitle {
    color: #94A3B8;
    font-size: 16px;
    margin-bottom: 30px;
}

.hero {
    background: linear-gradient(120deg, #172B52, #243D70);
    padding: 35px;
    border-radius: 18px;
    border: 1px solid #35558A;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 34px;
}

.hero p {
    color: #C7D8F5;
    font-size: 16px;
}

.section-card {
    background-color: #142139;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #293D5C;
    min-height: 145px;
    margin-bottom: 15px;
}

.section-card h3 {
    color: #60A5FA;
}

.section-card p {
    color: #A9B8CC;
}

.result-card {
    background: #142A45;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #31547C;
    text-align: center;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563EB, #4F46E5);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 600;
}

div.stButton > button:hover {
    border: 1px solid #60A5FA;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# ==========================================
# AUDIO FEATURE EXTRACTION
# ==========================================

def extract_features(audio_path):

    audio, sr = librosa.load(
        audio_path,
        sr=16000,
        duration=5.0
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=20
    )

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    features = np.concatenate(
        [mfcc_mean, mfcc_std]
    )

    return features.reshape(1, -1)

st.markdown(
    '<div class="main-title">🎙️ SafeSpeak AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent detection of real and AI-generated audio.'
    '</div>',
    unsafe_allow_html=True
)

st.title("Protecting Voices in the AI Era")

st.write(
    "Analyze audio recordings using machine learning "
    "and identify whether the voice is classified as "
    "real human audio or AI-generated audio."
)

st.divider()

st.markdown("### Upload Audio for Analysis")

uploaded_file = st.file_uploader(
    "Choose an audio recording",
    type=["wav"],
    help="Upload a WAV audio recording of at least 5 seconds."
)

if uploaded_file is not None:

    st.audio(
        uploaded_file.getvalue(),
        format="audio/wav"
    )

    if st.button("🔍 Analyze Audio"):

        temp_path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".wav"
            ) as temp_file:

                temp_file.write(
                    uploaded_file.getvalue()
                )

                temp_path = temp_file.name

            duration = librosa.get_duration(
                path=temp_path
            )

            if duration < 5.0:

                st.error(
                    "Audio must be at least 5 seconds long."
                )

            else:

                with st.spinner(
                    "Analyzing audio using the trained SVM model..."
                ):

                    features = extract_features(temp_path)

                    if features.shape[1] != 40:
                        raise ValueError(
                            "Expected 40 input features."
                        )

                    model = load_model()

                    prediction = model.predict(
                        features
                    )[0]

                    probabilities = model.predict_proba(
                        features
                    )[0]

                    confidence = (
                        probabilities[
                            list(model.classes_).index(prediction)
                        ] * 100
                    )

                st.divider()

                st.markdown("### Analysis Results")

                if prediction == 0:

                    st.success(
                        "🟢 REAL HUMAN AUDIO"
                    )

                else:

                    st.error(
                        "🔴 AI-GENERATED AUDIO"
                    )

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Model confidence estimate",
                        f"{confidence:.2f}%"
                    )

                with col2:
                    st.metric(
                        "Audio duration",
                        f"{duration:.2f} seconds"
                    )

                st.progress(
                    float(confidence / 100)
                )

                st.caption(
                    "Confidence represents the model's "
                    "estimated probability for its predicted class. "
                    "It is not proof of authenticity."
                )

        except Exception as e:

            st.error(
                f"Audio analysis failed: {e}"
            )

        finally:

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

else:

    st.info(
        "Upload a WAV audio file to begin the analysis."
    )

st.divider()

st.markdown("### How SafeSpeak AI Works")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    **01. Audio Processing**

    Audio is loaded and standardized to 16 kHz.
    """)

with col2:
    st.markdown("""
    **02. Feature Extraction**

    MFCC features represent characteristics of the audio.
    """)

with col3:
    st.markdown("""
    **03. SVM Classification**

    The trained SVM predicts the audio category.
    """)

st.divider()

st.caption(
    "ML Studio | Interactive Machine Learning Laboratory"
)

