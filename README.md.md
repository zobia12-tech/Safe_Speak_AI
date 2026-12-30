# SafeSpeak AI

**AI-Powered Synthetic Voice and Audio Scam Detection System**

## Overview
SafeSpeak AI is a machine learning-based application designed to distinguish between real human audio and AI-generated or synthetic audio.

The project aims to help identify potentially deceptive synthetic voice recordings.

## Features
- Real human vs AI-generated audio classification.
- Audio feature extraction using MFCC.
- Machine learning classification using Support Vector Machine (SVM).
- Streamlit-based user interface.
- Prediction with confidence scores.

## Technology Stack
- Python
- Streamlit
- Scikit-learn
- Librosa
- NumPy
- Pandas
- Joblib

## Model
The project uses a trained Support Vector Machine (SVM) model.

## Project Structure
- `safespeak_app.py` – Main application.
- `safespeak_svm_model.pkl` – Trained model.
- `requirements.txt` – Python dependencies.
- `notebooks/` – Model development notebook.

## Installation
Install the required packages:

```bash
pip install -r requirements.txt
```

## Running the Application

```bash
streamlit run safespeak_app.py
```

## Dataset
The model was developed using a dataset containing real and AI-generated audio samples.

## Project Purpose
SafeSpeak AI demonstrates how machine learning can support synthetic audio detection and awareness of AI-generated voice scams.