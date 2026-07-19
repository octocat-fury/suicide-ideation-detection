# 🧠 Suicide Ideation Detection System

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97_HuggingFace-Models-orange?style=for-the-badge)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)

> **Disclaimer**: *This is an AI research tool developed to demonstrate NLP classification capabilities. It is strictly not intended to be used as a replacement for professional mental health assessment, diagnosis, or medical advice.*

This project is a sophisticated Python-based web application built with **Streamlit** that utilizes advanced Natural Language Processing (NLP) to detect signs of suicide ideation in text. 

The application provides an interactive, user-friendly interface to test and compare predictions across 5 different machine learning and deep learning architectures, making it a powerful utility for analyzing social media posts, text messages, or journal entries.

---

## ✨ Features

- **Multi-Model Support:** Seamlessly switch between 5 distinct algorithms using the sidebar dropdown:
  - **XGBoost** (Machine Learning + TF-IDF)
  - **BiLSTM** (Bidirectional Long Short-Term Memory Network)
  - **LSTM-CNN** (Hybrid Deep Learning architecture)
  - **BERT** (Hugging Face Transformer)
  - **RoBERTa** (Robustly Optimized BERT Pretraining Approach)
- **Dynamic Preprocessing:** The system automatically cleans, formats, and tokenizes your input text to match the exact requirements of the algorithm you select.
- **Real-Time Predictions:** Instantly outputs a classification label indicating whether high-risk suicide ideation is detected.
- **Confidence Scoring:** Visualizes the model's certainty with a dynamic interactive probability gauge chart.
- **Explainable AI (XAI) Integration:** Powered by **LIME** (Local Interpretable Model-agnostic Explanations), the system provides transparency by highlighting specific words that contributed to the model's decision.
- **Smart Analytics Display:** Performance metrics (Accuracy, Precision, Recall, F1-Score) are explicitly evaluated and displayed alongside your results *only* after a prediction is made.

---

## 🛠️ Architecture & Tech Stack

- **Frontend Application:** Streamlit (Python)
- **Explainable AI:** LIME (Local Interpretable Model-agnostic Explanations)
- **Data Processing:** Scikit-Learn, Pandas, Numpy, Re
- **Machine Learning Layer:** XGBoost
- **Deep Learning Layer:** TensorFlow / Keras
- **Transformer Ecosystem:** Hugging Face `transformers` & `safetensors`
- **Visualization:** Plotly Graph Objects

---

## 🚀 Installation & Setup

### 1. Clone & Organize the Repository
Ensure `app.py` and all model artifact folders are placed in the root directory. Your folder structure must look like this:

```text
Main project/
│
├── app.py
├── requirements.txt
├── saved_model_XGBoost/         # (Contains .pkl models & vectorizers)
├── saved_model_BiLSTM/          # (Contains .keras models)
├── saved_model_LSTM-CNN/        # (Contains .keras models)
├── saved_model_BERT/            # (Contains .safetensors and config)
└── saved_model_ROBERTa/         # (Contains .safetensors and config)
```

### 2. Create a Virtual Environment
It is highly recommended to use a virtual environment to prevent dependency conflicts.
```bash
python -m venv suicide_env
```
Activate it:
- **Windows:** `suicide_env\Scripts\activate`
- **Mac/Linux:** `source suicide_env/bin/activate`

### 3. Install Dependencies
Install the required packages using the generated `requirements.txt`.
```bash
pip install -r requirements.txt
```
> **Note on LIME:** If you encounter issues with the XAI feature, ensure `lime` is installed: `pip install lime`.
> 
> **⚠️ Critical Note on PyTorch:** The Hugging Face transformer models (BERT & RoBERTa) were originally saved from PyTorch to `.safetensors`. To load these smoothly into TensorFlow (`from_pt=True`), your environment **must** have a CPU installation of `torch` present. This is included in the updated `requirements.txt`.

### 4. Start the Application
Run the Streamlit server from your terminal:
```bash
streamlit run app.py
```
*(Streamlit will automatically host the app locally and open a fresh browser tab at `http://localhost:8501`)*

---

## 💡 How to Use the Interface

1. **Select an Algorithm:** On the left-side Configuration panel, use the dropdown menu to select the model you wish to test (e.g., *BERT*).
2. **Input Text:** In the main section, locate the text area and type or paste the text you want to analyze.
3. **Predict:** Click the **"Predict"** button. The app will process the text through the chosen neural network or ML pipeline.
4. **Analyze the Output:** 
   - A color-coded box will immediately highlight if the text is flagged as **High Risk (Red)** or **Normal/Safe (Green)**.
   - An interactive gauge chart will show precisely how confident the algorithm is in its prediction (between 0% and 100%).
   - **Explain Prediction (XAI):** Expand the "Explain Model Prediction (XAI)" section and click **"Generate Explanation"**. A visual board will appear highlighting words in **orange** (Suicide Ideation) and **blue** (Normal) to show you *why* the model made its decision.
   - The verified **Performance Metrics** table for that specific algorithm will successfully render at the bottom of the page context.

