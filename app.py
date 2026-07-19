import streamlit as st
import numpy as np
import pandas as pd
import re
import os
import joblib
import pickle
import tensorflow as tf
from transformers import AutoTokenizer, TFAutoModelForSequenceClassification
import plotly.graph_objects as go
from tensorflow.keras.preprocessing.sequence import pad_sequences
from lime.lime_text import LimeTextExplainer
import streamlit.components.v1 as components

# Set page layout
st.set_page_config(page_title="Suicide Ideation Detection", layout="wide", page_icon="🧠")

# 1. Hard-coded Model Performance Data (Classification Reports)
# Feel free to update these metric values with your actual training results.
MODEL_PERFORMANCE = {
    "XGBoost": {"Accuracy": 0.8914, "Precision": 0.92, "Recall": 0.85, "F1-Score": 0.89},
    "BiLSTM": {"Accuracy": 0.9364, "Precision": 0.97, "Recall": 0.90, "F1-Score": 0.93},
    "LSTM-CNN": {"Accuracy": 0.9652, "Precision": 0.96, "Recall": 0.97, "F1-Score": 0.97},
    "BERT": {"Accuracy": 0.9736, "Precision": 0.97, "Recall": 0.97, "F1-Score": 0.97},
    "RoBERTa": {"Accuracy": 0.8864, "Precision": 0.88, "Recall": 0.89, "F1-Score": 0.89}
}

# 2. Advanced Caching to Load Models Once
@st.cache_resource
def load_models():
    """
    Loads machine learning and deep learning models.
    Wraps each loading block in try-except so the UI still runs even if a model file is missing.
    """
    models = {}
    tokenizers = {}
    
    # XGBoost
    try:
        # Assuming the model is saved with joblib/pickle inside the folder
        xgb_path = os.path.join('saved_model_XGBoost', 'xgboost_model.pkl')
        tfidf_path = os.path.join('saved_model_XGBoost', 'tfidf_vectorizer.pkl')
        if os.path.exists(xgb_path):
            models['XGBoost'] = joblib.load(xgb_path)
        if os.path.exists(tfidf_path):
            tokenizers['XGBoost'] = joblib.load(tfidf_path) # Storing vectorizer in tokenizers dict
    except Exception as e:
        print(f"Error loading XGBoost: {e}")

    # BiLSTM
    try:
        models['BiLSTM'] = tf.keras.models.load_model('saved_model_BiLSTM/suicide_bilstm_model.keras')
        tok_path = os.path.join('saved_model_BiLSTM', 'tokenizer.pkl')
        if os.path.exists(tok_path):
            with open(tok_path, 'rb') as f:
                tokenizers['BiLSTM'] = pickle.load(f)
    except Exception as e:
        print(f"Error loading BiLSTM: {e}")

    # LSTM-CNN
    try:
        models['LSTM-CNN'] = tf.keras.models.load_model('saved_model_LSTM-CNN/suicide_lstm_cnn_model.keras')
        tok_path = os.path.join('saved_model_LSTM-CNN', 'tokenizer.pkl')
        if os.path.exists(tok_path):
            with open(tok_path, 'rb') as f:
                tokenizers['LSTM-CNN'] = pickle.load(f)
    except Exception as e:
        print(f"Error loading LSTM-CNN: {e}")

    # BERT
    try:
        # Since tokenizer isn't locally saved, fallback to 'bert-base-uncased'.
        # Load PT weights from safetensors with from_pt=True
        try:
            tokenizers['BERT'] = AutoTokenizer.from_pretrained('saved_model_BERT')
        except:
            tokenizers['BERT'] = AutoTokenizer.from_pretrained('bert-base-uncased')
            
        models['BERT'] = TFAutoModelForSequenceClassification.from_pretrained('saved_model_BERT', from_pt=True)
    except Exception as e:
        print(f"Error loading BERT: {e}")

    # RoBERTa
    try:
        # Since tokenizer isn't locally saved, fallback to 'roberta-base'.
        try:
            tokenizers['RoBERTa'] = AutoTokenizer.from_pretrained('saved_model_ROBERTa')
        except:
            tokenizers['RoBERTa'] = AutoTokenizer.from_pretrained('roberta-base')
            
        models['RoBERTa'] = TFAutoModelForSequenceClassification.from_pretrained('saved_model_ROBERTa', from_pt=True)
    except Exception as e:
        print(f"Error loading RoBERTa: {e}")

    return models, tokenizers

# Load models into memory
MODELS, TOKENIZERS = load_models()

# 3. Text Cleaning Function
def clean_text(text):
    """
    Applies regex cleaning (e.g., lowercase, remove URLs, special characters).
    Should match the logic used during data preprocessing for training.
    """
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE) # URL removal
    text = re.sub(r'\@\w+|\#', '', text) # Mentions & Hashtags removal
    text = re.sub(r'[^a-zA-Z\s]', '', text) # Keep only alphabetic characters and spaces
    text = text.strip()
    return text

# 4. Conditional Preprocessing and Prediction Logic
def predict_suicide_ideation(text, model_name):
    """
    Handles model-specific preprocessing and makes predictions.
    Returns: probability of suicide (float) or None if model isn't loaded/ready.
    """
    # Base cleaning always applies
    cleaned_txt = clean_text(text)
    
    if model_name not in MODELS:
        st.warning(f"{model_name} model files not found. Please ensure the model directory exists!")
        return None
        
    try:
        if model_name == "XGBoost":
            vectorizer = TOKENIZERS.get("XGBoost")
            if not vectorizer:
                st.warning("TF-IDF Vectorizer not found for XGBoost.")
                return None
                
            # Transform text using TF-IDF
            transformed_text = vectorizer.transform([cleaned_txt])
            model = MODELS[model_name]
            
            # predict_proba returns array like [[prob_class_0, prob_class_1]]
            probabilities = model.predict_proba(transformed_text)
            prob_suicide = float(probabilities[0][1])  # Assuming class 1 = Suicide
            
        elif model_name in ["BiLSTM", "LSTM-CNN"]:
            tokenizer = TOKENIZERS.get(model_name)
            if not tokenizer:
                st.warning(f"Keras Tokenizer not found for {model_name}.")
                return None
                
            # Model-specific max lengths
            max_len = 512 if model_name == "BiLSTM" else 384
            
            # Sequence padding
            sequences = tokenizer.texts_to_sequences([cleaned_txt])
            padded_sequences = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')
            
            model = MODELS[model_name]
            prediction = model.predict(padded_sequences)
            # Typically binary crossentropy results in a single output node with sigmoid activation
            prob_suicide = float(prediction[0][0])
            
        elif model_name in ["BERT", "RoBERTa"]:
            tokenizer = TOKENIZERS.get(model_name)
            model = MODELS[model_name]
            
            # Hugging Face tokenization
            inputs = tokenizer(
                cleaned_txt,
                return_tensors='tf',
                truncation=True,
                padding=True,
                max_length=512
            )
            
            # Model inference
            outputs = model(inputs)
            logits = outputs.logits
            probabilities = tf.nn.softmax(logits, axis=-1)
            # Assuming labels mapping: 1 = Suicide, 0 = Non-Suicide
            prob_suicide = float(probabilities.numpy()[0][1])

        return prob_suicide
        
    except Exception as e:
        st.error(f"Prediction failed with {model_name}: {str(e)}")
        return None

def silent_predict_suicide_ideation(text, model_name):
    """
    Same as predict_suicide_ideation but without any Streamlit UI (st.*) calls.
    Used for background tasks like LIME to avoid UI clutter or hangs.
    """
    cleaned_txt = clean_text(text)
    if model_name not in MODELS:
        return None
        
    try:
        if model_name == "XGBoost":
            vectorizer = TOKENIZERS.get("XGBoost")
            if not vectorizer: return None
            transformed_test = vectorizer.transform([cleaned_txt])
            probabilities = MODELS[model_name].predict_proba(transformed_test)
            return float(probabilities[0][1])
            
        elif model_name in ["BiLSTM", "LSTM-CNN"]:
            tokenizer = TOKENIZERS.get(model_name)
            if not tokenizer: return None
            max_len = 512 if model_name == "BiLSTM" else 384
            sequences = tokenizer.texts_to_sequences([cleaned_txt])
            padded = pad_sequences(sequences, maxlen=max_len, padding='post', truncating='post')
            prediction = MODELS[model_name].predict(padded, verbose=0) # verbose=0 to avoid console spam
            return float(prediction[0][0])
            
        elif model_name in ["BERT", "RoBERTa"]:
            tokenizer = TOKENIZERS.get(model_name)
            inputs = tokenizer(cleaned_txt, return_tensors='tf', truncation=True, padding=True, max_length=512)
            outputs = MODELS[model_name](inputs)
            probabilities = tf.nn.softmax(outputs.logits, axis=-1)
            return float(probabilities.numpy()[0][1])
    except:
        return None
    return None

def get_lime_predict_proba(model_name):
    """
    Returns a function that takes a list of strings and returns a (N, 2) array of probabilities.
    Required format for LIME.
    """
    def predict_proba_fn(texts):
        probs = []
        for text in texts:
            # Use the silent version to avoid Streamlit UI issues during LIME's many calls
            p = silent_predict_suicide_ideation(text, model_name)
            if p is None:
                probs.append([0.5, 0.5])
            else:
                probs.append([1 - p, p])
        return np.array(probs)
    return predict_proba_fn

# ==========================================
# UI LAYOUT
# ==========================================

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Dropdown for selecting Algorithm
    selected_model = st.selectbox(
        "Select Algorithm",
        ("XGBoost", "BiLSTM", "LSTM-CNN", "BERT", "RoBERTa")
    )

# Main Page Design
st.title("🧠 Suicide Ideation Detection")
st.markdown("""
This system analyzes text using advanced NLP algorithms to determine if it displays signs of suicide ideation. 
*Disclaimer: This is an AI tool and should not replace professional mental health assessment.*
""")

# Text Area Input
user_input = st.text_area(
    "Enter social media post or text here:", 
    height=200, 
    placeholder="Type the text you want to analyze..."
)

# CTA Button
# CTA Button
if st.button("Predict", type="primary", use_container_width=True):
    # Error handling for empty input
    if not user_input or not user_input.strip():
        st.error("Text input cannot be empty! Please provide some text to analyze.")
    else:
        with st.spinner(f"Analyzing text using {selected_model}..."):
            probability = predict_suicide_ideation(user_input, selected_model)
            # Store results in session state to persist through other button clicks (like XAI)
            st.session_state['last_prediction'] = {
                'text': user_input,
                'model': selected_model,
                'probability': probability
            }

# Render results if they exist in session state
if 'last_prediction' in st.session_state:
    pred = st.session_state['last_prediction']
    probability = pred['probability']
    selected_model = pred['model']
    current_input = pred['text']
            
    if probability is not None:
        # Threshold determination
        threshold = 0.5
        is_suicidal = probability >= threshold
        
        st.markdown("---")
        st.subheader("📝 Analysis Results")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # 1. Output the Label highlight box
            if is_suicidal:
                st.markdown(
                    '''
                    <div style="background-color: #ffe6e6; padding: 30px; border-radius: 10px; border: 2px solid #ff4d4d; color: #cc0000; text-align: center; box-shadow: 2px 2px 5px rgba(0,0,0,0.1);">
                        <h2 style="margin:0;">🚨 SUICIDE IDEATION DETECTED</h2>
                        <p style="margin-top:10px; font-size:16px;">This text contains potential high-risk content.</p>
                    </div>
                    ''', 
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '''
                    <div style="background-color: #e6ffe6; padding: 30px; border-radius: 10px; border: 2px solid #2eb82e; color: #1f7a1f; text-align: center; box-shadow: 2px 2px 5px rgba(0,0,0,0.1);">
                        <h2 style="margin:0;">✅ NO SUICIDE IDEATION DETECTED</h2>
                        <p style="margin-top:10px; font-size:16px;">This text appears to be normal or non-risk content.</p>
                    </div>
                    ''', 
                    unsafe_allow_html=True
                )
        
        with col2:
            # 2. Probability Gauge Chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                number={'suffix': "%", 'valueformat': ".1f"},
                title={'text': f"Confidence Score"},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': "#ff4d4d" if is_suicidal else "#2eb82e"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 50], 'color': '#e6ffe6'},
                        {'range': [50, 100], 'color': '#ffe6e6'}
                    ],
                    'threshold': {
                        'line': {'color': "black", 'width': 3},
                        'thickness': 0.75,
                        'value': threshold * 100
                    }
                }
            ))
            
            fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)
            
        st.caption(f"*The {selected_model} model predicted a {(probability*100):.2f}% probability that the text belongs to the 'Suicide Ideation' class.*")
        
        # --- LIME EXPLANATION SECTION ---
        st.markdown("---")
        with st.expander("🔍 Explain Model Prediction (XAI)"):
            st.write("LIME (Local Interpretable Model-agnostic Explanations) helps you see which words influenced the AI.")
            
            if st.button("Generate Explanation", key="lime_btn"):
                with st.spinner("Analyzing word importance... this takes a few seconds."):
                    try:
                        explainer = LimeTextExplainer(class_names=['Normal', 'Suicide Ideation'])
                        predict_fn = get_lime_predict_proba(selected_model)
                        
                        exp = explainer.explain_instance(
                            current_input, # Use the input that generated this specific result
                            predict_fn, 
                            num_features=20, 
                            num_samples=200 
                        )
                        
                        # Store explanation in session state to avoid recalculating if user clicks other things
                        st.session_state['last_explanation'] = exp.as_html()
                    except Exception as e:
                        st.error(f"Failed to generate explanation: {str(e)}")
            
            # Show explanation if it exists
            if 'last_explanation' in st.session_state:
                # Wrap the LIME HTML in a white background container to ensure visibility in dark mode
                html_content = f"""
                <div style="background-color: white; padding: 20px; border-radius: 10px;">
                    {st.session_state['last_explanation']}
                </div>
                """
                components.html(html_content, height=800, scrolling=True)
                st.info("The words highlighted in orange contribute to 'Suicide Ideation', while those in blue contribute to 'Normal'.")
        
        st.markdown("---")
        st.subheader(f"📊 {selected_model} Evaluation Metrics")
        metrics = MODEL_PERFORMANCE[selected_model]
        
        # Render table nicely
        df_metrics = pd.DataFrame(metrics.items(), columns=["Metric", "Score"])
        df_metrics["Score"] = df_metrics["Score"].apply(lambda x: f"{x:.4f}")
        st.table(df_metrics.set_index("Metric"))

#  I've been feeling incredibly down lately, and thoughts of self-harm keep creeping in.