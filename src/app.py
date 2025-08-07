import streamlit as st
import joblib
import gensim
import numpy as np
import json
import os
from preprocessing import clean_text


@st.cache_resource
def load_model_and_w2v():
    model_path = "models/lightgbm_model.pkl"
    w2v_path = "models/word2vec.model"
    categories_path = "models/categories.json"

    if not os.path.exists(model_path) or not os.path.exists(w2v_path) or not os.path.exists(categories_path):
        st.error("❌ Model files not found. Please check the models/ folder.")
        return None, None, None

    model = joblib.load(model_path)
    w2v_model = gensim.models.Word2Vec.load(w2v_path)
    with open(categories_path, "r", encoding="utf-8") as f:
        categories = json.load(f)

    return model, w2v_model, categories


def document_vector(doc, model):
    doc = [word for word in doc if word in model.wv.key_to_index]
    return np.mean(model.wv[doc], axis=0) if doc else np.zeros(model.vector_size)


def main():
    st.set_page_config(page_title="News Category Classifier", layout="centered")
    
    st.title("📰 News Category Classifier")
    
    st.markdown("""
    This application classifies news articles into 4 categories: **Politics**, **Sports**, **Technology**, and **Health**.
    """)

    model, w2v_model, categories = load_model_and_w2v()
    
    if model is None or w2v_model is None or categories is None:
        st.stop()
    
    user_input = st.text_area(
        "Enter your news text here:",
        height=200,
        placeholder="Example: The football team won the last match..."
    )

    if st.button("🔍 Classify"):
        if not user_input.strip():
            st.warning("Please enter some text.")
            return

        with st.spinner("Analyzing..."):
            cleaned = clean_text(user_input)
            tokens = cleaned.split()
            vector = document_vector(tokens, w2v_model)

            try:
                prediction = model.predict([vector])[0]
                probs = model.predict_proba([vector])[0]
            except Exception as e:
                st.error(f"Error during prediction: {e}")
                return

            # Get the predicted category
            actual_prediction = prediction
            label = categories.get(str(actual_prediction), f"Unknown (Label {actual_prediction})")
            
            # Display result
            st.success(f"🏷️ **Predicted Category**: {label}")
            
            # Show confidence
            max_prob = max(probs)
            confidence = "High" if max_prob > 0.8 else "Medium" if max_prob > 0.6 else "Low"
            st.info(f"**Confidence**: {confidence} ({max_prob:.2%})")

    # Sidebar
    with st.sidebar:
        st.markdown("## ⚙️ Settings")
        
        if st.button("🔁 Reload Model"):
            st.cache_resource.clear()
            st.experimental_rerun()
        
        st.markdown("---")
        st.markdown("### 📊 Model Info")
        st.markdown("""
        - **Model**: LightGBM
        - **Embedding**: Word2Vec
        - **Categories**: 4
        """)
        
        st.markdown("---")
        st.markdown("### 🎯 Categories")
        for cat_id, cat_name in categories.items():
            st.markdown(f"**{cat_id}**: {cat_name}")


if __name__ == "__main__":
    main()
