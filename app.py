import streamlit as st
import numpy as np
from PIL import Image
import os
import tempfile
from model import predict_image, load_saved_model

# Page config
st.set_page_config(page_title="Cats & Dogs", page_icon="🐱🐶", layout="centered")

# Beautiful styles
st.markdown("""
<style>
    .title { text-align: center; color: #2E86AB; font-size: 2.5rem; font-weight: bold; }
    .subtitle { text-align: center; color: #A23B72; margin-bottom: 2rem; }
    .box { padding: 1.5rem; border-radius: 10px; border: 2px solid #2E86AB; background-color: #f0f4f8; text-align: center; margin: 1rem 0; }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title'>🐱 🐶 Cats vs Dogs Classifier</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>SVM & HOG Image Classification</div>", unsafe_allow_html=True)

# Load model
try:
    clf, scaler = load_saved_model()
    loaded = True
except Exception as e:
    st.error("Model files not found. Please train first.")
    loaded = False

if loaded:
    uploaded = st.file_uploader("Upload an image of a Cat or Dog", type=["jpg", "jpeg", "png"])
    
    if uploaded is not None:
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(uploaded, use_container_width=True)
            
        with col2:
            with st.spinner("Analyzing image..."):
                # Save temp file
                fd, path = tempfile.mkstemp(suffix=".jpg")
                try:
                    with os.fdopen(fd, 'wb') as tmp:
                        tmp.write(uploaded.getvalue())
                    
                    res = predict_image(path, clf, scaler)
                finally:
                    try:
                        os.unlink(path)
                    except:
                        pass
            
            if res:
                emoji = "🐱" if res["class_name"] == "Cat" else "🐶"
                st.markdown(f"""
                <div class='box'>
                    <h1>{emoji}</h1>
                    <h2 style='color: #2E86AB;'>{res['class_name'].upper()}</h2>
                    <h3>{res['confidence']:.2f}% Confidence</h3>
                </div>
                """, unsafe_allow_html=True)
                
                # Progress bars
                st.write("**Probabilities:**")
                st.progress(res['cat_probability'] / 100, text=f"Cat: {res['cat_probability']:.1f}%")
                st.progress(res['dog_probability'] / 100, text=f"Dog: {res['dog_probability']:.1f}%")
            else:
                st.error("Failed to process image.")
