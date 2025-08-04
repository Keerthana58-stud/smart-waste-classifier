import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Load the trained model
MODEL_PATH = "waste_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Define class names (make sure this matches the order used during training)
class_names = ['battery','biologic','cardboard','clothes','glass','metal','paper','plastic','shoes','trash']

# Streamlit UI
st.set_page_config(page_title="Smart Waste Classifier", layout="centered")
st.title("🗑️ Smart Waste Classifier")
st.markdown("Upload an image of waste to classify it into the correct category.")

uploaded_file = st.file_uploader("Choose a waste image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess the image
    image = image.resize((128, 128))
    img_array = np.array(image) / 255.0  # Normalize to 0-1
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

    # Make prediction
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions)

    # Check if index is within class list bounds
    if predicted_index < len(class_names):
        predicted_label = class_names[predicted_index]
        st.success(f"🔍 Predicted Class: **{predicted_label.upper()}**")
    else:
        st.error("Prediction index is out of range. Please check your class_names list.")
