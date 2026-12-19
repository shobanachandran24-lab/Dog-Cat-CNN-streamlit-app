import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model


# Load the saved model once (not on every interaction)
@st.cache_resource
def load_cnn_model():
    return load_model("dog_cat_cnn_model.keras")


model = load_cnn_model()

# App title
st.title("Dog vs Cat Classifier")
st.write("Upload an image and the CNN model will predict whether it is a dog or a cat.")

# User input
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Convert to RGB so PNGs with transparency / grayscale images also work
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    # Preprocess: same steps as the notebook (100x100x3, pixel values / 255)
    img_resized = image.resize((100, 100))
    img_array = np.array(img_resized) / 255.0
    img_array = img_array.reshape(1, 100, 100, 3)  # batch of 1 image

    # Prediction
    prediction = model.predict(img_array)
    score = float(prediction[0][0])  # sigmoid output between 0 and 1

    # Output (notebook rule: <= 0.5 is Dog, > 0.5 is Cat)
    st.subheader("Prediction Result")
    if score <= 0.5:
        st.write("🐶 Dog")
        confidence = 1 - score
    else:
        st.write("🐱 Cat")
        confidence = score

    st.subheader("Prediction Probability")
    st.write(f"Confidence: {confidence:.2%}")
    st.progress(confidence)
