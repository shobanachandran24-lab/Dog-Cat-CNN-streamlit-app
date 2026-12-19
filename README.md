# 🐶🐱 Dog vs Cat Classifier

A deep learning web app that predicts whether an uploaded image is a dog or a cat.

The model is a Convolutional Neural Network (CNN) trained with TensorFlow/Keras on 100x100 RGB images. The app is built with Streamlit: upload a JPG or PNG, and it shows the prediction along with the confidence score.

🔗 **Live demo:** [Open the app](https://dog-cat-cnn-app-app-2r8iefdbfhtlzxciapg6ma.streamlit.app/)

## Features
- Upload a JPG, JPEG or PNG image
- Automatic resizing and normalization (100x100, pixel values / 255)
- Prediction with confidence percentage

## Model
- Conv2D (32 filters, 3x3) + MaxPooling
- Flatten, Dense (64, ReLU)
- Output: Dense (1, Sigmoid)
- Loss: binary cross-entropy

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Files
- app.py: Streamlit app
- dog_cat_cnn_model.keras: trained model
- Dog_Cat_CNN_Model.ipynb: training notebook
