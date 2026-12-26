import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Change this to your own Hugging Face model repository
HF_REPO_ID = "YOUR_HF_USERNAME/moodlens-model"
LOCAL_DIR = Path(os.getenv("MOODLENS_MODEL_DIR", Path(__file__).parent / "MoodLens_Model"))
EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
IMAGE_TO_COMMON = {"angry": "anger", "disgust": "disgust", "fear": "fear", "happy": "joy",
                   "neutral": "neutral", "sad": "sadness", "surprise": "surprise"}


@st.cache_resource(show_spinner="Downloading models...")
def model_dir():
    if LOCAL_DIR.exists():
        return LOCAL_DIR
    return Path(snapshot_download(HF_REPO_ID))


@st.cache_resource
def load_text_model():
    path = model_dir() / "saved_emotion_model"
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).eval()
    classes = np.load(model_dir() / "classes.npy", allow_pickle=True)
    return tokenizer, model, [str(c) for c in classes]


@st.cache_resource
def load_image_model():
    folder = model_dir() / "Image_Model"
    model = tf.keras.models.load_model(folder / "cnn_baseline.keras")
    classes = np.load(folder / "emotion_classes.npy", allow_pickle=True)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return model, [str(c) for c in classes], detector


def predict_text(text):
    tokenizer, model, classes = load_text_model()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=1)[0].numpy()
    scores = dict(zip(classes, probs))
    return np.array([scores[e] for e in EMOTIONS])


def predict_image(image, already_cropped):
    model, classes, detector = load_image_model()
    gray = np.array(ImageOps.exif_transpose(image).convert("L"))
    if not already_cropped:
        faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(faces) == 0:
            return None, None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])  # largest face
        gray = gray[y:y + h, x:x + w]
    face = cv2.resize(gray, (48, 48))
    probs = model.predict(face.astype("float32").reshape(1, 48, 48, 1) / 255.0, verbose=0)[0]
    scores = {IMAGE_TO_COMMON[c]: p for c, p in zip(classes, probs)}
    return np.array([scores[e] for e in EMOTIONS]), face


def show_result(title, probs):
    best = int(np.argmax(probs))
    st.subheader(title)
    st.metric("Predicted emotion", EMOTIONS[best].title(), f"{probs[best]:.1%} confidence",
              delta_color="off")
    if probs[best] < 0.60:
        st.warning("Low confidence: the result may be uncertain.")
    st.bar_chart(pd.DataFrame({"Probability": probs}, index=EMOTIONS))


st.set_page_config(page_title="MoodLens AI", page_icon="🎭")
st.title("🎭 MoodLens AI")
st.caption("Emotion recognition from text, a face image, or both.")

text = st.text_area("Enter English text", placeholder="I am very happy today!")
upload = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])
cropped = st.checkbox("The image is already a cropped face")

if st.button("Analyze", type="primary"):
    text_probs = image_probs = None
    try:
        if text.strip():
            text_probs = predict_text(text.strip())
        if upload:
            image_probs, face = predict_image(Image.open(upload), cropped)
            if image_probs is None:
                st.error("No face found. Try a clearer photo, or tick the cropped-face box.")
            else:
                st.image(face, caption="Face used by the model", width=150)
    except (OSError, ValueError) as error:
        st.error(f"Could not load a model or file. Check HF_REPO_ID or the local model folder. Details: {error}")
        st.stop()

    if text_probs is None and image_probs is None:
        st.info("Enter some text or upload a face image.")
    if text_probs is not None and image_probs is not None:
        show_result("Combined (average fusion)", (text_probs + image_probs) / 2)
    if text_probs is not None:
        show_result("Text model (DistilBERT)", text_probs)
    if image_probs is not None:
        show_result("Image model (CNN)", image_probs)
