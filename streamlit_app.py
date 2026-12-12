from pathlib import Path

import streamlit as st
from fastai.vision.all import load_learner, PILImage

MODEL_PATH = Path(__file__).parent / "export.pkl"


@st.cache_resource
def load_model():
    return load_learner(MODEL_PATH, cpu=True)


learn = load_model()

st.title("Классификатор медведей")
st.write("Гризли, чёрный медведь или плюшевый мишка.")

file = st.file_uploader("Загрузите фото", type=["jpg", "jpeg", "png"])

if file is not None:
    img = PILImage.create(file)
    st.image(img.to_thumb(400))
    pred, idx, probs = learn.predict(img)
    st.write(f"Это: **{pred}**, уверенность {probs[idx]:.1%}")
