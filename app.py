import json

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

st.set_page_config(page_title="Arckifejezés-felismerő", page_icon="🙂")

HU = {
    "angry": "😠 dühös", "disgust": "🤢 undorodó", "fear": "😨 félő", "happy": "😄 boldog",
    "neutral": "😐 semleges", "sad": "😢 szomorú", "surprise": "😲 meglepett",
}


@st.cache_resource
def load_assets():
    import tensorflow as tf

    model = tf.keras.models.load_model("fer_model.keras")
    with open("class_names.json") as f:
        class_names = json.load(f)

    # Az arcdetektálás opcionális: ha az OpenCV hibás vagy hiányzik, az app akkor is működik.
    cascade = None
    try:
        import cv2

        c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if not c.empty():
            cascade = c
    except Exception:
        cascade = None
    return model, class_names, cascade


def detect_faces(cascade, gray_img):
    if cascade is None:
        return []
    faces = cascade.detectMultiScale(np.array(gray_img), scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    return [tuple(map(int, f)) for f in faces]


def center_square(w, h):
    s = min(w, h)
    return ((w - s) // 2, (h - s) // 2, s, s)


def predict_face(model, gray_img, box):
    x, y, w, h = box
    face = gray_img.crop((x, y, x + w, y + h)).resize((48, 48), Image.LANCZOS)
    batch = np.array(face, dtype="float32")[None, :, :, None]   # a normalizálást a modell végzi
    return model.predict(batch, verbose=0)[0]


def get_font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


st.title("🙂 Arckifejezés-felismerő")
st.caption("FER-2013 adathalmazon tanított CNN modell · Bevezetés a gépi tanulásba")

model, class_names, cascade = load_assets()

st.sidebar.write("Arcdetektálás:", "OpenCV (Haar cascade)" if cascade is not None else "nincs, a kép közepét használja")

mode = st.radio("Kép forrása", ["Kamera", "Fájl feltöltése"], horizontal=True)
use_center = st.checkbox("Ha nem talál arcot, a kép közepét használja", value=True)

if mode == "Kamera":
    src = st.camera_input("Készíts egy képet")
else:
    src = st.file_uploader("Válassz képet", type=["jpg", "jpeg", "png"])

if src is not None:
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    gray = img.convert("L")

    boxes = detect_faces(cascade, gray)
    if len(boxes) == 0 and use_center:
        boxes = [center_square(*gray.size)]

    if len(boxes) == 0:
        st.warning("Nem találtam arcot a képen. Próbáld közelebbről, jobb megvilágítással.")
        st.image(img, use_container_width=True)
    else:
        annotated = img.copy()
        draw = ImageDraw.Draw(annotated)
        results = []
        for (x, y, w, h) in boxes:
            probs = predict_face(model, gray, (x, y, w, h))
            top = int(np.argmax(probs))
            results.append(probs)
            draw.rectangle([x, y, x + w, y + h], outline=(0, 200, 0), width=4)
            draw.text((x + 6, y + 6), f"{class_names[top]} {probs[top]:.0%}",
                      fill=(0, 255, 0), font=get_font(max(16, w // 8)))
        st.image(annotated, use_container_width=True)

        for i, probs in enumerate(results, 1):
            top = int(np.argmax(probs))
            st.subheader(f"{i}. arc: {HU.get(class_names[top], class_names[top])} ({probs[top]:.0%})")
            df = pd.DataFrame({"valószínűség": probs}, index=[HU.get(c, c) for c in class_names])
            st.bar_chart(df)
