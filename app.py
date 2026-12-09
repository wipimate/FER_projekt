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
def load_model_and_classes():
    import tensorflow as tf

    model = tf.keras.models.load_model("fer_model.keras")
    with open("class_names.json") as f:
        class_names = json.load(f)
    return model, class_names


@st.cache_resource
def load_detector():
    """Visszaad egy ((típus, objektum), állapotüzenet) párt.
    Először az OpenCV Haar-detektort próbálja, ha az nem elérhető, a scikit-image LBP detektorát."""
    notes = []
    try:
        import cv2

        ver = getattr(cv2, "__version__", "?")
        if hasattr(cv2, "CascadeClassifier"):
            c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            if not c.empty():
                return ("opencv", c), f"OpenCV {ver} (Haar cascade)"
            notes.append(f"az OpenCV {ver} cascade fájlja nem tölthető be")
        else:
            notes.append(f"az OpenCV {ver} nem tartalmaz CascadeClassifier-t")
    except Exception as e:
        notes.append(f"OpenCV hiba: {e}")

    try:
        from skimage import data
        from skimage.feature import Cascade

        return ("skimage", Cascade(data.lbp_frontal_face_cascade_filename())), \
            "scikit-image (LBP cascade); " + "; ".join(notes)
    except Exception as e:
        notes.append(f"scikit-image hiba: {e}")
    return (None, None), "nincs arcdetektor: " + "; ".join(notes)


def detect_faces(detector, gray_img):
    """Megkeresi a legnagyobb arcot. A nagy képet a kereséshez lekicsinyíti, a dobozt visszaskálázza."""
    kind, obj = detector
    if kind is None:
        return []
    w0, h0 = gray_img.size
    scale = min(1.0, 640 / max(w0, h0))
    small = gray_img.resize((max(1, int(w0 * scale)), max(1, int(h0 * scale)))) if scale < 1 else gray_img
    sw, sh = small.size
    arr = np.array(small)
    min_face = max(40, int(0.12 * min(sw, sh)))

    if kind == "opencv":
        faces = obj.detectMultiScale(arr, scaleFactor=1.1, minNeighbors=4, minSize=(min_face, min_face))
        raw = [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]
    else:
        found = obj.detect_multi_scale(img=arr, scale_factor=1.2, step_ratio=1,
                                       min_size=(min_face, min_face), max_size=(sw, sh))
        raw = [(int(d["c"]), int(d["r"]), int(d["width"]), int(d["height"])) for d in found]
    if not raw:
        return []

    x, y, w, h = max(raw, key=lambda b: b[2] * b[3])   # a legnagyobb arc (a hamis találatok általában kicsik)
    pad = int(0.1 * w)   # a FER képei homlokot és állat is tartalmaznak
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(sw, x + w + pad), min(sh, y + h + pad)
    return [(int(x0 / scale), int(y0 / scale), int((x1 - x0) / scale), int((y1 - y0) / scale))]


def center_square(w, h, frac=1.0):
    s = int(min(w, h) * frac)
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

model, class_names = load_model_and_classes()
detector, det_status = load_detector()

if detector[0] is None:
    st.error(f"Arcdetektálás: {det_status}")
else:
    st.caption(f"Arcdetektálás: {det_status}")

if st.sidebar.button("Arcdetektor újratöltése"):
    load_detector.clear()
    st.rerun()

mode = st.radio("Kép forrása", ["Kamera", "Fájl feltöltése"], horizontal=True)
use_center = st.checkbox("Ha nem talál arcot, a kép közepét használja", value=True)
crop_pct = st.slider("Középső kivágás mérete (%)", 30, 100, 60,
                     help="Csak akkor számít, ha nincs automatikus arcdetektálás vagy nem talált arcot.")

if mode == "Kamera":
    src = st.camera_input("Készíts egy képet")
else:
    src = st.file_uploader("Válassz képet", type=["jpg", "jpeg", "png"])

if src is not None:
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    gray = img.convert("L")

    boxes = detect_faces(detector, gray)
    fallback = False
    if len(boxes) == 0 and use_center:
        boxes = [center_square(*gray.size, crop_pct / 100)]
        fallback = True
        if detector[0] is not None:
            st.info("Az arcdetektor nem talált arcot, ezért a kép közepét használtam.")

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
            draw.rectangle([x, y, x + w, y + h], outline=(0, 200, 0), width=max(3, w // 60))
            draw.text((x + 6, y + 6), f"{class_names[top]} {probs[top]:.0%}",
                      fill=(0, 255, 0), font=get_font(max(16, w // 8)))
        st.image(annotated, use_container_width=True)

        for i, (probs, (x, y, w, h)) in enumerate(zip(results, boxes), 1):
            top = int(np.argmax(probs))
            st.subheader(f"{i}. arc: {HU.get(class_names[top], class_names[top])} ({probs[top]:.0%})")
            seen = gray.crop((x, y, x + w, y + h)).resize((48, 48), Image.LANCZOS).resize((144, 144), Image.NEAREST)
            st.image(seen, caption="Amit a modell lát (48×48)")
            df = pd.DataFrame({"valószínűség": probs}, index=[HU.get(c, c) for c in class_names])
            st.bar_chart(df)
