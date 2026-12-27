"""Streamlit dashboard:  streamlit run app.py  (never trains the model)."""
import json
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras
from model import MODEL_PATH, RESULTS, load_image

st.set_page_config(page_title="Skin Cancer Detection Using CNN", page_icon=":material/biotech:", layout="wide")
st.markdown("""<style>
.block-container {max-width:1100px; padding-top:3rem;}
.hero {background:linear-gradient(120deg,#0b4f5c,#127c7a); border-radius:18px; padding:2rem 2.2rem; margin-bottom:1.5rem;}
.hero h1 {color:#fff; margin:0; padding:0; font-size:2.1rem;}
.hero p {color:#e3f4f2; margin:.6rem 0 0; max-width:60ch;}
[data-testid="stMetric"] {border:1px solid rgba(18,124,122,.35); border-top:4px solid #127c7a; border-radius:12px; padding:1rem; background:rgba(18,124,122,.06);}
[data-testid="stSidebar"] {border-right:4px solid #127c7a;}
[data-testid="stSidebar"] label {padding:.3rem 0;}
[data-testid="stFileUploaderDropzone"] {border:2px dashed #127c7a; border-radius:14px;}
[data-testid="stImage"] img {border-radius:14px;}
.stButton button {width:100%; background:#127c7a; border-color:#127c7a; color:#fff; font-weight:600;}
.stButton button:hover {background:#0b4f5c; border-color:#0b4f5c; color:#fff;}
.result {border-radius:14px; padding:1.2rem 1.4rem; margin:1rem 0; color:#fff;}
.result b {display:block; font-size:1.7rem;}
@keyframes rise {from {opacity:0; transform:translateY(16px);} to {opacity:1; transform:none;}}
@keyframes flow {0%,100% {background-position:0% 50%;} 50% {background-position:100% 50%;}}
.hero {background-size:220% 220%; animation:rise .6s ease both, flow 9s ease infinite;}
.result {animation:rise .5s ease both;}
[data-testid="stMetric"], [data-testid="stImage"] img {animation:rise .6s ease both; transition:transform .25s, box-shadow .25s;}
[data-testid="stMetric"]:hover {transform:translateY(-6px); box-shadow:0 10px 24px rgba(18,124,122,.3);}
[data-testid="stImage"] img:hover {transform:scale(1.02); box-shadow:0 10px 28px rgba(0,0,0,.25);}
[data-testid="stSidebar"] [role="radiogroup"] label {border-radius:10px; padding:.4rem .6rem; transition:background .2s, transform .2s;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background:rgba(18,124,122,.15); transform:translateX(6px);}
.stButton button {transition:transform .2s, box-shadow .2s;}
.stButton button:hover {transform:translateY(-3px); box-shadow:0 8px 18px rgba(18,124,122,.4);}
[data-testid="stFileUploaderDropzone"] {transition:background .25s;}
[data-testid="stFileUploaderDropzone"]:hover {background:rgba(18,124,122,.12);}
@media (prefers-reduced-motion:reduce) {* {animation:none !important; transition:none !important;}}
</style>""", unsafe_allow_html=True)


def hero(title, text):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)

DISCLAIMER = ("Educational university project only. This is not a medical diagnosis and cannot "
              "tell whether you have cancer. Consult a qualified dermatologist about any skin concern.")


@st.cache_resource
def get_model():
    return keras.models.load_model(MODEL_PATH)


def read_json(name):
    try:
        return json.loads((RESULTS / name).read_text())
    except (OSError, ValueError):
        return None


def show_image(name, caption):
    if (RESULTS / name).exists():
        st.image(str(RESULTS / name), caption=caption)
    else:
        st.info(f"{caption} is not available yet. Run train.py and evaluate.py.")


def home():
    hero("Skin Cancer Detection Using CNN", "A convolutional neural network that sorts dermoscopic "
         "lesion images into benign or malignant. Built for learning, not diagnosis.")
    info = read_json("dataset_info.json")
    a, b, c = st.columns(3)
    a.metric("Training images", sum(info["train"].values()) if info else "Not trained")
    b.metric("Testing images", sum(info["test"].values()) if info else "Not trained")
    c.metric("Classes", 2)
    st.subheader("Objective")
    st.write("Demonstrate image preprocessing, CNN training, evaluation and deployment.")
    st.subheader("Dataset and tools")
    st.write("Melanoma Skin Cancer Dataset (Kaggle, Hasnain Javed). Built with Python, "
             "TensorFlow/Keras, Streamlit, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn and Pillow.")


def classify():
    hero("Classify a skin image", "Upload a dermoscopic image, then press Predict.")
    st.info("Ordinary phone photos give unreliable results, because the model learned only from dermoscopic images.")
    upload = st.file_uploader("Image (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"])
    if upload is None:
        return
    try:
        pixels = load_image(upload)
        upload.seek(0)
        preview = Image.open(upload)
        preview.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        st.error("This file could not be read as an image. Upload a valid JPG or PNG.")
        return
    left, right = st.columns(2)
    left.image(preview, caption="Uploaded image")
    with right:
        if not st.button("Predict", type="primary"):
            return
        if not MODEL_PATH.exists():
            st.error("Trained model missing: models/skin_cancer_model.keras. See README.md.")
            return
        try:
            malignant = float(get_model().predict(pixels[None, ...], verbose=0)[0][0])
        except Exception as error:  # show any load/prediction problem to the user
            st.error(f"Prediction failed: {error}")
            return
        label, colour = ("Malignant", "#b3362d") if malignant >= 0.5 else ("Benign", "#1d7a4f")
        st.markdown(f'<div class="result" style="background:{colour}">Predicted class<b>{label}</b>'
                    f'Model score {max(malignant, 1 - malignant):.1%}</div>', unsafe_allow_html=True)
        a, b = st.columns(2)
        a.metric("Benign probability", f"{1 - malignant:.1%}")
        b.metric("Malignant probability", f"{malignant:.1%}")
        st.progress(malignant, text="Malignant score")
        st.caption("These are model scores, not the real chance of having cancer. "
                   "See a dermatologist about any spot that worries you.")


def dataset():
    hero("Dataset analysis", "What the model learned from.")
    info = read_json("dataset_info.json")
    if not info:
        st.info("No dataset summary yet. Run train.py.")
        return
    table = pd.DataFrame(info).T
    totals = table.sum()
    a, b, c = st.columns(3)
    a.metric("Total images used", int(totals.sum()))
    b.metric("Benign", int(totals["benign"]))
    c.metric("Malignant", int(totals["malignant"]))
    st.dataframe(table.assign(total=table.sum(axis=1)))
    st.bar_chart(table, stack=False)
    show_image("samples.png", "Sample training images")


def performance():
    hero("Model performance", "Results on images kept aside for testing.")
    metrics, history = read_json("metrics.json"), read_json("history.json")
    if metrics:
        for column, key in zip(st.columns(4), ["accuracy", "precision", "recall", "f1"]):
            column.metric(key.title() if key != "f1" else "F1 score", f"{metrics[key]:.1%}")
        st.caption(f"Measured on {metrics['test_images']} test images. Precision, recall and F1 "
                   "refer to the malignant class.")
        st.subheader("Classification report")
        st.code(metrics["report"])
        show_image("confusion_matrix.png", "Confusion matrix")
    else:
        st.info("No test results yet. Run evaluate.py.")
    if history:
        st.metric("Epochs completed", len(history["loss"]))
    show_image("accuracy_loss.png", "Training and validation curves")
    summary = RESULTS / "model_summary.txt"
    if summary.exists():
        st.subheader("Architecture")
        st.code(summary.read_text(encoding="utf-8"))


def about():
    hero("About the project", "The ideas behind the app, in plain language.")
    st.markdown("""
**Skin cancer** is the uncontrolled growth of abnormal skin cells. **Melanoma** is a serious type
that starts in pigment-producing cells. **Benign** means non-cancerous; **malignant** means cancerous.

A **CNN** slides small filters over an image. Early layers respond to edges and colours, later
layers to textures and shapes. Pooling shrinks the feature maps, and the final layer gives one
score from 0 to 1 for the malignant class.

**This project:** resize to 224 × 224 RGB, scale pixels to 0–1, run the CNN, apply a 0.5 threshold.

**Limitations:** small custom CNN, one dataset, no clinical validation, no patient information,
possible bias across skin tones and cameras, and no way to reject unrelated images.
""")


pages = {"Home": home, "Classify image": classify, "Dataset analysis": dataset,
         "Model performance": performance, "About": about}
st.sidebar.title(":material/biotech: SkinScan CNN")
icons = dict(zip(pages, [':material/home:', ':material/add_a_photo:', ':material/bar_chart:', ':material/monitoring:', ':material/info:']))
choice = st.sidebar.radio("Navigation", list(pages), format_func=lambda p: f"{icons[p]}  {p}")
st.sidebar.warning(DISCLAIMER)
pages[choice]()
