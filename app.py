"""Streamlit dashboard:  streamlit run app.py  (never trains the model)."""
import json
import pandas as pd
import streamlit as st
from PIL import Image
from tensorflow import keras
from model import MODEL_PATH, RESULTS, load_image

st.set_page_config(page_title="Skin Cancer Detection Using CNN", page_icon="🔬", layout="wide")
st.markdown("""<style>
[data-testid="stMetric"] {border:1px solid rgba(128,128,128,.35); border-radius:10px; padding:1rem;}
h1, h2 {letter-spacing:-0.01em;}
</style>""", unsafe_allow_html=True)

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
    st.title("Skin Cancer Detection Using CNN")
    st.write("This app uses a Convolutional Neural Network (CNN), a model that learns visual "
             "patterns, to classify dermoscopic lesion images as benign or malignant.")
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
    st.title("Classify a skin image")
    st.write("Upload a close-up **dermoscopic** image like those in the training data. Ordinary "
             "phone photos or unrelated pictures still get a score, but it is meaningless.")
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
        if malignant >= 0.5:
            st.error("Predicted class: Malignant")
        else:
            st.success("Predicted class: Benign")
        st.metric("Confidence in predicted class", f"{max(malignant, 1 - malignant):.1%}")
        a, b = st.columns(2)
        a.metric("Benign probability", f"{1 - malignant:.1%}")
        b.metric("Malignant probability", f"{malignant:.1%}")
        st.progress(malignant, text="Malignant score")
        st.caption("These are model scores, not the real chance of having cancer.")


def dataset():
    st.title("Dataset analysis")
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
    st.title("CNN model performance")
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
    st.title("About the project")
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
choice = st.sidebar.radio("Navigation", list(pages))
st.sidebar.warning(DISCLAIMER)
pages[choice]()
