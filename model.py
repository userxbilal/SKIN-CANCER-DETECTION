"""Shared settings, image preprocessing and the CNN. Used by every script."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "skin_cancer_model.keras"
RESULTS = ROOT / "results"
IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42
CLASSES = ["benign", "malignant"]  # label 0, label 1
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def load_image(source):
    """Turn a path or uploaded file into a 224x224 RGB array (values 0-255)."""
    with Image.open(source) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.float32)


def list_images(split):
    """Return (paths, labels) for data/<split>/benign and malignant."""
    paths, labels = [], []
    for label, name in enumerate(CLASSES):
        folder = DATA_DIR / split / name
        files = sorted(p for p in folder.glob("*") if p.suffix.lower() in EXTENSIONS)
        if not files:
            raise FileNotFoundError(f"No images found in {folder}. See README.md.")
        paths += [str(p) for p in files]
        labels += [label] * len(files)
    return paths, labels


def make_dataset(paths, labels, shuffle=False):
    """Stream images from disk in batches, using load_image for each one."""
    import tensorflow as tf

    def read(path, label):
        image = tf.numpy_function(lambda p: load_image(p.decode()), [path], tf.float32)
        image.set_shape((IMG_SIZE, IMG_SIZE, 3))
        return image, label

    ds = tf.data.Dataset.from_tensor_slices((paths, np.array(labels, np.float32)))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=SEED)
    return ds.map(read, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def build_model():
    """A small CNN. Augmentation layers are active only during training."""
    model = keras.Sequential([keras.Input((IMG_SIZE, IMG_SIZE, 3))], name="skin_cnn")
    model.add(layers.Rescaling(1.0 / 255))  # pixels 0-255 -> 0-1
    for augment in (layers.RandomFlip("horizontal", seed=SEED),
                    layers.RandomRotation(0.08, seed=SEED),
                    layers.RandomZoom(0.1, seed=SEED),
                    layers.RandomTranslation(0.08, 0.08, seed=SEED)):
        model.add(augment)
    for filters in (32, 64, 128, 128):
        model.add(layers.Conv2D(filters, 3, padding="same", activation="relu"))
        model.add(layers.MaxPooling2D())
    model.add(layers.GlobalAveragePooling2D())
    model.add(layers.Dense(128, activation="relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(1, activation="sigmoid"))  # probability of malignant
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.Precision(name="precision"),
                           keras.metrics.Recall(name="recall")])
    return model
