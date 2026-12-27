"""Train the CNN once:  python train.py"""
import hashlib
import json
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from model import (CLASSES, MODEL_PATH, RESULTS, SEED, build_model, list_images,
                   load_image, make_dataset)

EPOCHS = 30  # EarlyStopping usually ends training sooner


def clean(split, seen):
    """Skip corrupted files and exact duplicates of images already used."""
    paths, labels = [], []
    for path, label in zip(*list_images(split)):
        try:
            with Image.open(path) as img:
                img.load()
            with open(path, "rb") as f:
                digest = hashlib.md5(f.read()).hexdigest()
        except (OSError, ValueError, Image.DecompressionBombError):
            print("Skipping unreadable file:", path)
            continue
        if digest not in seen:
            seen.add(digest)
            paths.append(path)
            labels.append(label)
    print(f"{split}: {len(paths)} usable images")
    return paths, labels


def main():
    keras.utils.set_random_seed(SEED)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    seen = set()
    test_paths, test_labels = clean("test", seen)  # test first: train cannot copy it
    paths, labels = clean("train", seen)
    train_p, val_p, train_y, val_y = train_test_split(
        paths, labels, test_size=0.15, stratify=labels, random_state=SEED)

    splits = {"train": (train_p, train_y), "validation": (val_p, val_y),
              "test": (test_paths, test_labels)}
    counts = {s: {c: Counter(y)[i] for i, c in enumerate(CLASSES)}
              for s, (_, y) in splits.items()}
    (RESULTS / "dataset_info.json").write_text(json.dumps(counts, indent=2))

    # Class distribution chart
    x = range(len(splits))
    for i, name in enumerate(CLASSES):
        plt.bar([v + i * 0.4 for v in x], [counts[s][name] for s in splits], 0.4, label=name)
    plt.xticks([v + 0.2 for v in x], list(splits))
    plt.ylabel("Images")
    plt.legend()
    plt.savefig(RESULTS / "class_distribution.png", dpi=120)
    plt.close()

    # Sample images, 4 per class
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for label, row in enumerate(axes):
        examples = [p for p, y in zip(train_p, train_y) if y == label][:4]
        for ax in row:
            ax.axis("off")
        for ax, path in zip(row, examples):
            ax.imshow(load_image(path).astype("uint8"))
            ax.set_title(CLASSES[label])
    fig.tight_layout()
    fig.savefig(RESULTS / "samples.png", dpi=120)
    plt.close(fig)

    weights = compute_class_weight("balanced", classes=__import__("numpy").array([0, 1]), y=train_y)
    model = build_model()
    lines = []
    model.summary(print_fn=lambda line, **_: lines.append(line))
    (RESULTS / "model_summary.txt").write_text("\n".join(lines), encoding="utf-8")

    history = model.fit(
        make_dataset(train_p, train_y, shuffle=True),
        validation_data=make_dataset(val_p, val_y),
        epochs=EPOCHS,
        class_weight={0: float(weights[0]), 1: float(weights[1])},
        callbacks=[
            keras.callbacks.EarlyStopping("val_loss", patience=6, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True),
            keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=3),
        ],
    ).history
    (RESULTS / "history.json").write_text(
        json.dumps({k: [float(v) for v in vals] for k, vals in history.items()}))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key in zip(axes, ["accuracy", "loss"]):
        epochs = range(1, len(history[key]) + 1)
        ax.plot(epochs, history[key], label="Training")
        ax.plot(epochs, history["val_" + key], label="Validation")
        ax.set(title=key.title(), xlabel="Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy_loss.png", dpi=120)
    print(f"Done. Model saved to {MODEL_PATH}. Now run: python evaluate.py")


if __name__ == "__main__":
    main()
