"""Test the saved model on data/test:  python evaluate.py"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from tensorflow import keras
from model import CLASSES, MODEL_PATH, RESULTS, list_images, make_dataset


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found. Run python train.py first.")
    RESULTS.mkdir(exist_ok=True)
    paths, labels = list_images("test")
    model = keras.models.load_model(MODEL_PATH)
    predicted = (model.predict(make_dataset(paths, labels)).ravel() >= 0.5).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predicted, average="binary", zero_division=0)
    report = classification_report(labels, predicted, target_names=CLASSES, zero_division=0)
    metrics = {"accuracy": accuracy_score(labels, predicted), "precision": precision,
               "recall": recall, "f1": f1, "report": report, "test_images": len(labels)}
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(report)

    sns.heatmap(confusion_matrix(labels, predicted, labels=[0, 1]), annot=True, fmt="d",
                cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(RESULTS / "confusion_matrix.png", dpi=120)


if __name__ == "__main__":
    main()
