
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from preprocessing import FEATURES

# Chemins des fichiers
ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "random_forest.joblib"
TEST_PATH = ROOT / "data" / "test_data.csv"
RESULTS_PATH = ROOT / "results"

# Creation du dossier results
RESULTS_PATH.mkdir(parents=True, exist_ok=True)

# Chargement du modele
model = joblib.load(MODEL_PATH)

# Chargement des donnees de test
df = pd.read_csv(TEST_PATH)

X_test = df[FEATURES]
y_test = df["label"]

# Predictions
y_pred = model.predict(X_test)

# Calcul des metriques
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, average="macro"
)

recall = recall_score(
    y_test, y_pred, average="macro"
)

f1 = f1_score(
    y_test, y_pred, average="macro"
)

print("=" * 50)
print("MODEL EVALUATION - RANDOM FOREST")
print("=" * 50)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")

# Rapport de classification
report = classification_report(
    y_test,
    y_pred,
    digits=4
)

print("\nClassification Report:")
print(report)

# Sauvegarde du rapport
with open(
    RESULTS_PATH / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

# Matrice de confusion
labels = model.classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Confusion Matrix - Random Forest")
plt.xlabel("Predicted Gesture")
plt.ylabel("Actual Gesture")
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "confusion_matrix.png",
    dpi=300
)

# Graphique des metriques
metrics = {
    "Accuracy": accuracy * 100,
    "Precision": precision * 100,
    "Recall": recall * 100,
    "F1-score": f1 * 100
}

plt.figure(figsize=(9, 5))

bars = plt.bar(
    metrics.keys(),
    metrics.values(),
    color=["#2563eb", "#16a34a", "#f59e0b", "#8b5cf6"]
)

plt.ylim(0, 105)
plt.ylabel("Score (%)")
plt.title("Random Forest Performance")

for bar, value in zip(bars, metrics.values()):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "performance_metrics.png",
    dpi=300
)

# Importance des points cles
importances = model.feature_importances_

# Regrouper X, Y et Z pour chaque point
landmark_importance = importances.reshape(21, 3).sum(axis=1)

plt.figure(figsize=(12, 5))

plt.bar(
    range(21),
    landmark_importance,
    color="#2563eb"
)

plt.xticks(range(21))
plt.xlabel("Hand Landmark")
plt.ylabel("Feature Importance")
plt.title("Importance of the 21 Hand Landmarks")
plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "feature_importance.png",
    dpi=300
)

# Identification des erreurs
errors = df.loc[y_test != y_pred].copy()

errors["predicted_label"] = y_pred[y_test != y_pred]

errors.to_csv(
    RESULTS_PATH / "prediction_errors.csv",
    index=False
)

print("\nNumber of incorrect predictions:", len(errors))

if not errors.empty:
    print(errors[["label", "predicted_label"]])

print("\nEvaluation completed successfully!")
print("Results saved in:", RESULTS_PATH)

plt.close("all")
