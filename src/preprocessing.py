
import numpy as np
import pandas as pd
from pathlib import Path

# Chemins des fichiers
ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = ROOT / "data" / "gestures.csv"
OUTPUT_PATH = ROOT / "data" / "gestures_processed.csv"

# Colonnes des points cles
FEATURES = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]


def normalize_landmarks(landmarks):
    """
    Normaliser les 21 points cles de la main.
    Entree : 63 coordonnees.
    Sortie : 63 coordonnees normalisees.
    """

    points = np.array(
        landmarks, dtype=np.float64
    ).reshape(21, 3)

    # Translation : poignet comme origine
    points = points - points[0].copy()

    # Calcul de la distance maximale
    distances = np.linalg.norm(points, axis=1)
    max_distance = np.max(distances)

    # Normalisation de la taille
    if max_distance > 1e-8:
        points = points / max_distance

    return points.flatten()


def preprocess_dataset():

    # Chargement du dataset
    df = pd.read_csv(INPUT_PATH)

    print("Original dataset:", df.shape)

    # Verification des valeurs manquantes
    print("Missing values:", df.isnull().sum().sum())

    # Conversion des coordonnees en valeurs numeriques
    df[FEATURES] = df[FEATURES].apply(
        pd.to_numeric, errors="coerce"
    )

    # Suppression des valeurs invalides
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    # Suppression des doublons
    duplicates = df.duplicated().sum()
    print("Duplicates:", duplicates)

    df = df.drop_duplicates().reset_index(drop=True)

    # Suppression des mains de taille nulle
    raw = df[FEATURES].to_numpy().reshape(-1, 21, 3)
    distances = np.linalg.norm(
        raw - raw[:, :1, :], axis=2
    )

    df = df.loc[
        distances.max(axis=1) > 1e-8
    ].reset_index(drop=True)

    # Normalisation des coordonnees
    normalized_data = np.array([
        normalize_landmarks(row)
        for row in df[FEATURES].to_numpy()
    ])

    # Creation du nouveau dataset
    processed_df = pd.DataFrame(
        normalized_data,
        columns=FEATURES
    )

    processed_df.insert(0, "label", df["label"])

    # Sauvegarde
    processed_df.to_csv(OUTPUT_PATH, index=False)

    print("\nProcessed dataset:", processed_df.shape)

    print("\nClass distribution:")
    print(processed_df["label"].value_counts())

    print("\nFirst 5 rows:")
    print(processed_df.head())

    print("\nPreprocessing completed successfully!")
    print("Dataset saved in:", OUTPUT_PATH)


if __name__ == "__main__":
    preprocess_dataset()
