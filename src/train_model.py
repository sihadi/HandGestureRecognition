
import pandas as pd
import joblib
import time

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from preprocessing import FEATURES

# Chemins des fichiers
ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "gestures_processed.csv"
MODEL_PATH = ROOT / "models" / "random_forest.joblib"
TEST_PATH = ROOT / "data" / "test_data.csv"

# Chargement du dataset
df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

# Separation des caracteristiques et des labels
X = df[FEATURES]
y = df["label"]

# Separation entrainement / test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Augmentation miroir : la main gauche est le reflet de la main droite.
# Les coordonnees sont centrees sur le poignet, donc le miroir horizontal
# revient a inverser le signe des x. Le modele devient independant de la main.
X_COLUMNS = [f"x{i}" for i in range(21)]


def mirror(X):
    X = X.copy()
    X[X_COLUMNS] = -X[X_COLUMNS]
    return X


X_train = pd.concat([X_train, mirror(X_train)], ignore_index=True)
y_train = pd.concat([y_train, y_train], ignore_index=True)
X_test = pd.concat([X_test, mirror(X_test)], ignore_index=True)
y_test = pd.concat([y_test, y_test], ignore_index=True)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# Creation du modele Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

# Entrainement du modele
print("\nTraining Random Forest...")

start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

# Predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calcul de l'accuracy
train_accuracy = accuracy_score(
    y_train, y_train_pred
)

test_accuracy = accuracy_score(
    y_test, y_test_pred
)

print("\nTraining completed!")

print(f"Training time: {training_time:.2f} seconds")
print(f"Training accuracy: {train_accuracy * 100:.2f}%")
print(f"Testing accuracy: {test_accuracy * 100:.2f}%")

# Creation du dossier models
MODEL_PATH.parent.mkdir(
    parents=True, exist_ok=True
)

# Sauvegarde du modele
joblib.dump(model, MODEL_PATH)

# Sauvegarde des donnees de test
test_df = X_test.copy()
test_df.insert(0, "label", y_test)
test_df.to_csv(TEST_PATH, index=False)

print("\nRecognized gestures:")

for gesture in model.classes_:
    print("-", gesture)

print("\nModel saved in:", MODEL_PATH)
print("Test dataset saved in:", TEST_PATH)
