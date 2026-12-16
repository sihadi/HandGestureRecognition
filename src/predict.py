
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import time

from pathlib import Path
from collections import deque

from preprocessing import normalize_landmarks, FEATURES

# Configuration
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "random_forest.joblib"

CONFIDENCE_THRESHOLD = 0.70
SMOOTHING_WINDOW = 5

# Chargement du modele
model = joblib.load(MODEL_PATH)

print("Random Forest model loaded successfully!")
print("Recognized gestures:", model.classes_)

# Historique des probabilites
predictions = deque(maxlen=SMOOTHING_WINDOW)

# Initialisation de MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Initialisation de la webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    hands.close()
    raise RuntimeError("Impossible d'ouvrir la webcam.")

previous_time = time.perf_counter()

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        height, width, _ = frame.shape

        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        gesture = "No Hand Detected"
        confidence = 0.0
        color = (0, 0, 255)

        if results.multi_hand_landmarks:

            hand_landmarks = results.multi_hand_landmarks[0]

            # Affichage du squelette
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Extraction des 63 coordonnees
            landmarks = []

            for landmark in hand_landmarks.landmark:

                landmarks.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            # Normalisation
            normalized = normalize_landmarks(landmarks)

            # Preparation des donnees
            input_data = pd.DataFrame(
                [normalized],
                columns=FEATURES
            )

            # Prediction des probabilites
            probabilities = model.predict_proba(
                input_data
            )[0]

            predictions.append(probabilities)

            # Stabilisation des predictions
            average_probabilities = np.mean(
                predictions, axis=0
            )

            best_index = np.argmax(
                average_probabilities
            )

            confidence = average_probabilities[best_index]

            if confidence >= CONFIDENCE_THRESHOLD:

                gesture = str(model.classes_[best_index])
                color = (0, 255, 0)

            else:

                gesture = "Unknown Gesture"
                color = (0, 165, 255)

            # Rectangle autour de la main
            x_coordinates = [
                int(lm.x * width)
                for lm in hand_landmarks.landmark
            ]

            y_coordinates = [
                int(lm.y * height)
                for lm in hand_landmarks.landmark
            ]

            x_min = max(0, min(x_coordinates) - 20)
            y_min = max(0, min(y_coordinates) - 20)

            x_max = min(width - 1, max(x_coordinates) + 20)
            y_max = min(height - 1, max(y_coordinates) + 20)

            cv2.rectangle(
                frame,
                (x_min, y_min),
                (x_max, y_max),
                color,
                2
            )

        else:

            predictions.clear()

        # Calcul du FPS
        current_time = time.perf_counter()

        fps = 1 / max(
            current_time - previous_time,
            1e-6
        )

        previous_time = current_time

        # Bandeau d'informations
        cv2.rectangle(
            frame,
            (0, 0),
            (width, 115),
            (25, 25, 25),
            -1
        )

        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence * 100:.2f}%",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1
        )

        # Barre de confiance
        bar_width = int(confidence * (width - 40))

        cv2.rectangle(
            frame,
            (20, height - 50),
            (width - 20, height - 35),
            (80, 80, 80),
            -1
        )

        cv2.rectangle(
            frame,
            (20, height - 50),
            (20 + bar_width, height - 35),
            color,
            -1
        )

        cv2.putText(
            frame,
            "Press Q to quit",
            (20, height - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            "Hand Gesture Recognition - Random Forest",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()
