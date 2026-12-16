"""
Collecte de keypoints pour (re)entrainer le modele de gestes.

Les nouveaux exemples sont AJOUTES a data/gestures.csv (rien n'est efface).
Chaque session collecte jusqu'a --add exemples supplementaires par geste.

Lancement (depuis le dossier HandGestureRecognition) :
    .venv-demo\\Scripts\\python.exe src\\collect_data.py            (+150 par geste)
    .venv-demo\\Scripts\\python.exe src\\collect_data.py --add 300

Touches :
    0-6 : choisir le geste      S : demarrer / arreter l'enregistrement
    Q   : quitter

Conseils pour un modele robuste (c'est la VARIETE qui compte) :
    - alterner main gauche ET main droite
    - bouger : pres / loin de la camera, a gauche / a droite, incliner la main
    - changer d'eclairage, de fond, et si possible de personne
    - enregistrer aussi les variantes "molles" d'un geste (doigts peu tendus...)
"""

import argparse
import csv
import time
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "gestures.csv"
SAVE_INTERVAL_S = 0.15       # un exemple toutes les 0.15 s (evite les doublons)

GESTURES = {
    0: "Open Hand",
    1: "Fist",
    2: "Thumbs Up",
    3: "Thumbs Down",
    4: "Victory",
    5: "OK",
    6: "Pointing",           # nouveau : appris par le modele au lieu d'une regle
}


def parse_args():
    ap = argparse.ArgumentParser(description="Collecte de donnees de gestes")
    ap.add_argument("--add", type=int, default=150,
                    help="nombre d'exemples a AJOUTER par geste pendant cette session")
    ap.add_argument("--camera", type=int, default=0)
    return ap.parse_args()


def load_counts():
    counts = Counter()
    if DATA_PATH.exists():
        with open(DATA_PATH, "r", newline="") as f:
            for row in csv.DictReader(f):
                counts[row["label"]] += 1
    return counts


def main():
    args = parse_args()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    header = ["label"] + [f"{a}{i}" for i in range(21) for a in ("x", "y", "z")]
    if not DATA_PATH.exists() or DATA_PATH.stat().st_size == 0:
        with open(DATA_PATH, "w", newline="") as f:
            csv.writer(f).writerow(header)

    total = load_counts()          # exemples deja presents dans le CSV
    session = Counter()            # exemples ajoutes pendant cette session

    hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                     min_detection_confidence=0.7,
                                     min_tracking_confidence=0.7)
    drawing = mp.solutions.drawing_utils
    cap = cv2.VideoCapture(args.camera, getattr(cv2, "CAP_MSMF", cv2.CAP_ANY))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        hands.close()
        raise RuntimeError("Impossible d'ouvrir la webcam.")

    current, recording, last_save = 0, False, 0.0
    try:
        with open(DATA_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                # Meme effet miroir que la demo : les donnees doivent ressembler au live
                frame = cv2.flip(frame, 1)
                results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                label = GESTURES[current]
                side = "-"

                if results.multi_hand_landmarks:
                    lms = results.multi_hand_landmarks[0]
                    side = "Gauche" if results.multi_handedness[0].classification[0].label == "Left" else "Droite"
                    drawing.draw_landmarks(frame, lms, mp.solutions.hands.HAND_CONNECTIONS)

                    if (recording and session[label] < args.add
                            and time.monotonic() - last_save >= SAVE_INTERVAL_S):
                        row = [label] + [c for lm in lms.landmark for c in (lm.x, lm.y, lm.z)]
                        writer.writerow(row)
                        f.flush()
                        session[label] += 1
                        total[label] += 1
                        last_save = time.monotonic()

                if session[label] >= args.add:
                    recording = False

                # Affichage
                cv2.rectangle(frame, (0, 0), (640, 120), (25, 25, 25), -1)
                cv2.putText(frame, f"Geste [{current}] : {label}   Main : {side}", (15, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"Session : {session[label]}/{args.add}   Total CSV : {total[label]}",
                            (15, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                status, color = ("ENREGISTREMENT", (0, 255, 0)) if recording else ("PAUSE", (0, 165, 255))
                cv2.putText(frame, status, (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(frame, "Bougez la main, alternez Gauche/Droite, distances, angles",
                            (15, 445), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                cv2.putText(frame, "0-6: geste | S: start/stop | Q: quitter", (15, 470),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.imshow("Collecte de donnees", frame)

                key = cv2.waitKey(1) & 0xFF
                if ord("0") <= key <= ord("6"):
                    current, recording = key - ord("0"), False
                elif key == ord("s"):
                    recording = not recording
                elif key == ord("q"):
                    break
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()

    print("\nExemples ajoutes pendant cette session :")
    for g in GESTURES.values():
        print(f"  {g:12s} +{session[g]:4d}   (total {total[g]})")
    print(f"\nDonnees : {DATA_PATH}")
    print("Etape suivante : cd src ; python preprocessing.py ; python train_model.py ; python evaluate_model.py")


if __name__ == "__main__":
    main()
