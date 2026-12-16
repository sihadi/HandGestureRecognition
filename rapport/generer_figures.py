"""
Genere toutes les figures du rapport LaTeX dans rapport/figures/.

Lancement (depuis HandGestureRecognition) :
    .venv-demo\\Scripts\\python.exe rapport\\generer_figures.py [--wav fichier.wav]

Sources :
  - recordings/*.avi        : captures d'ecran reelles de la demo live
  - data/*.csv, models/     : dataset et modeles (v2 = avant 2e collecte, v3 = actuel)
  - --wav                   : un WAV contenant les commandes prononcees (figure audio)
"""

import argparse
import shutil
import sys
import wave
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfreqz, spectrogram

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config                                     # noqa: E402
import image_preprocessing as preproc             # noqa: E402
from audio_commands import AudioPreprocessor, recognize_wav  # noqa: E402
from gesture_classifier import GestureClassifier  # noqa: E402
from preprocessing import FEATURES, normalize_landmarks  # noqa: E402

OUT = ROOT / "rapport" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Palette (validee daltonisme) : bleu = main gauche / serie 1, orange = main droite / serie 2
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titlecolor": INK, "savefig.dpi": 200, "savefig.bbox": "tight",
})

GEST_FR = {"Open Hand": "Main ouverte", "Fist": "Poing ferme", "Thumbs Up": "Pouce leve",
           "Thumbs Down": "Pouce baisse", "Victory": "Victoire", "OK": "OK",
           "Pointing": "Index pointe"}
ORDER = ["Open Hand", "Fist", "Thumbs Up", "Thumbs Down", "Victory", "OK", "Pointing"]
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9),
               (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
               (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("  ->", name)


def bar_labels(ax, bars, fmt="{:.1f} %", inside=False):
    for b in bars:
        w = b.get_width()
        ax.text(w + (0 if inside else 1), b.get_y() + b.get_height() / 2, fmt.format(w),
                va="center", ha="left", fontsize=9, color=INK)


# ----------------------------------------------------------------------
# 1. Captures reelles extraites des enregistrements de la demo
# ----------------------------------------------------------------------
def captures_demo():
    import mediapipe as mp
    videos = sorted((ROOT / "recordings").glob("*.avi"))
    if not videos:
        print("  (aucun enregistrement : captures ignorees)")
        return None
    clf = GestureClassifier()
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                                     model_complexity=1, min_detection_confidence=0.6)
    best, two, empty, raw_hand = {}, (0, None), None, (0, None)
    for vid in videos:
        cap = cv2.VideoCapture(str(vid))
        i = 0
        while True:
            ok, canvas = cap.read()
            if not ok:
                break
            i += 1
            if i % 4:
                continue
            cam = canvas[:, :640]
            res = hands.process(cv2.cvtColor(cam, cv2.COLOR_BGR2RGB))
            if not res.multi_hand_landmarks:
                if empty is None and i > 40:
                    empty = canvas.copy()
                continue
            confs = []
            for lms in res.multi_hand_landmarks:
                clf.reset()
                p = clf.raw_probabilities(lms.landmark)
                k = int(np.argmax(p))
                g, c = clf.classes[k], float(p[k])
                confs.append(c)
                if c >= 0.8 and c > best.get(g, (0, None))[0]:   # seuil : evite une capture mal etiquetee
                    best[g] = (c, canvas.copy())
            if len(confs) == 2 and min(confs) > two[0]:
                two = (min(confs), canvas.copy())
            if max(confs) > raw_hand[0]:
                raw_hand = (max(confs), canvas.copy())
        cap.release()
    hands.close()

    for g, (c, img) in best.items():
        cv2.imwrite(str(OUT / f"capture_{g.replace(' ', '_').lower()}.png"), img)
        print(f"  -> capture_{g.replace(' ', '_').lower()}.png  (confiance {c:.2f})")
    if two[1] is not None:
        cv2.imwrite(str(OUT / "capture_deux_mains.png"), two[1])
        print("  -> capture_deux_mains.png")
    if empty is not None:
        cv2.imwrite(str(OUT / "capture_aucune_main.png"), empty)
        print("  -> capture_aucune_main.png")
    return raw_hand[1]


# ----------------------------------------------------------------------
# 2. Pretraitement : les 6 modes + histogrammes
# ----------------------------------------------------------------------
def figures_pretraitement(canvas):
    if canvas is None:
        return
    frame = canvas[:456, :640].copy()             # image camera sans la barre d'aide
    # Version assombrie et bruitee : montre l'interet des filtres
    rng = np.random.default_rng(0)
    dark = np.clip(frame.astype(np.float32) * 0.45 + rng.normal(0, 12, frame.shape), 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
    for ax, mode in zip(axes.flat, preproc.MODES):
        out = preproc.apply(dark, mode)
        ax.imshow(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        ax.set_title(mode if mode != "AUCUN" else "AUCUN (entree sombre + bruit)", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "pretraitement_modes.png")

    # Zoom bruit : Gaussien vs median
    y0, x0 = 150, 200
    crop = lambda im: im[y0:y0 + 140, x0:x0 + 190]  # noqa: E731
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
    for ax, (t, im) in zip(axes, [("Entree bruitee", dark), ("Gaussien 5x5", preproc.gaussian_blur(dark)),
                                  ("Median 5x5", preproc.median_blur(dark))]):
        ax.imshow(cv2.cvtColor(crop(im), cv2.COLOR_BGR2RGB), interpolation="nearest")
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    save(fig, "pretraitement_zoom_bruit.png")

    # Histogrammes de luminance : avant / CLAHE / gamma auto
    lum = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[:, :, 0].ravel()  # noqa: E731
    g_img, g = preproc.auto_gamma(dark)
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.8), sharey=True)
    for ax, (t, im) in zip(axes, [("Entree sombre", dark), ("Apres CLAHE", preproc.clahe_luminance(dark)),
                                  (f"Apres gamma auto (gamma = {g:.2f})", g_img)]):
        ax.hist(lum(im), bins=64, range=(0, 255), color=BLUE, edgecolor="white", linewidth=0.3)
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("Luminance L (0-255)")
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Nombre de pixels")
    fig.tight_layout()
    save(fig, "pretraitement_histogrammes.png")


# ----------------------------------------------------------------------
# 3. Keypoints, normalisation, miroir
# ----------------------------------------------------------------------
def figures_keypoints():
    df = pd.read_csv(ROOT / "data" / "gestures.csv")
    row = df[df.label == "Open Hand"].iloc[10, 1:].to_numpy(float).reshape(21, 3)

    names = {0: "poignet", 4: "pouce", 8: "index", 12: "majeur", 16: "annulaire", 20: "auriculaire"}
    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    for a, b in CONNECTIONS:
        ax.plot(row[[a, b], 0], row[[a, b], 1], color="#9aa5b1", lw=2, zorder=1)
    tips = [4, 8, 12, 16, 20]
    ax.scatter(row[:, 0], row[:, 1], s=[110 if i in tips else 60 for i in range(21)],
               color=[ORANGE if i in tips else BLUE for i in range(21)],
               edgecolor="white", linewidth=1.5, zorder=2)
    for i, (x, y, _) in enumerate(row):
        ax.annotate(str(i), (x, y), xytext=(6, -3), textcoords="offset points", fontsize=8, color=INK)
        if i in names:
            ax.annotate(names[i], (x, y), xytext=(-8, 10), textcoords="offset points",
                        fontsize=8, color=INK2, ha="right")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xlabel("x (normalise image)")
    ax.set_ylabel("y (vers le bas)")
    ax.set_title("Les 21 keypoints MediaPipe (main ouverte)")
    save(fig, "keypoints_21.png")

    # Normalisation : brut -> centre poignet + echelle -> miroir
    samples = df[df.label == "Victory"].iloc[[5, 120, 250], 1:].to_numpy(float)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    cols = [BLUE, ORANGE, AQUA]
    for k, s in enumerate(samples):
        raw = s.reshape(21, 3)
        nrm = normalize_landmarks(s).reshape(21, 3)
        mir = nrm.copy()
        mir[:, 0] *= -1
        for ax, pts in zip(axes, (raw, nrm, mir)):
            for a, b in CONNECTIONS:
                ax.plot(pts[[a, b], 0], pts[[a, b], 1], color=cols[k], lw=1.4, alpha=0.85)
            ax.scatter(pts[:, 0], pts[:, 1], s=10, color=cols[k], zorder=3)
    titles = ["1. Coordonnees brutes (3 exemples)", "2. Poignet a l'origine + echelle",
              "3. Miroir x -> -x (main opposee)"]
    for ax, t in zip(axes, titles):
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(t, fontsize=10)
        ax.grid(color=GRID)
        ax.set_axisbelow(True)
    axes[1].scatter([0], [0], marker="+", s=120, color=INK, zorder=4)
    axes[2].scatter([0], [0], marker="+", s=120, color=INK, zorder=4)
    fig.tight_layout()
    save(fig, "normalisation_miroir.png")


# ----------------------------------------------------------------------
# 4. Dataset et modeles
# ----------------------------------------------------------------------
def figures_modeles():
    raw = pd.read_csv(ROOT / "data" / "gestures.csv")
    s1 = raw.iloc[:1800].label.value_counts()
    s2 = raw.iloc[1800:].label.value_counts()
    labels = [GEST_FR[g] for g in ORDER]
    a = np.array([s1.get(g, 0) for g in ORDER])
    b = np.array([s2.get(g, 0) for g in ORDER])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(ORDER))[::-1]
    ax.barh(y, a, color=BLUE, height=0.6, label="Session 1 (une main, une position)")
    ax.barh(y, b, left=a + 4, color=ORANGE, height=0.6, label="Session 2 (deux mains, angles, distances)")
    for yi, ai, bi in zip(y, a, b):
        ax.text(ai + bi + 12, yi, str(ai + bi), va="center", fontsize=9, color=INK)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Nombre d'exemples")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Composition du dataset : 2 850 exemples")
    save(fig, "dataset_sessions.png")

    # Evolution du modele
    steps = [("v1 : main d'origine", 99.4), ("v1 : main opposee", 24.4),
             ("v2 (miroir) : deux mains", 99.4), ("v2 : nouveaux exemples varies", 50.2),
             ("v3 (2e collecte) : test, 7 gestes", 98.8)]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    y = np.arange(len(steps))[::-1]
    bars = ax.barh(y, [v for _, v in steps], color=[BLUE if v > 90 else ORANGE for _, v in steps], height=0.6)
    bar_labels(ax, bars)
    ax.set_yticks(y, [t for t, _ in steps])
    ax.set_xlim(0, 112)
    ax.set_xlabel("Bonnes reponses (%)")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Precision du Random Forest au fil des versions (orange : echec revele)")
    save(fig, "evolution_modele.png")

    # Par geste : ancien modele (v2) sur les nouveaux exemples vs nouveau (v3) sur le test
    proc = pd.read_csv(ROOT / "data" / "gestures_processed.csv")
    new = proc.iloc[1800:]
    new = new[new.label != "Pointing"]
    v2_path = ROOT / "models" / "random_forest_v2_miroir.joblib"
    if v2_path.exists():
        v2 = joblib.load(v2_path)
        pv2 = v2.predict(new[FEATURES])
        v3 = joblib.load(config.MODEL_PATH)
        test = pd.read_csv(ROOT / "data" / "test_data.csv")
        pv3 = v3.predict(test[FEATURES])
        gs = ORDER[:-1]
        r2 = [100 * (pv2[new.label.values == g] == g).mean() for g in gs]
        r3 = [100 * (pv3[test.label.values == g] == g).mean() for g in gs]
        fig, ax = plt.subplots(figsize=(8, 3.8))
        y = np.arange(len(gs))[::-1]
        b2 = ax.barh(y + 0.18, r2, height=0.34, color=ORANGE, label="Ancien modele (v2), nouveaux exemples")
        b3 = ax.barh(y - 0.18, r3, height=0.34, color=BLUE, label="Nouveau modele (v3), jeu de test")
        bar_labels(ax, b2, "{:.0f} %")
        bar_labels(ax, b3, "{:.0f} %")
        ax.set_yticks(y, [GEST_FR[g] for g in gs])
        ax.set_xlim(0, 115)
        ax.set_xlabel("Rappel par geste (%)")
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.set_title("Effet de la deuxieme collecte, geste par geste", pad=26)
        save(fig, "rappel_par_geste.png")


# ----------------------------------------------------------------------
# 5. Audio
# ----------------------------------------------------------------------
def figures_audio(wav_path):
    sos = butter(4, config.HIGHPASS_CUTOFF_HZ, btype="highpass", fs=16000, output="sos")
    w, h = sosfreqz(sos, worN=4096, fs=16000)
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    ax.semilogx(w[1:], 20 * np.log10(np.abs(h[1:]) + 1e-12), color=BLUE, lw=2)
    ax.axvline(config.HIGHPASS_CUTOFF_HZ, color=INK2, ls="--", lw=1)
    ax.text(config.HIGHPASS_CUTOFF_HZ * 1.1, -55, "coupure 100 Hz", color=INK2, fontsize=9)
    ax.set_ylim(-80, 5)
    ax.set_xlim(10, 8000)
    ax.set_xlabel("Frequence (Hz)")
    ax.set_ylabel("Gain (dB)")
    ax.grid(color=GRID, which="both")
    ax.set_axisbelow(True)
    ax.set_title("Reponse du filtre passe-haut Butterworth d'ordre 4")
    save(fig, "audio_filtre.png")

    # Robustesse au bruit (mesures du rapport)
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    conds = ["Sans bruit", "SNR 20 dB", "SNR 10 dB", "SNR 5 dB"]
    vals = [6, 6, 5, 2]
    y = np.arange(4)[::-1]
    bars = ax.barh(y, vals, color=[BLUE, BLUE, BLUE, ORANGE], height=0.55)
    bar_labels(ax, bars, "{:.0f} / 6")
    ax.set_yticks(y, conds)
    ax.set_xlim(0, 7)
    ax.set_xlabel("Commandes reconnues sur 6")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Robustesse au bruit blanc ajoute")
    save(fig, "audio_bruit.png")

    if not wav_path or not Path(wav_path).exists():
        print("  (pas de WAV : figure du signal ignoree)")
        return
    with wave.open(str(wav_path)) as wf:
        x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float32) / 32768
    pre = AudioPreprocessor()
    blk = int(16000 * config.AUDIO_BLOCK_MS / 1000)
    n = len(x) // blk
    rms, speech, thr = [], [], []
    for i in range(n):
        c = pre.filter(x[i * blk:(i + 1) * blk])
        sp, _, _ = pre.vad(c)
        rms.append(pre.rms)
        speech.append(sp)
        thr.append(max(pre.noise_floor * config.VAD_THRESHOLD_FACTOR, config.VAD_MIN_RMS))
    t = np.arange(n) * blk / 16000
    cmds = recognize_wav(wav_path)

    fig, axes = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.1, 1, 1.2]})
    tt = np.arange(len(x)) / 16000
    axes[0].plot(tt, x, color=INK2, lw=0.4)
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Signal, detection d'activite vocale et spectrogramme : " + ", ".join(cmds))
    axes[1].plot(t, rms, color=BLUE, lw=1.2, label="Energie RMS (apres passe-haut)")
    axes[1].plot(t, thr, color=ORANGE, lw=1.2, ls="--", label="Seuil adaptatif")
    axes[1].set_ylabel("RMS")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    sp = np.array(speech)
    for ax in axes[:2]:
        ax.fill_between(t, 0, 1, where=sp, transform=ax.get_xaxis_transform(),
                        color=AQUA, alpha=0.18, lw=0)
        ax.grid(color=GRID)
        ax.set_axisbelow(True)
    axes[0].text(0.005, 0.92, "zones vertes = parole detectee (VAD)", transform=axes[0].transAxes,
                 fontsize=8, color=INK2, va="top")
    f, ts, S = spectrogram(x, fs=16000, nperseg=512, noverlap=384)
    axes[2].pcolormesh(ts, f, 10 * np.log10(S + 1e-12), cmap="Blues", shading="auto")
    axes[2].set_ylim(0, 6000)
    axes[2].set_ylabel("Frequence (Hz)")
    axes[2].set_xlabel("Temps (s)")
    fig.tight_layout()
    save(fig, "audio_signal_vad.png")


# ----------------------------------------------------------------------
# 6. Performances
# ----------------------------------------------------------------------
def figures_performances():
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    sessions = ["Session 1\n(code initial)", "Session 2\n(RF par arbre)", "Session 3\n(optimise)"]
    fps = [9.7, 13.4, 18.0]
    x = np.arange(3)
    bars = ax.bar(x, fps, width=0.5, color=[ORANGE, ORANGE, BLUE])
    for b, v in zip(bars, fps):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=9, color=INK)
    ax.axhline(15, color=INK, lw=1, ls="--")
    ax.text(2.33, 15.4, "objectif 15 FPS", fontsize=8.5, color=INK, ha="right")
    ax.set_xticks(x, sessions)
    ax.set_ylabel("FPS moyen (mains visibles)")
    ax.set_ylim(0, 21)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Fluidite mesuree en conditions reelles")
    save(fig, "fps_sessions.png")

    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    items = ["Classification (par main)", "Dessin de l'interface"]
    before, after = [26.5, 14.6], [0.8, 5.6]
    y = np.arange(2)[::-1]
    b1 = ax.barh(y + 0.18, before, height=0.34, color=ORANGE, label="Avant")
    b2 = ax.barh(y - 0.18, after, height=0.34, color=BLUE, label="Apres")
    bar_labels(ax, b1, "{:.1f} ms")
    bar_labels(ax, b2, "{:.1f} ms")
    ax.set_yticks(y, items)
    ax.set_xlim(0, 32)
    ax.set_xlabel("Temps par image (ms)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Optimisations du code")
    save(fig, "optimisations.png")

    stages = [("MediaPipe (keypoints)", 41.3), ("Dessin de l'interface", 7.1),
              ("Attente camera", 4.1), ("Fenetre (affichage)", 1.8),
              ("Pretraitement", 0.5), ("Classification (RF)", 0.4)]
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    y = np.arange(len(stages))[::-1]
    bars = ax.barh(y, [v for _, v in stages], height=0.6,
                   color=[BLUE] + ["#9aa5b1"] * (len(stages) - 1))
    bar_labels(ax, bars, "{:.1f} ms")
    ax.set_yticks(y, [n for n, _ in stages])
    ax.set_xlim(0, 50)
    ax.set_xlabel("Temps moyen par image (ms) - total environ 55 ms, soit 18 FPS")
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("Ou part le temps (session 3, mains visibles)")
    save(fig, "budget_temps.png")


def copier_resultats():
    for name in ["confusion_matrix.png", "feature_importance.png", "performance_metrics.png"]:
        src = ROOT / "results" / name
        if src.exists():
            shutil.copy(src, OUT / name)
            print("  ->", name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", help="WAV de commandes prononcees pour la figure audio")
    args = ap.parse_args()
    print("Captures de la demo...")
    frame = captures_demo()
    print("Pretraitement...")
    figures_pretraitement(frame)
    print("Keypoints...")
    figures_keypoints()
    print("Modeles...")
    figures_modeles()
    print("Audio...")
    figures_audio(args.wav)
    print("Performances...")
    figures_performances()
    copier_resultats()
    print("Termine :", OUT)
