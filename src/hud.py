"""
Affichage (HUD) : squelette des mains + panneau lateral d'informations.

Image finale = [ image camera annotee (640x480) | panneau lateral (360 px) ]
"""

import time

import cv2
import numpy as np

import config
from fusion import gesture_fr

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, DARK = (255, 255, 255), (170, 170, 170), (30, 30, 30)
GREEN, ORANGE, RED, CYAN = (80, 220, 80), (0, 165, 255), (60, 60, 255), (255, 200, 0)
SIDE_COLORS = {"Gauche": (255, 140, 40), "Droite": (40, 170, 255)}  # BGR : bleu / orange
PANEL_W = 360
SHORT = {"Open Hand": "Ouverte", "Fist": "Poing", "Thumbs Up": "Pouce+", "Thumbs Down": "Pouce-",
         "Victory": "V", "OK": "OK", "Pointing": "Index"}

try:
    import mediapipe as mp
    HAND_CONNECTIONS = list(mp.solutions.hands.HAND_CONNECTIONS)
except Exception:
    HAND_CONNECTIONS = []


def text(img, s, org, scale=0.5, color=WHITE, thick=1):
    # Contour noir seulement sur l'image camera (fond variable). Sur le panneau,
    # fond sombre uni : inutile, et chaque putText coute ~0,3 ms.
    if img.shape[1] != PANEL_W:
        cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def wrap(s, max_chars):
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > max_chars and cur:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def bar(img, x, y, w, h, ratio, color):
    cv2.rectangle(img, (x, y), (x + w, y + h), (70, 70, 70), -1)
    cv2.rectangle(img, (x, y), (x + int(w * max(0.0, min(1.0, ratio))), y + h), color, -1)


# ----------------------------------------------------------------------
# Image camera
# ----------------------------------------------------------------------
def draw_hand(frame, landmarks, side, gesture, conf, focused):
    """Squelette (21 keypoints + connexions), boite englobante et label."""
    h, w = frame.shape[:2]
    color = SIDE_COLORS.get(side, WHITE)
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        r = 5 if i in (4, 8, 12, 16, 20) else 3      # extremites des doigts plus grosses
        cv2.circle(frame, p, r, WHITE, -1, cv2.LINE_AA)
        cv2.circle(frame, p, r, color, 1, cv2.LINE_AA)

    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x1, y1 = max(0, min(xs) - 20), max(0, min(ys) - 20)
    x2, y2 = min(w - 1, max(xs) + 20), min(h - 1, max(ys) + 20)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4 if focused else 2)

    label = f"Main {side} : {gesture_fr(gesture)}"
    if gesture != "Unknown":
        label += f" {conf * 100:.0f}%"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
    ty = y1 - 10 if y1 - th - 14 > 0 else y2 + th + 12
    tx = min(x1, w - tw - 10)
    cv2.rectangle(frame, (tx - 4, ty - th - 6), (tx + tw + 4, ty + 6), color, -1)
    cv2.putText(frame, label, (tx, ty), FONT, 0.6, DARK, 2, cv2.LINE_AA)


def draw_no_hand(frame):
    h, w = frame.shape[:2]
    msg = "Aucune main detectee - montrez votre main"
    (tw, th), _ = cv2.getTextSize(msg, FONT, 0.7, 2)
    x, y = (w - tw) // 2, h // 2
    cv2.rectangle(frame, (x - 12, y - th - 12), (x + tw + 12, y + 12), (0, 0, 0), -1)
    cv2.putText(frame, msg, (x, y), FONT, 0.7, RED, 2, cv2.LINE_AA)


def draw_help(frame):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, h - 24), (w, h), (0, 0, 0), -1)
    text(frame, "Q:quitter P:pretrait M:classif A:audio T:parole R:enreg H:histo C:reset 1-6",
         (6, h - 8), 0.42, GREY)


def draw_message(frame, shown, tts_on):
    """
    Bandeau du message (communication par gestes) au-dessus de la barre d'aide.
    shown : (texte_ascii, source, intensite) fourni par MessageEngine.display()
    """
    h, w = frame.shape[:2]
    msg, source, fade = shown
    scale, thick = 1.1, 2
    lines = wrap(msg, 30)[:2]
    while scale > 0.6 and max(cv2.getTextSize(l, FONT, scale, thick)[0][0] for l in lines) > w - 40:
        scale -= 0.1
    line_h = int(40 * scale)
    box_h = 28 + line_h * len(lines)
    y0 = h - 24 - box_h - 6
    overlay = frame[y0:h - 30].copy()
    cv2.rectangle(frame, (8, y0), (w - 8, h - 30), (20, 20, 20), -1)
    cv2.addWeighted(frame[y0:h - 30], 0.8, overlay, 0.2, 0, frame[y0:h - 30])
    accent = tuple(int(c * fade) for c in (80, 220, 80))
    cv2.rectangle(frame, (8, y0), (14, h - 30), accent, -1)
    tag = f"MESSAGE ({source})" + ("  - lu a voix haute" if tts_on else "")
    cv2.putText(frame, tag, (22, y0 + 18), FONT, 0.42, GREY, 1, cv2.LINE_AA)
    col = tuple(int(c * fade) for c in WHITE)
    for i, line in enumerate(lines):
        tw = cv2.getTextSize(line, FONT, scale, thick)[0][0]
        cv2.putText(frame, line, ((w - tw) // 2, y0 + 22 + line_h * (i + 1) - 8),
                    FONT, scale, col, thick, cv2.LINE_AA)


# ----------------------------------------------------------------------
# Panneau lateral
# ----------------------------------------------------------------------
def build_panel(height, st):
    """
    st : dict d'etat fourni par la boucle principale :
      fps, preproc, clf_mode, hands (liste), audio_status, audio_level,
      audio_error, last_voice, fusion (FusionEngine), show_history, recording
    """
    p = np.full((height, PANEL_W, 3), 28, np.uint8)
    x, y = 14, 28
    fus = st["fusion"]
    now = time.time()

    def section(title):
        nonlocal y
        y += 8
        cv2.line(p, (x, y - 14), (PANEL_W - x, y - 14), (70, 70, 70), 1)
        text(p, title, (x, y), 0.5, CYAN, 1)
        y += 20

    # -- en-tete : FPS / modes
    fps = st["fps"]
    text(p, "GESTE + VOIX", (x, y), 0.65, WHITE, 2)
    text(p, f"FPS {fps:4.1f}", (PANEL_W - 110, y), 0.6, GREEN if fps >= 15 else RED, 2)
    if st["recording"]:
        cv2.circle(p, (PANEL_W - 125, y - 6), 6, RED, -1)
    y += 22
    text(p, f"Pretraitement : {st['preproc']}   Classif : {st['clf_mode']}", (x, y), 0.42, GREY)
    y += 26

    # -- mains
    section("MAINS")
    by_side = {hd["side"]: hd for hd in st["hands"]}
    for side in ("Gauche", "Droite"):
        hd = by_side.get(side)
        col = SIDE_COLORS[side]
        star = "*" if fus.focus == side else " "
        if hd is None:
            text(p, f"{star}{side:7s}: --", (x, y), 0.5, GREY)
        else:
            g = gesture_fr(hd["gesture"])
            conf = "" if hd["gesture"] == "Unknown" else f"{hd['conf'] * 100:.0f}%"
            text(p, f"{star}{side:7s}: {g}", (x, y), 0.5, col)
            text(p, conf, (PANEL_W - 60, y), 0.5, col)
        y += 20
    if not st["hands"]:
        text(p, "Aucune main detectee", (x, y), 0.45, RED)
    y += 10

    # -- audio
    section("AUDIO (commandes vocales)")
    status = st["audio_status"]
    scol = GREEN if status in ("ECOUTE", "PAROLE") else (ORANGE if status in ("CHARGEMENT", "DESACTIVE") else RED)
    label = {"PAROLE": "voix detectee", "ECOUTE": "micro actif",
             "DESACTIVE": "audio coupe (A)"}.get(status, status.lower())
    text(p, f"Micro : {label}", (x, y), 0.45, scol)
    bar(p, PANEL_W - 130, y - 10, 115, 10, st["audio_level"], GREEN if status == "PAROLE" else GREY)
    y += 20
    if st["audio_error"]:
        for line in wrap(st["audio_error"], 46)[:3]:
            text(p, line, (x, y), 0.38, RED)
            y += 16
    lv = st["last_voice"]
    if lv:
        cmd, src, t = lv
        text(p, f"Derniere commande : {cmd}", (x, y), 0.55, WHITE, 2)
        y += 18
        text(p, f"({src}, il y a {now - t:.0f}s)", (x, y), 0.4, GREY)
    else:
        text(p, "Dites : ouvre, ferme, ok, stop, gauche, droite", (x, y), 0.4, GREY)
    y += 20
    tts = st.get("tts", "OFF")
    text(p, f"Lecture des messages (T) : {tts}", (x, y), 0.42, GREEN if tts == "ON" else GREY)
    y += 24

    # -- fusion
    section("FUSION GESTE + VOIX")
    obj_col = GREEN if fus.object_state == "OUVERT" else ORANGE
    sys_col = GREEN if fus.system_state == "ACTIF" else RED
    text(p, "Objet :", (x, y), 0.45, GREY)
    text(p, fus.object_state, (x + 60, y), 0.5, obj_col, 2)
    text(p, "Systeme :", (x + 150, y), 0.45, GREY)
    text(p, fus.system_state, (x + 230, y), 0.5, sys_col, 2)
    y += 20
    text(p, f"Main suivie : {fus.focus or 'les deux'}", (x, y), 0.45, GREY)
    y += 18
    pend = fus.pending_info(now)
    if pend:
        bar(p, x, y - 8, PANEL_W - 2 * x, 6, 1 - pend[1], ORANGE)
        y += 10
    msg, col, _ = fus.last_action
    for line in wrap(msg, 40)[:2]:
        text(p, line, (x, y), 0.45, col)
        y += 17
    y += 6

    # -- historique / compteur (bonus)
    if st["show_history"]:
        section("HISTORIQUE (gestes | voix)")
        top = y
        for t, side, g in list(fus.gesture_history)[:5]:
            text(p, f"{side[0]} {gesture_fr(g)[:13]}", (x, y), 0.4, SIDE_COLORS.get(side, WHITE))
            y += 15
        y2 = top
        for t, cmd, src in list(fus.voice_history)[:5]:
            text(p, f"{cmd} ({src[:5]})", (x + 200, y2), 0.4, WHITE)
            y2 += 15
        y = max(y, y2) + 4
        counts = " ".join(f"{SHORT.get(g, g)}:{n}" for g, n in fus.gesture_counter.most_common(7))
        for line in wrap("Compteur " + (counts or "-"), 48)[:2]:
            text(p, line, (x, y), 0.38, GREY)
            y += 15
    return p
