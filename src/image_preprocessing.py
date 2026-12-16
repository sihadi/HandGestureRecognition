"""
Pretraitement d'image activable (lien direct avec le cours).

Modes disponibles (touche P dans la demo pour passer de l'un a l'autre) :
  - AUCUN      : image brute
  - GAUSSIEN   : convolution avec un noyau gaussien 5x5 (reduction de bruit)
  - MEDIAN     : filtre median 5x5 (bruit impulsionnel "poivre et sel")
  - CLAHE      : egalisation d'histogramme adaptative sur la luminance (contraste)
  - GAMMA AUTO : correction gamma calculee a partir de la luminosite moyenne
  - COMPLET    : Gaussien + CLAHE + gamma auto (scene sombre et bruitee)

L'egalisation et le gamma sont appliques sur le canal L de l'espace LAB
pour ne pas deformer les couleurs (la peau reste naturelle pour MediaPipe).
"""

import cv2
import numpy as np

MODES = ["AUCUN", "GAUSSIEN", "MEDIAN", "CLAHE", "GAMMA AUTO", "COMPLET"]

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_gamma_cache = {}


def gaussian_blur(frame, ksize=5):
    """Filtre passe-bas gaussien (convolution) : attenue le bruit du capteur."""
    return cv2.GaussianBlur(frame, (ksize, ksize), 0)


def median_blur(frame, ksize=5):
    """Filtre median : remplace chaque pixel par la mediane du voisinage."""
    return cv2.medianBlur(frame, ksize)


def clahe_luminance(frame):
    """Egalisation d'histogramme adaptative (CLAHE) sur la luminance."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = _CLAHE.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def _gamma_lut(gamma):
    """Table de correspondance (LUT) : sortie = 255 * (entree/255) ** gamma."""
    key = round(gamma, 2)
    if key not in _gamma_cache:
        table = (np.linspace(0, 1, 256) ** key) * 255
        _gamma_cache[key] = np.clip(table, 0, 255).astype(np.uint8)
    return _gamma_cache[key]


def auto_gamma(frame, target=0.5):
    """
    Correction gamma automatique : choisit gamma pour ramener la luminance
    moyenne vers `target` (0.5 = gris moyen). gamma < 1 eclaircit,
    gamma > 1 assombrit.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean = float(np.clip(gray.mean() / 255.0, 0.05, 0.95))
    gamma = float(np.clip(np.log(target) / np.log(mean), 0.4, 2.5))
    return cv2.LUT(frame, _gamma_lut(gamma)), gamma


def apply(frame, mode):
    """Applique le mode de pretraitement choisi. Retourne l'image traitee."""
    if mode == "GAUSSIEN":
        return gaussian_blur(frame)
    if mode == "MEDIAN":
        return median_blur(frame)
    if mode == "CLAHE":
        return clahe_luminance(frame)
    if mode == "GAMMA AUTO":
        return auto_gamma(frame)[0]
    if mode == "COMPLET":
        out = gaussian_blur(frame)
        out = clahe_luminance(out)
        return auto_gamma(out)[0]
    return frame
