"""
Classification des gestes a partir des 21 keypoints MediaPipe.

Deux classifieurs sont disponibles (touche M pour basculer pendant la demo) :

1. "RF"     : Random Forest entraine sur nos donnees (63 coordonnees normalisees).
              Le modele est entraine avec augmentation miroir (x -> -x), il
              reconnait donc aussi bien la main gauche que la main droite.
              Le geste "Index pointe" (bonus) est ajoute par une regle
              geometrique car il n'existe pas dans le dataset.
2. "REGLES" : classifieur purement geometrique (distances / positions relatives
              des doigts), utile pour expliquer le principe et comme secours
              si le modele .joblib est absent.

Stabilisation : pour chaque main (Gauche / Droite) on fait une moyenne
glissante des probabilites sur les N dernieres frames, puis on applique un
seuil de confiance. Cela evite le clignotement des labels.
"""

import warnings
from collections import deque

import joblib
import numpy as np

import config
from preprocessing import normalize_landmarks

warnings.filterwarnings("ignore", message="X does not have valid feature names")

# Indices MediaPipe
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

FINGERS = {  # doigt -> (pip, tip)
    "index": (INDEX_PIP, INDEX_TIP),
    "majeur": (MIDDLE_PIP, MIDDLE_TIP),
    "annulaire": (RING_PIP, RING_TIP),
    "auriculaire": (PINKY_PIP, PINKY_TIP),
}


# ----------------------------------------------------------------------
# Analyse geometrique de la main
# ----------------------------------------------------------------------
def finger_states(pts):
    """
    pts : tableau (21, 3) normalise (poignet a l'origine).
    Un doigt est "tendu" si son extremite est nettement plus loin du poignet
    que son articulation PIP (comparaison de distances euclidiennes 2D).
    """
    p = pts[:, :2]
    d = lambda i, j: float(np.linalg.norm(p[i] - p[j]))  # noqa: E731
    states = {
        name: d(tip, WRIST) > 1.08 * d(pip, WRIST)
        for name, (pip, tip) in FINGERS.items()
    }
    # Pouce : tendu si son extremite est plus loin de la base de
    # l'auriculaire que son articulation IP (sinon il est replie sur la paume).
    states["pouce"] = d(THUMB_TIP, PINKY_MCP) > 1.05 * d(THUMB_IP, PINKY_MCP)
    return states


def rule_based_gesture(pts):
    """Classifieur a regles. Retourne (geste, confiance) ou ("Unknown", 0)."""
    p = pts[:, :2]
    scale = float(np.linalg.norm(p[MIDDLE_MCP] - p[WRIST])) + 1e-8
    s = finger_states(pts)
    four = [s["index"], s["majeur"], s["annulaire"], s["auriculaire"]]
    thumb_index_gap = float(np.linalg.norm(p[THUMB_TIP] - p[INDEX_TIP])) / scale

    # OK : pouce et index se touchent, les 3 autres doigts tendus
    if thumb_index_gap < 0.3 and s["majeur"] and s["annulaire"] and s["auriculaire"]:
        return "OK", 0.9
    if all(four):
        return ("Open Hand", 0.9) if s["pouce"] else ("Open Hand", 0.7)
    if s["index"] and s["majeur"] and not s["annulaire"] and not s["auriculaire"]:
        return "Victory", 0.9
    if s["index"] and not any(four[1:]) and thumb_index_gap > 0.5:
        return "Pointing", 0.85
    if not any(four):
        # Pouce leve / baisse : position verticale de l'extremite du pouce
        # par rapport aux articulations de la main (y vers le bas en image).
        # Seuils calibres sur notre dataset (voir RAPPORT_VERIFICATION.md).
        dy = (p[THUMB_TIP][1] - p[INDEX_MCP][1]) / scale
        thumb_out = float(np.linalg.norm(p[THUMB_TIP] - p[INDEX_MCP])) / scale > 0.4
        if s["pouce"] and thumb_out and dy < -0.4:
            return "Thumbs Up", 0.85
        if s["pouce"] and thumb_out and dy > 0.5:
            return "Thumbs Down", 0.85
        return "Fist", 0.85
    return "Unknown", 0.0


def is_pointing(pts):
    """Regle stricte pour le geste bonus "Index pointe"."""
    return rule_based_gesture(pts)[0] == "Pointing"


# ----------------------------------------------------------------------
# Classifieur principal (avec stabilisation par main)
# ----------------------------------------------------------------------
class GestureClassifier:
    MODES = ("RF", "REGLES")

    def __init__(self, model_path=config.MODEL_PATH,
                 threshold=config.CONFIDENCE_THRESHOLD,
                 window=config.SMOOTHING_WINDOW):
        self.threshold = threshold
        self.window = window
        self.model = None
        self.mode = "REGLES"
        try:
            self.model = joblib.load(model_path)
            # Une prediction a la fois : le parallelisme coute plus qu'il ne rapporte
            self.model.n_jobs = 1
            self.mode = "RF"
        except Exception as exc:  # modele absent ou incompatible
            print(f"[Gestes] Modele RF indisponible ({exc}) -> classifieur a regles.")

        base = list(self.model.classes_) if self.model is not None else [
            "Fist", "OK", "Open Hand", "Thumbs Down", "Thumbs Up", "Victory"]
        # "Pointing" vient d'une regle tant que le modele ne l'a pas appris
        self.pointing_learned = "Pointing" in base
        self.classes = base if self.pointing_learned else base + ["Pointing"]
        self._history = {}

    # -- utilitaires ----------------------------------------------------
    def toggle_mode(self):
        if self.model is None:
            return self.mode
        self.mode = "REGLES" if self.mode == "RF" else "RF"
        self._history.clear()
        return self.mode

    def reset(self, key=None):
        """Oublie l'historique d'une main (ou de toutes)."""
        if key is None:
            self._history.clear()
        else:
            self._history.pop(key, None)

    def _onehot(self, label, conf):
        v = np.zeros(len(self.classes))
        if label in self.classes:
            v[self.classes.index(label)] = conf
        return v

    # -- prediction -----------------------------------------------------
    def raw_probabilities(self, landmarks):
        """
        landmarks : liste de 21 points MediaPipe (x, y, z).
        Retourne un vecteur de probabilites sur self.classes.
        """
        flat = [c for lm in landmarks for c in (lm.x, lm.y, lm.z)]
        feats = normalize_landmarks(flat)          # translation + echelle
        pts = feats.reshape(21, 3)

        if self.mode == "REGLES" or self.model is None:
            return self._onehot(*rule_based_gesture(pts))

        if self.pointing_learned:                  # le modele connait deja "Pointing"
            return self.fast_proba(feats)
        if is_pointing(pts):                       # geste bonus (regle)
            return self._onehot("Pointing", 0.9)
        return np.append(self.fast_proba(feats), 0.0)

    def _pack_forest(self):
        """
        Range les 200 arbres dans des tableaux NumPy (n_arbres x n_noeuds) pour
        les parcourir TOUS EN MEME TEMPS : une etape de descente = quelques
        operations vectorisees, au lieu de 200 appels Python successifs.
        """
        trees = [est.tree_ for est in self.model.estimators_]
        n_trees, n_nodes = len(trees), max(t.node_count for t in trees)
        n_cls = len(self.model.classes_)
        self._left = np.full((n_trees, n_nodes), -1, np.int64)
        self._right = np.full((n_trees, n_nodes), -1, np.int64)
        self._feat = np.zeros((n_trees, n_nodes), np.int64)
        self._thr = np.zeros((n_trees, n_nodes), np.float64)
        self._val = np.zeros((n_trees, n_nodes, n_cls), np.float64)
        for i, t in enumerate(trees):
            n = t.node_count
            self._left[i, :n] = t.children_left
            self._right[i, :n] = t.children_right
            self._feat[i, :n] = np.maximum(t.feature, 0)   # feuilles : -2 -> 0 (ignore)
            self._thr[i, :n] = t.threshold
            v = t.value[:, 0, :]
            self._val[i, :n] = v / np.maximum(v.sum(axis=1, keepdims=True), 1e-12)
        self._rows = np.arange(n_trees)

    def fast_proba(self, feats):
        """
        Meme resultat que model.predict_proba (verifie : ecart 0 sur le jeu de
        test), sans les verifications de scikit-learn a chaque appel.
        Mesure : 26,5 ms -> moins de 1 ms par main.
        """
        if not hasattr(self, "_rows"):
            self._pack_forest()
        # scikit-learn compare en float32 : on reproduit exactement ce calcul
        x = np.asarray(feats, dtype=np.float32).astype(np.float64)
        node = np.zeros(len(self._rows), np.int64)
        while True:
            left = self._left[self._rows, node]
            active = left != -1                      # arbres pas encore sur une feuille
            if not active.any():
                break
            go_left = x[self._feat[self._rows, node]] <= self._thr[self._rows, node]
            nxt = np.where(go_left, left, self._right[self._rows, node])
            node = np.where(active, nxt, node)
        return self._val[self._rows, node].mean(axis=0)

    def predict(self, key, landmarks):
        """
        key : identifiant stable de la main ("Gauche" / "Droite").
        Retourne (geste, confiance) apres moyenne glissante + seuil.
        """
        hist = self._history.setdefault(key, deque(maxlen=self.window))
        hist.append(self.raw_probabilities(landmarks))
        avg = np.mean(hist, axis=0)
        best = int(np.argmax(avg))
        conf = float(avg[best])
        if conf < self.threshold:
            return "Unknown", conf
        return self.classes[best], conf
