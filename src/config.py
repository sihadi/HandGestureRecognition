"""
Configuration centrale de la demo multimodale (geste + voix).

Tous les parametres reglables sont regroupes ici pour pouvoir
adapter la demo le jour J sans toucher au reste du code.
"""

from pathlib import Path

# ----------------------------------------------------------------------
# Chemins
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "random_forest.joblib"
VOSK_MODEL_DIR = ROOT / "models" / "vosk-model-small-fr-0.22"
RECORDINGS_DIR = ROOT / "recordings"

# ----------------------------------------------------------------------
# Camera / vision
# ----------------------------------------------------------------------
CAMERA_INDEX = 0
CAMERA_BACKEND = "MSMF"       # Windows : MSMF (30 FPS) plutot que DSHOW (~11 FPS)
FRAME_WIDTH = 640           # resolution minimale demandee : 640x480
FRAME_HEIGHT = 480

MAX_NUM_HANDS = 2           # gestion multi-mains (jusqu'a 2)
MODEL_COMPLEXITY = 1        # 0 = plus rapide, 1 = keypoints plus precis
MIN_DETECTION_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.5

# ----------------------------------------------------------------------
# Classification des gestes
# ----------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.60  # en dessous : "Geste inconnu"
SMOOTHING_WINDOW = 7         # moyenne glissante des probabilites (frames)
STABLE_FRAMES = 5            # frames consecutives avant de compter un geste

# Noms affiches (OpenCV ne gere pas les accents avec putText)
GESTURE_NAMES_FR = {
    "Open Hand": "Main ouverte",
    "Fist": "Poing ferme",
    "Thumbs Up": "Pouce leve",
    "Thumbs Down": "Pouce baisse",
    "Victory": "Victoire",
    "OK": "OK",
    "Pointing": "Index pointe",
    "Unknown": "Geste inconnu",
}

# ----------------------------------------------------------------------
# Communication par gestes (aide aux personnes qui ne parlent pas)
# ----------------------------------------------------------------------
# Message associe a chaque geste. Modifiable librement : les accents sont
# prononces par la synthese vocale et retires seulement pour l'affichage.
# Eviter les mots de commande vocale (ouvre, ferme, ok, stop, d'accord,
# gauche, droite) : le micro pourrait les entendre quand le PC parle.
GESTURE_MESSAGES = {
    "Open Hand": "Bonjour",
    "Fist": "J'ai besoin d'aide",
    "Thumbs Up": "Oui",
    "Thumbs Down": "Non",
    "Victory": "Merci",
    "OK": "Tout va bien",
    "Pointing": "Je veux ceci",
}

# Combinaisons des deux mains (Main Gauche, Main Droite) -> message.
# Prioritaires sur les messages d'une seule main. L'ordre des deux gestes
# ne compte pas : ("Fist", "Victory") vaut aussi pour ("Victory", "Fist").
COMBO_MESSAGES = {
    ("Fist", "Fist"): "Urgence ! Appelez quelqu'un",
    ("Open Hand", "Open Hand"): "Attendez, s'il vous plait",
    ("Thumbs Up", "Thumbs Up"): "C'est parfait",
    ("Thumbs Down", "Thumbs Down"): "Je ne suis pas content",
    ("Victory", "Victory"): "À bientôt",
    ("Pointing", "Pointing"): "Regardez là-bas",
    ("Thumbs Up", "Victory"): "Merci beaucoup",
    ("Open Hand", "Thumbs Up"): "Bonjour, je vais bien",
    ("Open Hand", "Fist"): "J'ai mal",
    ("Fist", "Pointing"): "J'ai faim",
    ("OK", "Pointing"): "J'ai soif",
    ("Open Hand", "Thumbs Down"): "Je ne comprends pas",
}

MESSAGE_CONFIRM_S = 0.6      # geste tenu ce temps avant d'afficher / dire le message
MESSAGE_DISPLAY_S = 4.0      # le message reste affiche ce temps apres le geste
TTS_ENABLED = True           # lecture a voix haute au demarrage (touche T)
TTS_REPEAT_S = 3.0           # delai minimal avant de redire le meme message
TTS_VOICE_CULTURE = "fr-FR"  # voix Windows utilisee (ex. Microsoft Hortense)
TTS_MUTE_MIC_MARGIN_S = 0.8  # commandes vocales ignorees pendant / juste apres la parole

# ----------------------------------------------------------------------
# Audio / commandes vocales
# ----------------------------------------------------------------------
AUDIO_SAMPLE_RATE = 16000    # frequence attendue par Vosk
AUDIO_BLOCK_MS = 30          # taille d'un bloc audio (ms)
HIGHPASS_CUTOFF_HZ = 100     # filtre passe-haut : supprime ronflements / souffle grave

# Detection d'activite vocale (VAD) par energie
VAD_THRESHOLD_FACTOR = 3.0   # parole si energie > facteur * bruit de fond
VAD_MIN_RMS = 0.006          # seuil absolu minimal (micro tres silencieux)
VAD_HANGOVER_MS = 450        # silence toleré avant de cloturer un segment
VAD_PREROLL_MS = 250         # audio conserve avant le debut de la parole
VOICE_MIN_WORD_CONF = 0.70   # confiance minimale d'un mot (faux positifs mesures ~0.5-0.6)
VOICE_MAX_SEGMENT_WORDS = 3  # segment plus long = conversation -> ignore (anti faux positifs)

# Mot prononce -> commande canonique
VOICE_COMMANDS = {
    "ouvre": "OUVRE", "ouvrir": "OUVRE", "ouvert": "OUVRE",
    "ferme": "FERME", "fermer": "FERME", "fermé": "FERME",
    "ok": "OK", "okay": "OK", "d'accord": "OK",
    "stop": "STOP", "arrête": "STOP", "arrêter": "STOP",
    "gauche": "GAUCHE",
    "droite": "DROITE",
}

# ----------------------------------------------------------------------
# Fusion geste + voix
# ----------------------------------------------------------------------
FUSION_WINDOW_S = 2.5        # delai pour confirmer une commande vocale par un geste
