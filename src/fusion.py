"""
Fusion des deux modalites : geste (vision) + commande vocale (audio).

Principe (fusion "tardive" au niveau decision) :
  - Une commande vocale ouvre une fenetre de confirmation de FUSION_WINDOW_S.
  - L'action n'est executee que si un geste COMPATIBLE est vu pendant
    cette fenetre (sur la main suivie si "gauche"/"droite" a ete dit).
  - Sinon la commande est rejetee : la voix seule ne suffit pas
    (robustesse aux faux positifs audio, ex. bruit ou conversation).

Table de fusion :
  voix "ouvre"  + Main ouverte          -> objet virtuel OUVERT
  voix "ferme"  + Poing ferme           -> objet virtuel FERME
  voix "stop"   + Main ouverte (paume)  -> systeme EN PAUSE
  voix "ok"     + OK ou Pouce leve      -> validation / reprise
  voix "gauche" / "droite"              -> choisit la main suivie (immediat)
"""

import time
from collections import Counter, deque

import config

REQUIRED_GESTURES = {
    "OUVRE": {"Open Hand"},
    "FERME": {"Fist"},
    "STOP": {"Open Hand"},
    "OK": {"OK", "Thumbs Up"},
}

GREEN, ORANGE, RED, CYAN = (80, 220, 80), (0, 165, 255), (60, 60, 255), (255, 200, 0)


def gesture_fr(label):
    return config.GESTURE_NAMES_FR.get(label, label)


class FusionEngine:
    def __init__(self, window=config.FUSION_WINDOW_S):
        self.window = window
        self.object_state = "FERME"      # objet virtuel pilote par geste + voix
        self.system_state = "ACTIF"      # ACTIF / PAUSE
        self.focus = None                # None, "Gauche" ou "Droite"
        self.pending = None              # (commande, instant)
        self.last_action = ("En attente d'une commande vocale...", (200, 200, 200), 0.0)
        self.voice_history = deque(maxlen=5)
        self.gesture_history = deque(maxlen=5)
        self.gesture_counter = Counter()
        self.actions_done = 0

    # -- evenements ----------------------------------------------------
    def on_voice(self, command, source="micro", now=None):
        now = now or time.time()
        self.voice_history.appendleft((time.strftime("%H:%M:%S"), command, source))

        if command in ("GAUCHE", "DROITE"):
            self.focus = "Gauche" if command == "GAUCHE" else "Droite"
            self._set_action(f"Main suivie : {self.focus}", CYAN, now)
            return

        if self.system_state == "PAUSE" and command != "OK":
            self._set_action(f"'{command}' ignore : systeme en PAUSE (dire OK + geste OK)", ORANGE, now)
            return

        self.pending = (command, now)
        expected = " / ".join(gesture_fr(g) for g in sorted(REQUIRED_GESTURES[command]))
        self._set_action(f"'{command}' entendu -> faites : {expected}", ORANGE, now)

    def on_gesture_event(self, side, gesture):
        """Appele quand un geste devient stable sur une main (historique + compteur)."""
        self.gesture_counter[gesture] += 1
        self.gesture_history.appendleft((time.strftime("%H:%M:%S"), side, gesture))

    def update(self, hands, now=None):
        """
        hands : liste de dicts {"side": "Gauche"/"Droite", "gesture": str, "conf": float}
        Verifie si la commande vocale en attente est confirmee par un geste.
        """
        if self.pending is None:
            return
        now = now or time.time()
        command, t0 = self.pending

        candidates = hands
        if self.focus is not None:
            candidates = [h for h in hands if h["side"] == self.focus]

        for h in candidates:
            if h["gesture"] in REQUIRED_GESTURES[command]:
                self._execute(command, h, now)
                self.pending = None
                return

        if now - t0 > self.window:
            target = f" (main {self.focus})" if self.focus else ""
            self._set_action(f"'{command}' rejete : geste non confirme{target}", RED, now)
            self.pending = None

    # -- actions -------------------------------------------------------
    def _execute(self, command, hand, now):
        how = f"voix + {gesture_fr(hand['gesture'])} ({hand['side']})"
        self.actions_done += 1
        if command == "OUVRE":
            self.object_state = "OUVERT"
            self._set_action(f"OUVERTURE confirmee : {how}", GREEN, now)
        elif command == "FERME":
            self.object_state = "FERME"
            self._set_action(f"FERMETURE confirmee : {how}", GREEN, now)
        elif command == "STOP":
            self.system_state = "PAUSE"
            self._set_action(f"PAUSE : {how}", RED, now)
        elif command == "OK":
            if self.system_state == "PAUSE":
                self.system_state = "ACTIF"
                self._set_action(f"REPRISE : {how}", GREEN, now)
            else:
                self._set_action(f"VALIDATION : {how}", GREEN, now)

    def _set_action(self, text, color, now):
        self.last_action = (text, color, now)

    def pending_info(self, now=None):
        """Texte + progression (0..1) de la fenetre de confirmation en cours."""
        if self.pending is None:
            return None
        now = now or time.time()
        command, t0 = self.pending
        return command, min(1.0, (now - t0) / self.window)

    def reset_counters(self):
        self.gesture_counter.clear()
        self.gesture_history.clear()
        self.voice_history.clear()
