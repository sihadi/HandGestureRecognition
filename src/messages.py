"""
Communication par gestes : chaque geste (ou combinaison des deux mains)
correspond a un message, affiche en grand et lu a voix haute.

  - MessageEngine : choisit le message courant a partir des gestes stables.
  - Speaker       : synthese vocale hors ligne (voix Windows, System.Speech)
                    dans un processus PowerShell persistant, pour ne jamais
                    bloquer la boucle video.
"""

import base64
import queue
import subprocess
import sys
import threading
import time
import unicodedata

import config


def ascii_text(s):
    """OpenCV putText ne gere pas les accents : 'À bientôt' -> 'A bientot'."""
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")


class MessageEngine:
    """
    Le message n'est valide qu'apres MESSAGE_CONFIRM_S de geste tenu (evite les
    messages parasites pendant qu'on change de geste), puis reste affiche
    MESSAGE_DISPLAY_S apres que le geste a disparu, pour laisser le temps de lire.
    """

    def __init__(self):
        self.combos = {}
        for (a, b), msg in config.COMBO_MESSAGES.items():
            self.combos[(a, b)] = msg
            self.combos.setdefault((b, a), msg)
        self.reset()

    def reset(self):
        self.candidate, self.candidate_t = None, 0.0
        self.current, self.current_t = None, 0.0     # (texte, source), dernier instant tenu
        self.held = False                            # le geste du message est-il tenu ?

    def _target(self, stable_hands):
        by_side = {hd["side"]: hd["gesture"] for hd in stable_hands
                   if hd["gesture"] != "Unknown"}
        g, d = by_side.get("Gauche"), by_side.get("Droite")
        if g and d and (g, d) in self.combos:
            return self.combos[(g, d)], "combinaison 2 mains"
        parts = [(side, config.GESTURE_MESSAGES.get(by_side[side]))
                 for side in ("Gauche", "Droite") if side in by_side]
        parts = [(s, m) for s, m in parts if m]
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0][1], f"main {parts[0][0].lower()}"
        if parts[0][1] == parts[1][1]:
            return parts[0][1], "2 mains"
        return f"{parts[0][1]}. {parts[1][1]}", "2 mains"

    def update(self, stable_hands, now=None):
        """Met a jour le message ; retourne son texte s'il vient d'apparaitre (a prononcer)."""
        now = time.time() if now is None else now
        target = self._target(stable_hands)
        if target != self.candidate:
            self.candidate, self.candidate_t = target, now
        if target != self.current:
            self.held = False
        if target is None or now - self.candidate_t < config.MESSAGE_CONFIRM_S:
            return None
        is_new = target != self.current or not self.held
        self.current, self.current_t, self.held = target, now, True
        return target[0] if is_new else None

    def display(self, now=None):
        """(texte_ascii, source, intensite 0..1) ou None si rien a afficher."""
        now = time.time() if now is None else now
        if self.current is None:
            return None
        age = now - self.current_t
        if age > config.MESSAGE_DISPLAY_S:
            self.current, self.held = None, False
            return None
        fade = 1.0 if age < 0.3 else max(0.35, 1 - age / config.MESSAGE_DISPLAY_S)
        return ascii_text(self.current[0]), self.current[1], fade


# Script PowerShell : lit une phrase par ligne (base64 UTF-8) et la prononce.
_PS_SCRIPT = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -eq '%CULTURE%' } | Select-Object -First 1
if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }
[Console]::Out.WriteLine('READY'); [Console]::Out.Flush()
while ($true) {
  $line = [Console]::In.ReadLine()
  if ($line -eq $null -or $line -eq 'QUIT') { break }
  $txt = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($line))
  $s.Speak($txt)
  [Console]::Out.WriteLine('DONE'); [Console]::Out.Flush()
}
"""


class Speaker:
    """Synthese vocale non bloquante. Inactive (sans erreur fatale) si indisponible."""

    def __init__(self, enabled=config.TTS_ENABLED):
        self.enabled = enabled
        self.error = None
        self.speaking = False
        self.last_end = 0.0
        self._last = {}                      # texte -> instant de la derniere lecture
        self._queue = queue.Queue()
        self._proc = None
        if sys.platform != "win32":
            self.error = "synthese vocale : Windows uniquement"
            return
        threading.Thread(target=self._run, daemon=True, name="tts").start()

    def _start_process(self):
        script = _PS_SCRIPT.replace("%CULTURE%", config.TTS_VOICE_CULTURE)
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        self._proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="ascii", errors="ignore",
            creationflags=subprocess.CREATE_NO_WINDOW)
        if self._proc.stdout.readline().strip() != "READY":
            raise RuntimeError("PowerShell n'a pas demarre")

    def _run(self):
        try:
            self._start_process()
        except Exception as e:               # PowerShell / System.Speech introuvable
            self.error = f"synthese vocale indisponible : {e}"
            return
        while True:
            txt = self._queue.get()
            while txt is not None and not self._queue.empty():
                txt = self._queue.get()      # retard accumule : on garde la plus recente
            if txt is None:
                break
            self.speaking = True
            try:
                self._proc.stdin.write(base64.b64encode(txt.encode("utf-8")).decode() + "\n")
                self._proc.stdin.flush()
                self._proc.stdout.readline()  # 'DONE' quand la phrase est finie
            except Exception as e:
                self.error = f"synthese vocale arretee : {e}"
                break
            finally:
                self.speaking = False
                self.last_end = time.time()

    def say(self, txt):
        if not self.enabled or self.error or not txt:
            return
        now = time.time()
        if now - self._last.get(txt, 0.0) < config.TTS_REPEAT_S:
            return
        self._last[txt] = now
        self._queue.put(txt)

    def toggle(self):
        self.enabled = not self.enabled

    def mic_should_ignore(self):
        """Vrai pendant que le PC parle (le micro ne doit pas le prendre pour une commande)."""
        return self.speaking or time.time() - self.last_end < config.TTS_MUTE_MIC_MARGIN_S

    def close(self):
        self._queue.put(None)
        if self._proc is not None:
            try:
                self._proc.stdin.write("QUIT\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=2)
            except Exception:
                self._proc.kill()
