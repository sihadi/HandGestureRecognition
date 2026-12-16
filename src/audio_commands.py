"""
Reconnaissance de commandes vocales simples, dans un thread separe.

Pipeline audio (equivalent du pipeline image) :
  1. Acquisition   : microphone, 16 kHz mono (sounddevice)
  2. Pretraitement : filtre passe-haut Butterworth (supprime ronflement / souffle grave)
  3. VAD           : detection d'activite vocale par energie (RMS) avec
                     estimation adaptative du bruit de fond
  4. Reconnaissance: Vosk (hors-ligne) avec une GRAMMAIRE restreinte aux
                     mots de commande -> rapide et robuste
  5. Decision      : mot reconnu -> commande canonique (OUVRE, FERME, OK...)

Le thread audio ne bloque jamais la boucle video : les commandes sont
deposees dans une file (queue) lue par la boucle principale.

Test hors-ligne sur un fichier :  python src/audio_commands.py --wav fichier.wav
"""

import json
import queue
import threading
import time
import wave
from collections import deque

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

import config

try:
    import sounddevice as sd
except Exception:  # pas de PortAudio
    sd = None

try:
    from vosk import KaldiRecognizer, Model, SetLogLevel
    SetLogLevel(-1)
except Exception:
    Model = None


class AudioPreprocessor:
    """Filtre passe-haut + VAD par energie (fonctionne bloc par bloc)."""

    def __init__(self, sample_rate=config.AUDIO_SAMPLE_RATE,
                 block_ms=config.AUDIO_BLOCK_MS):
        self.sos = butter(4, config.HIGHPASS_CUTOFF_HZ, btype="highpass",
                          fs=sample_rate, output="sos")
        self.zi = sosfilt_zi(self.sos) * 0.0
        self.noise_floor = 0.003
        self.hangover_blocks = max(1, config.VAD_HANGOVER_MS // block_ms)
        self.silence_count = 0
        self.in_speech = False
        self.rms = 0.0

    def filter(self, block):
        """block : float32 dans [-1, 1]. Filtrage avec etat (pas de clic entre blocs)."""
        out, self.zi = sosfilt(self.sos, block, zi=self.zi)
        return out.astype(np.float32)

    def vad(self, block):
        """
        Retourne (parole_active, debut_segment, fin_segment).
        Le bruit de fond est suivi par une moyenne exponentielle lente,
        mise a jour uniquement pendant les silences.
        """
        self.rms = float(np.sqrt(np.mean(block ** 2)) + 1e-9)
        threshold = max(self.noise_floor * config.VAD_THRESHOLD_FACTOR, config.VAD_MIN_RMS)
        voiced = self.rms > threshold
        started = ended = False

        if voiced:
            self.silence_count = 0
            if not self.in_speech:
                self.in_speech = started = True
        else:
            self.noise_floor = 0.95 * self.noise_floor + 0.05 * self.rms
            if self.in_speech:
                self.silence_count += 1
                if self.silence_count >= self.hangover_blocks:
                    self.in_speech = False
                    ended = True
        return self.in_speech, started, ended


class VoiceCommandListener(threading.Thread):
    """
    Thread d'ecoute. Etats possibles (attribut .status) :
      "CHARGEMENT", "ECOUTE", "PAROLE", "DESACTIVE",
      "MICRO ABSENT", "MODELE ABSENT", "ERREUR"
    """

    def __init__(self, model_dir=config.VOSK_MODEL_DIR):
        super().__init__(daemon=True, name="audio")
        self.model_dir = model_dir
        self.sample_rate = config.AUDIO_SAMPLE_RATE
        self.block = int(self.sample_rate * config.AUDIO_BLOCK_MS / 1000)
        self.commands = queue.Queue()        # (horodatage, commande, texte brut)
        self.enabled = threading.Event()
        self.enabled.set()
        self._stop = threading.Event()
        self._raw = queue.Queue(maxsize=200)
        self.status = "CHARGEMENT"
        self.error = ""
        self.level = 0.0                     # niveau micro (0..1) pour l'affichage
        self.last_text = ""
        self._wav = None
        self._wav_lock = threading.Lock()

    # -- API pour la boucle principale ---------------------------------
    def get_commands(self):
        """Recupere toutes les commandes reconnues depuis le dernier appel."""
        out = []
        while True:
            try:
                out.append(self.commands.get_nowait())
            except queue.Empty:
                return out

    def toggle(self):
        if self.enabled.is_set():
            self.enabled.clear()
        else:
            self.enabled.set()
        return self.enabled.is_set()

    def stop(self):
        self._stop.set()

    def start_recording(self, path):
        with self._wav_lock:
            self._wav = wave.open(str(path), "wb")
            self._wav.setnchannels(1)
            self._wav.setsampwidth(2)
            self._wav.setframerate(self.sample_rate)

    def stop_recording(self):
        with self._wav_lock:
            if self._wav is not None:
                self._wav.close()
                self._wav = None

    # -- reconnaissance -------------------------------------------------
    @staticmethod
    def build_recognizer(model, sample_rate):
        """Recognizer Vosk limite aux mots de commande (+ [unk] pour le reste)."""
        grammar = sorted(set(config.VOICE_COMMANDS)) + ["[unk]"]
        rec = KaldiRecognizer(model, sample_rate, json.dumps(grammar, ensure_ascii=False))
        rec.SetWords(True)
        return rec

    @staticmethod
    def parse_result(result_json):
        """Extrait les commandes d'un resultat Vosk (avec seuil de confiance par mot)."""
        res = json.loads(result_json)
        found = []
        words = res.get("result", [])
        # Les commandes sont prononcees isolement : un long segment est une
        # conversation, la grammaire forcerait sinon des mots proches (faux positifs).
        if len(words) > config.VOICE_MAX_SEGMENT_WORDS:
            return found, res.get("text", "")
        for w in words:
            word = w.get("word", "")
            if word in config.VOICE_COMMANDS and w.get("conf", 1.0) >= config.VOICE_MIN_WORD_CONF:
                found.append(config.VOICE_COMMANDS[word])
        return found, res.get("text", "")

    def _emit(self, result_json):
        cmds, text = self.parse_result(result_json)
        if text:
            self.last_text = text
        for cmd in cmds:
            self.commands.put((time.time(), cmd, text))

    def _audio_callback(self, indata, frames, time_info, status):
        try:
            self._raw.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass  # on prefere perdre un bloc que bloquer le flux

    def run(self):
        if Model is None:
            self.status, self.error = "MODELE ABSENT", "paquet vosk non installe"
            return
        if not self.model_dir.exists():
            self.status, self.error = "MODELE ABSENT", f"{self.model_dir.name} introuvable"
            return
        if sd is None:
            self.status, self.error = "MICRO ABSENT", "sounddevice indisponible"
            return
        try:
            model = Model(str(self.model_dir))
            rec = self.build_recognizer(model, self.sample_rate)
        except Exception as exc:
            self.status, self.error = "ERREUR", str(exc)
            return

        pre = AudioPreprocessor(self.sample_rate)
        preroll = deque(maxlen=max(1, config.VAD_PREROLL_MS // config.AUDIO_BLOCK_MS))

        try:
            stream = sd.InputStream(samplerate=self.sample_rate, channels=1,
                                    dtype="float32", blocksize=self.block,
                                    callback=self._audio_callback)
            stream.start()
        except Exception as exc:
            msg = str(exc)
            if "Unanticipated host error" in msg:
                # Cas typique sous Windows : acces micro refuse aux applis de bureau
                msg = ("Micro bloque par Windows : Parametres > Confidentialite > "
                       "Microphone > autoriser les applis de bureau")
            self.status, self.error = "MICRO ABSENT", msg
            print("[Audio]", msg)
            return

        self.status = "ECOUTE"
        mute_msg = ("Micro muet (silence total) : touche F4 / volume d'entree "
                    "dans Parametres > Son")
        silent_blocks = 0
        try:
            while not self._stop.is_set():
                try:
                    block = self._raw.get(timeout=0.2)
                except queue.Empty:
                    continue

                with self._wav_lock:
                    if self._wav is not None:
                        self._wav.writeframes((np.clip(block, -1, 1) * 32767).astype(np.int16).tobytes())

                # Micro coupe par le systeme : le flux s'ouvre mais reste quasi nul (< 2e-4,
                # un micro actif capte toujours au moins ~1e-3 de bruit ambiant)
                silent_blocks = silent_blocks + 1 if np.abs(block).max() < 2e-4 else 0
                if silent_blocks * config.AUDIO_BLOCK_MS >= 3000:
                    self.error = mute_msg
                elif self.error == mute_msg:
                    self.error = ""

                if not self.enabled.is_set():
                    self.status, self.level = "DESACTIVE", 0.0
                    rec.Reset()
                    continue

                clean = pre.filter(block)
                speaking, started, ended = pre.vad(clean)
                self.level = min(1.0, pre.rms * 12)
                pcm = (np.clip(clean, -1, 1) * 32767).astype(np.int16).tobytes()

                if started:  # on envoie aussi le debut du mot (pre-roll)
                    for b in preroll:
                        rec.AcceptWaveform(b)
                    preroll.clear()

                if speaking:
                    self.status = "PAROLE"
                    if rec.AcceptWaveform(pcm):
                        self._emit(rec.Result())
                elif ended:
                    rec.AcceptWaveform(pcm)
                    self._emit(rec.FinalResult())
                    rec.Reset()
                    self.status = "ECOUTE"
                else:
                    preroll.append(pcm)
                    self.status = "ECOUTE"
        except Exception as exc:
            self.status, self.error = "ERREUR", str(exc)
        finally:
            stream.stop()
            stream.close()
            self.stop_recording()


# ----------------------------------------------------------------------
# Test hors-ligne : meme pipeline applique a un fichier WAV
# ----------------------------------------------------------------------
def recognize_wav(path, model_dir=config.VOSK_MODEL_DIR):
    """Applique filtre + VAD + Vosk a un WAV mono 16 bits. Retourne les commandes."""
    from scipy.signal import resample_poly

    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        if wf.getnchannels() > 1:
            data = data.reshape(-1, wf.getnchannels())[:, 0]
    audio = data.astype(np.float32) / 32768.0
    if sr != config.AUDIO_SAMPLE_RATE:
        audio = resample_poly(audio, config.AUDIO_SAMPLE_RATE, sr).astype(np.float32)

    model = Model(str(model_dir))
    rec = VoiceCommandListener.build_recognizer(model, config.AUDIO_SAMPLE_RATE)
    pre = AudioPreprocessor()
    block = int(config.AUDIO_SAMPLE_RATE * config.AUDIO_BLOCK_MS / 1000)
    preroll = deque(maxlen=max(1, config.VAD_PREROLL_MS // config.AUDIO_BLOCK_MS))
    found = []

    def emit(js):
        cmds, text = VoiceCommandListener.parse_result(js)
        found.extend(cmds)
        if text:
            print(f"  texte reconnu : '{text}' -> {cmds}")

    # silence final pour laisser le VAD cloturer le dernier segment
    audio = np.concatenate([audio, np.zeros(config.AUDIO_SAMPLE_RATE, dtype=np.float32)])
    for i in range(0, len(audio) - block + 1, block):
        clean = pre.filter(audio[i:i + block])
        speaking, started, ended = pre.vad(clean)
        pcm = (np.clip(clean, -1, 1) * 32767).astype(np.int16).tobytes()
        if started:
            for b in preroll:
                rec.AcceptWaveform(b)
            preroll.clear()
        if speaking:
            if rec.AcceptWaveform(pcm):
                emit(rec.Result())
        elif ended:
            rec.AcceptWaveform(pcm)
            emit(rec.FinalResult())
            rec.Reset()
        else:
            preroll.append(pcm)
    return found


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test des commandes vocales")
    parser.add_argument("--wav", help="fichier WAV a analyser (sinon : micro en direct)")
    args = parser.parse_args()

    if args.wav:
        print("Commandes :", recognize_wav(args.wav))
    else:
        listener = VoiceCommandListener()
        listener.start()
        print("Parlez (ouvre, ferme, ok, stop, gauche, droite). Ctrl+C pour quitter.")
        try:
            while True:
                for t, cmd, text in listener.get_commands():
                    print(f"{time.strftime('%H:%M:%S')}  {cmd:7s}  ('{text}')")
                if listener.status in ("MODELE ABSENT", "MICRO ABSENT", "ERREUR"):
                    print("Etat :", listener.status, listener.error)
                    break
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        listener.stop()
