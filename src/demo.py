"""
DEMO LIVE MULTIMODALE : reconnaissance de gestes (2 mains, G/D) + commandes vocales.

Pipeline (une iteration de la boucle = une image) :
  1. Capture video (OpenCV, 640x480, effet miroir)
  2. Pretraitement optionnel (Gaussien / median / CLAHE / gamma)     [touche P]
  3. Detection des mains + 21 keypoints (MediaPipe Hands, 2 mains max)
  4. Identification Main Gauche / Main Droite (handedness MediaPipe)
  5. Classification du geste (Random Forest ou regles) + stabilisation
  6. Thread audio en parallele (micro -> filtre -> VAD -> Vosk)
  7. Fusion geste + voix (une commande vocale doit etre confirmee par un geste)
  8. Affichage annote : squelette, geste, main, confiance, FPS, voix, fusion
  9. Communication par gestes : message par geste / combinaison des 2 mains,
     affiche en grand et lu a voix haute                              [touche T]

Lancement :  python src/demo.py            (webcam + micro)
Options   :  --no-audio, --camera 1, --video fichier.mp4, --complexity 0,
             --benchmark 200 (mesure de FPS sans fenetre)
"""

import argparse
import shutil
import subprocess
import threading
import time
from collections import defaultdict

import cv2
import mediapipe as mp

import config
import hud
import image_preprocessing as preproc
from audio_commands import VoiceCommandListener
from fusion import FusionEngine
from gesture_classifier import GestureClassifier
from messages import MessageEngine, Speaker

# Touches 1..6 : commandes vocales simulees (secours si le micro ne marche pas)
SIMULATED_VOICE = {ord("1"): "OUVRE", ord("2"): "FERME", ord("3"): "OK",
                   ord("4"): "STOP", ord("5"): "GAUCHE", ord("6"): "DROITE"}


def parse_args():
    ap = argparse.ArgumentParser(description="Demo geste + voix")
    ap.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    ap.add_argument("--video", help="fichier video a utiliser a la place de la webcam")
    ap.add_argument("--backend", default=config.CAMERA_BACKEND, choices=("MSMF", "DSHOW", "ANY"),
                    help="API camera OpenCV (Windows : MSMF recommande)")
    ap.add_argument("--no-audio", action="store_true", help="desactive le micro")
    ap.add_argument("--no-tts", action="store_true",
                    help="ne lit pas les messages a voix haute (reactivable avec T)")
    ap.add_argument("--no-flip", action="store_true", help="pas d'effet miroir")
    ap.add_argument("--complexity", type=int, default=config.MODEL_COMPLEXITY, choices=(0, 1))
    ap.add_argument("--benchmark", type=int, default=0,
                    help="traite N images sans fenetre et affiche le FPS moyen")
    ap.add_argument("--snapshot", help="enregistre la derniere image affichee (PNG)")
    return ap.parse_args()


class ThreadedCamera:
    """
    Lit la webcam dans un thread a part : pendant que la boucle principale
    traite l'image N, la camera acquiert deja l'image N+1. Sans cela, le temps
    d'attente de la camera et le temps de traitement s'additionnent.
    read() rend toujours l'image la PLUS RECENTE (jamais deux fois la meme).
    """

    def __init__(self, cap):
        self.cap = cap
        self.cond = threading.Condition()
        self.frame, self.ok, self.seq, self.read_seq = None, True, 0, 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True, name="camera")
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            with self.cond:
                self.ok, self.frame = ok, frame
                self.seq += 1
                self.cond.notify_all()
            if not ok:
                break

    def read(self):
        with self.cond:
            self.cond.wait_for(lambda: self.seq != self.read_seq or not self.ok, timeout=2.0)
            if self.seq == self.read_seq or self.frame is None:
                return False, None
            self.read_seq = self.seq
            return self.ok, self.frame

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


def open_capture(args):
    if args.video:
        cap = cv2.VideoCapture(args.video)
    else:
        # Sous Windows, Media Foundation (MSMF) livre 30 images/s alors que
        # DirectShow plafonnait a ~11 images/s sur la machine de test.
        backend = getattr(cv2, f"CAP_{args.backend}", cv2.CAP_ANY)
        cap = cv2.VideoCapture(args.camera, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    if not cap.isOpened():
        raise RuntimeError("Impossible d'ouvrir la webcam / la video.")
    # La video de secours est lue au rythme de la boucle ; la webcam en parallele
    return cap if args.video else ThreadedCamera(cap)


def assign_sides(multi_landmarks, multi_handedness):
    """
    Associe chaque main a "Gauche" ou "Droite".
    MediaPipe suppose une image miroir (selfie) : c'est notre cas, donc son
    label correspond directement a la main reelle de l'utilisateur.
    Si les deux mains recoivent le meme label (erreur ponctuelle), on tranche
    avec la position : dans l'image miroir, la main gauche est a gauche.
    """
    hands = []
    for lms, handed in zip(multi_landmarks, multi_handedness):
        cls = handed.classification[0]
        side = "Gauche" if cls.label == "Left" else "Droite"
        hands.append({"side": side, "score": cls.score, "landmarks": lms.landmark,
                      "wrist_x": lms.landmark[0].x})
    if len(hands) == 2 and hands[0]["side"] == hands[1]["side"]:
        hands.sort(key=lambda hd: hd["wrist_x"])
        hands[0]["side"], hands[1]["side"] = "Gauche", "Droite"
    return hands


class Recorder:
    """Enregistrement de la demo : video (AVI) + audio (WAV), fusion via ffmpeg si present."""

    FPS = 20

    def __init__(self, listener):
        self.listener = listener
        self.writer = None

    @property
    def active(self):
        return self.writer is not None

    def start(self, frame_size):
        config.RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.base = config.RECORDINGS_DIR / f"demo_{stamp}"
        self.writer = cv2.VideoWriter(str(self.base) + ".avi",
                                      cv2.VideoWriter_fourcc(*"MJPG"), self.FPS, frame_size)
        if self.listener is not None and self.listener.is_alive():
            self.listener.start_recording(str(self.base) + ".wav")
        self.t0, self.written = time.time(), 0
        print(f"[REC] Enregistrement -> {self.base}.avi")

    def write(self, frame):
        # On duplique/saute des images pour garder un debit fixe synchronise avec l'audio
        target = int((time.time() - self.t0) * self.FPS)
        while self.written < target:
            self.writer.write(frame)
            self.written += 1

    def stop(self):
        if self.writer is None:
            return
        self.writer.release()
        self.writer = None
        wav = self.base.with_suffix(".wav")
        if self.listener is not None:
            self.listener.stop_recording()
        if wav.exists() and shutil.which("ffmpeg"):
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", f"{self.base}.avi",
                            "-i", str(wav), "-c:v", "libx264", "-c:a", "aac", "-shortest",
                            f"{self.base}.mp4"], check=False)
        print(f"[REC] Termine : {self.base}.avi" + (" + .wav" if wav.exists() else ""))


def main():
    args = parse_args()
    cap = open_capture(args)

    classifier = GestureClassifier()
    fusion = FusionEngine()
    mode_idx = 0

    listener = None
    if not args.no_audio:
        listener = VoiceCommandListener()
        listener.start()

    recorder = Recorder(listener)
    messages = MessageEngine()
    speaker = Speaker(enabled=config.TTS_ENABLED and not args.no_tts and not args.benchmark)
    mp_hands = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=config.MAX_NUM_HANDS,
        model_complexity=args.complexity,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )

    # Suivi de stabilite par main (pour l'historique et le compteur)
    streak = {"Gauche": 0, "Droite": 0}
    last_label = {"Gauche": None, "Droite": None}
    announced = {"Gauche": None, "Droite": None}

    last_voice = None
    show_history = True
    fps, prev_t = 0.0, time.perf_counter()
    n_frames, n_detect, t_start = 0, 0, time.perf_counter()
    stage_ms = defaultdict(float)           # temps cumule par etape (diagnostic FPS)
    tick = time.perf_counter

    def lap(name, t0):
        stage_ms[name] += (tick() - t0) * 1000
        return tick()
    window = "Hand Gesture + Voice - Demo multimodale"
    canvas = None

    try:
        while True:
            t = tick()
            ok, frame = cap.read()
            t = lap("1 attente camera", t)
            if not ok:
                if args.video:                       # video de secours : on boucle
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                print("Flux camera interrompu.")
                break
            if frame.shape[1] != config.FRAME_WIDTH:
                frame = cv2.resize(frame, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            if not args.no_flip and not args.video:
                frame = cv2.flip(frame, 1)

            # 2. Pretraitement
            mode = preproc.MODES[mode_idx]
            frame = preproc.apply(frame, mode)
            t = lap("2 pretraitement", t)

            # 3-4. Detection + Gauche/Droite
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = mp_hands.process(rgb)
            t = lap("3 MediaPipe", t)

            hands_info = []
            if results.multi_hand_landmarks:
                n_detect += 1
                for hd in assign_sides(results.multi_hand_landmarks, results.multi_handedness):
                    # 5. Classification + stabilisation
                    gesture, conf = classifier.predict(hd["side"], hd["landmarks"])
                    hd.update(gesture=gesture, conf=conf)
                    hands_info.append(hd)
            t = lap("5 classification", t)

            seen = {hd["side"] for hd in hands_info}
            for side in ("Gauche", "Droite"):
                if side not in seen:                 # main perdue : on oublie son historique
                    classifier.reset(side)
                    streak[side], last_label[side], announced[side] = 0, None, None

            for hd in hands_info:
                s, g = hd["side"], hd["gesture"]
                streak[s] = streak[s] + 1 if g == last_label[s] else 1
                last_label[s] = g
                if streak[s] == config.STABLE_FRAMES and g != "Unknown" and g != announced[s]:
                    announced[s] = g
                    fusion.on_gesture_event(s, g)

            # 6. Commandes vocales (thread audio -> file)
            if listener is not None:
                for t_cmd, cmd, _txt in listener.get_commands():
                    if speaker.mic_should_ignore():  # le micro a entendu le PC parler
                        continue
                    fusion.on_voice(cmd, "micro", t_cmd)
                    last_voice = (cmd, "micro", t_cmd)

            # 7. Fusion (seuls les gestes stables comptent)
            stable = [hd for hd in hands_info if streak[hd["side"]] >= config.STABLE_FRAMES]
            fusion.update(stable)

            # 9. Communication par gestes : message + lecture a voix haute
            spoken = messages.update(stable)
            if spoken:
                speaker.say(spoken)

            t = lap("6-7 audio + fusion", t)

            # 8. Affichage
            now = time.perf_counter()
            inst = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now
            fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst

            for hd in hands_info:
                hud.draw_hand(frame, hd["landmarks"], hd["side"], hd["gesture"], hd["conf"],
                              focused=(fusion.focus == hd["side"]))
            if not hands_info:
                hud.draw_no_hand(frame)
            shown = messages.display()
            if shown:
                hud.draw_message(frame, shown, speaker.enabled and not speaker.error)
            hud.draw_help(frame)

            if listener is None:
                a_status, a_level, a_err = "DESACTIVE", 0.0, "audio desactive (--no-audio) : touches 1-6"
            else:
                a_status, a_level = listener.status, listener.level
                a_err = listener.error and f"{listener.error} -> touches 1-6"
            # Le panneau change lentement : on le redessine 1 image sur 3
            # (economise ~8 ms par image ; l'image camera, elle, est a jour)
            if canvas is None or n_frames % 3 == 0:
                panel = hud.build_panel(frame.shape[0], {
                    "fps": fps, "preproc": mode, "clf_mode": classifier.mode,
                    "hands": hands_info, "audio_status": a_status, "audio_level": a_level,
                    "audio_error": a_err, "last_voice": last_voice, "fusion": fusion,
                    "show_history": show_history, "recording": recorder.active,
                    "tts": ("indisponible" if speaker.error else
                            "ON" if speaker.enabled else "OFF"),
                })
            canvas = cv2.hconcat([frame, panel])
            if recorder.active:
                recorder.write(canvas)

            t = lap("8 dessin", t)
            n_frames += 1
            if args.benchmark:
                if n_frames % 50 == 0:
                    print(f"  images {n_frames:4d} : FPS lisse {fps:5.1f}  audio={a_status}")
                if n_frames >= args.benchmark:
                    break
                continue

            cv2.imshow(window, canvas)
            key = cv2.waitKey(1) & 0xFF
            t = lap("9 fenetre", t)
            if key in (ord("q"), 27):                # Q ou Echap : quitter proprement
                break
            elif key == ord("p"):
                mode_idx = (mode_idx + 1) % len(preproc.MODES)
            elif key == ord("m"):
                classifier.toggle_mode()
            elif key == ord("a") and listener is not None:
                listener.toggle()
            elif key == ord("t"):
                speaker.toggle()
            elif key == ord("h"):
                show_history = not show_history
            elif key == ord("c"):
                fusion.reset_counters()
            elif key == ord("r"):
                recorder.stop() if recorder.active else recorder.start(
                    (canvas.shape[1], canvas.shape[0]))
            elif key in SIMULATED_VOICE:
                cmd = SIMULATED_VOICE[key]
                fusion.on_voice(cmd, "clavier")
                last_voice = (cmd, "clavier", time.time())
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break                                # fenetre fermee a la souris
    finally:
        recorder.stop()
        speaker.close()
        if listener is not None:
            listener.stop()
        cap.release()
        mp_hands.close()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    print(f"\nImages traitees : {n_frames} en {elapsed:.1f}s -> FPS moyen {n_frames / elapsed:.1f}")
    print(f"Images avec main detectee : {n_detect} ({100 * n_detect / max(n_frames, 1):.0f}%)")
    print("Compteur de gestes :", dict(fusion.gesture_counter))
    if n_frames:
        print("Temps moyen par image et par etape :")
        for name in sorted(stage_ms):
            print(f"  {name:20s} {stage_ms[name] / n_frames:6.1f} ms")
    if args.snapshot and canvas is not None:
        cv2.imwrite(args.snapshot, canvas)
        print("Capture enregistree :", args.snapshot)


if __name__ == "__main__":
    main()
