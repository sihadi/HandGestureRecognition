# Hand Gesture Recognition + Commandes vocales (Sujet 8)

Démo live multimodale. Elle reconnaît les gestes des deux mains (Gauche / Droite) à la webcam et des commandes vocales en français au micro, puis fusionne les deux.

## Lancer la démo

Double-cliquer sur **`lancer_demo.bat`**, ou dans un terminal :

```bat
.venv-demo\Scripts\python.exe src\demo.py
```

| Option | Effet |
|---|---|
| `--no-audio` | sans micro (les touches 1–6 simulent la voix) |
| `--no-tts` | ne lit pas les messages à voix haute au démarrage (réactivable avec `T`) |
| `--video secours.mp4` | rejoue une vidéo au lieu de la webcam (démo de secours) |
| `--camera 1` | autre webcam |
| `--backend DSHOW` | autre API caméra si MSMF pose problème |
| `--complexity 0` | modèle MediaPipe plus léger (PC lent) |
| `--benchmark 300` | mesure le FPS sans fenêtre |

### ⚠️ Autoriser le micro (une seule fois)

Windows bloque actuellement le micro pour les applications de bureau. Pour le débloquer : **Paramètres → Confidentialité et sécurité → Microphone →** activer **« Autoriser les applications de bureau à accéder à votre microphone »**.

Pour tester le micro seul : `.venv-demo\Scripts\python.exe src\audio_commands.py`

## Touches

| Touche | Action |
|---|---|
| `Q` / `Échap` | quitter proprement |
| `P` | prétraitement : AUCUN → GAUSSIEN → MEDIAN → CLAHE → GAMMA AUTO → COMPLET |
| `M` | classifieur : Random Forest ↔ règles géométriques |
| `A` | couper / réactiver l'audio |
| `T` | activer / couper la lecture à voix haute des messages |
| `R` | démarrer / arrêter l'enregistrement (`recordings/`) |
| `H` | afficher / masquer l'historique |
| `C` | remettre à zéro l'historique et les compteurs |
| `1`…`6` | voix simulée : ouvre, ferme, ok, stop, gauche, droite |

## Gestes reconnus

Main ouverte, Poing fermé, Pouce levé, Pouce baissé, Victoire, OK, et en bonus Index pointé.

## Communication par gestes (pour les personnes qui ne parlent pas)

Chaque geste tenu environ 0,6 s affiche un message en grand en bas de l'image, puis le PC le lit à voix haute. La voix française de Windows (Hortense) est utilisée hors ligne, sans rien installer. Le message reste affiché 4 s pour laisser le temps de le lire.

| Geste | Message |
|---|---|
| Main ouverte | Bonjour |
| Poing fermé | J'ai besoin d'aide |
| Pouce levé | Oui |
| Pouce baissé | Non |
| Victoire | Merci |
| OK | Tout va bien |
| Index pointé | Je veux ceci |

**Combinaisons des deux mains** (prioritaires, l'ordre gauche/droite ne compte pas) :

| Gestes | Message |
|---|---|
| Poing + Poing | Urgence ! Appelez quelqu'un |
| Main ouverte + Main ouverte | Attendez, s'il vous plaît |
| Pouce levé + Pouce levé | C'est parfait |
| Pouce baissé + Pouce baissé | Je ne suis pas content |
| Victoire + Victoire | À bientôt |
| Index + Index | Regardez là-bas |
| Pouce levé + Victoire | Merci beaucoup |
| Main ouverte + Pouce levé | Bonjour, je vais bien |
| Main ouverte + Poing | J'ai mal |
| Poing + Index | J'ai faim |
| OK + Index | J'ai soif |
| Main ouverte + Pouce baissé | Je ne comprends pas |

Deux mains sans combinaison prévue : les deux messages sont enchaînés (« Tout va bien. Merci »).

Les messages se modifient dans `src/config.py` (`GESTURE_MESSAGES`, `COMBO_MESSAGES`). Les accents sont prononcés à l'oral et retirés seulement à l'affichage. Évitez d'y mettre les mots de commande vocale. Les commandes entendues pendant que le PC parle sont de toute façon ignorées.

Limite : ce n'est pas la langue des signes (LSF), qui compte des centaines de signes souvent en mouvement. Ici, 7 postures fixes et leurs combinaisons servent de code de communication simple.

## Scénario de démo (fusion geste + voix)

Une commande vocale **n'agit que si elle est confirmée par le bon geste dans les 2,5 s**. La barre orange du panneau montre le temps restant.

| Dire… | puis faire… | Résultat |
|---|---|---|
| « ouvre » | Main ouverte | Objet → **OUVERT** |
| « ferme » | Poing fermé | Objet → **FERMÉ** |
| « stop » | Paume ouverte | Système → **PAUSE** (les autres commandes sont alors ignorées) |
| « ok » | OK ou Pouce levé | Validation, ou **reprise** après une pause |
| « gauche » / « droite » | – | seule cette main compte pour la confirmation |

Exemple à présenter : dire « droite », dire « ouvre » en montrant la main **gauche** ouverte (rejet), puis recommencer avec la main **droite** ouverte (confirmé).

## Architecture

```
src/
  demo.py               boucle principale : capture → prétraitement → MediaPipe → G/D →
                        classification → (thread audio) → fusion → affichage
  config.py             tous les paramètres (seuils, fenêtres, chemins)
  image_preprocessing.py filtres Gaussien / médian, CLAHE, gamma automatique
  gesture_classifier.py Random Forest + règles géométriques + stabilisation par main
  audio_commands.py     thread micro : passe-haut → VAD → Vosk (grammaire restreinte)
  fusion.py             fusion tardive geste + voix, historique, compteurs
  messages.py           communication par gestes : message par geste / combinaison, synthèse vocale
  hud.py                dessin du squelette et du panneau latéral
  collect_data.py, preprocessing.py, train_model.py, evaluate_model.py, predict.py
                        pipeline d'origine (collecte → entraînement → évaluation)
```

### Nouveautés par rapport à la version précédente

- **Deux mains**, chacune étiquetée « Main Gauche » ou « Main Droite » (handedness MediaPipe ; si les deux mains reçoivent le même label, la position tranche).
- **Modèle réentraîné avec augmentation miroir.** L'ancien modèle ne reconnaissait la main opposée qu'à 24 %, le nouveau atteint 99,4 % sur les deux mains. L'ancien modèle est conservé dans `models/random_forest_v1_sans_miroir.joblib`.
- **Commandes vocales hors ligne** avec Vosk (modèle français `models/vosk-model-small-fr-0.22`). Le traitement tourne dans un thread séparé : filtre passe-haut Butterworth à 100 Hz, puis détection d'activité vocale par énergie avec un seuil qui s'adapte au bruit de fond, puis reconnaissance limitée aux 6 commandes. Deux protections contre les faux positifs : confiance d'au moins 0,70 par mot, et pas plus de 3 mots par segment.
- **Fusion** geste + voix, **prétraitement activable**, **stabilisation**, **historique et compteur**, **enregistrement**.

Les résultats des tests sont détaillés dans [RAPPORT_VERIFICATION.md](RAPPORT_VERIFICATION.md).

## Lien avec le cours

| Notion du cours | Où dans le code |
|---|---|
| Image numérique, RGB / BGR, espace LAB | `cv2.cvtColor` (BGR→RGB pour MediaPipe, BGR→LAB pour le contraste) |
| Réduction de bruit par convolution (Gaussien), filtre médian | `image_preprocessing.gaussian_blur`, `median_blur` |
| Contraste : égalisation d'histogramme (CLAHE) | `image_preprocessing.clahe_luminance` |
| Luminosité : correction gamma par LUT | `image_preprocessing.auto_gamma` |
| Extraction de caractéristiques | 21 keypoints, normalisés par translation et mise à l'échelle (`preprocessing.normalize_landmarks`) |
| Décision | Random Forest ou règles (distances entre articulations), puis lissage temporel |
| Pipeline complet | acquisition → prétraitement → analyse → décision, à l'identique pour l'audio |

## Réinstaller l'environnement (autre PC)

MediaPipe 0.10.21 demande **Python 3.9 à 3.12**.

```bat
py -3.10 -m venv .venv-demo
.venv-demo\Scripts\python.exe -m pip install -r requirements-demo.txt
```

Si le dossier `models/vosk-model-small-fr-0.22` manque, le télécharger depuis https://alphacephei.com/vosk/models (vosk-model-small-fr-0.22.zip) et le décompresser dans `models/`.

Pour réentraîner : `cd src`, puis `python preprocessing.py`, `python train_model.py` et `python evaluate_model.py`.
