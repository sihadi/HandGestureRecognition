# Rapport de vérification et d'amélioration – Démo live

Sujet n°8 – Hand Gesture Recognition + commandes vocales. Ce rapport suit l'ordre de travail de la section 6 du cahier des charges : analyser, vérifier, planifier, implémenter, tester.

---

## 1. Analyse du code existant

| Fichier | Rôle |
|---|---|
| `src/hand_detection.py` | Test MediaPipe : squelette d'une main, message « No hand detected » |
| `src/collect_data.py` | Collecte des 21 keypoints (x, y, z) dans `data/gestures.csv` : 6 gestes × 300 exemples |
| `src/preprocessing.py` | Nettoyage et normalisation (poignet à l'origine, mise à l'échelle par la distance max) |
| `src/train_model.py` | Random Forest (200 arbres), découpage 80/20 stratifié |
| `src/evaluate_model.py` | Métriques, matrice de confusion, importance des keypoints |
| `src/predict.py` | Démo live : 1 main, geste et confiance, moyenne glissante sur 5 frames, FPS |

### Points techniques inspectés (section 3.2)

| Point | Constat |
|---|---|
| Bibliothèque vision | MediaPipe Hands 0.10.21 + OpenCV 4.11 |
| Bibliothèque audio | Aucune. `sounddevice` figure dans les dépendances mais n'est jamais utilisé |
| Webcam / micro | Webcam `VideoCapture(0)` avec effet miroir. Pas de micro |
| Classification | Random Forest sur 63 coordonnées normalisées, seuil de confiance à 0,70 |
| FPS | Valeur instantanée affichée, sans lissage |
| Threads | Aucun (pas d'audio) |
| Cas d'erreur | Webcam absente : exception. Pas de main : message affiché. Pas d'audio |

## 2. Tableau de vérification (section 3.1)

| Fonctionnalité | Avant (code existant) | Après (`src/demo.py`) | Critère |
|---|---|---|---|
| Détection de main en temps réel | ✅ 1 seule main (`max_num_hands=1`) | ✅ jusqu'à 2 mains | Au moins une main détectée en live |
| Affichage des 21 keypoints | ✅ dessin MediaPipe par défaut | ✅ squelette coloré par main, bouts des doigts mis en évidence | Points et connexions visibles |
| Distinction Gauche / Droite | ❌ absente | ✅ « Main Gauche » / « Main Droite » sur chaque main | Label clair |
| Reconnaissance de gestes (≥ 3) | ⚠️ 6 gestes, **mais 24,4 % de réussite sur la main opposée** | ✅ 6 gestes + Index pointé, 99,4 % sur les deux mains | Au moins 3 gestes |
| Fluidité (FPS) | ⚠️ non mesurée, valeur instantanée instable | ✅ **23–28 FPS** en régime établi (moyenne lissée affichée) | ≥ 15 FPS |
| Gestion de l'absence de main | ✅ « No Hand Detected » | ✅ message centré et rappel dans le panneau | Message clair |
| Commandes vocales | ❌ absente | ✅ 6 commandes, Vosk hors ligne | 2 à 3 commandes reconnues |
| Fusion geste + voix | ❌ absente | ✅ une commande vocale doit être confirmée par un geste | Les deux modalités sont prises en compte |

### Bugs et manques identifiés

1. **L'environnement `.venv` ne démarre pas sur cette machine.** Il a été créé sur un autre poste et pointe vers `C:\Users\pc\...\Python312`. Correction : nouvel environnement `.venv-demo` (Python 3.10), versions figées dans `requirements-demo.txt`.
2. **Le modèle ne reconnaît qu'une seule main.** Il a été entraîné avec une seule main. Sur des mains miroir, c'est-à-dire l'autre main, il ne trouve le bon geste que dans **24,4 %** des cas. Correction : augmentation miroir (x → −x) à l'entraînement. Résultat : 99,4 % sur les deux mains.
3. `max_num_hands=1` : impossible de gérer deux mains.
4. Le Random Forest est appelé avec `n_jobs=-1` à chaque frame. Le coût de création des threads dépasse le gain sur une seule prédiction. Correction : `n_jobs=1` à l'inférence.
5. Avec DirectShow, la caméra plafonne à 11,5 images/s sur ce PC, contre 30 avec Media Foundation (MSMF). La démo utilise donc MSMF ; le choix reste modifiable avec `--backend`.
6. Environnement, pas le code : **l'accès au micro est bloqué pour les applications de bureau dans Windows** (`NonPackaged = Deny`). La démo l'indique à l'écran et fournit un secours clavier (touches 1 à 6). Voir le README.

## 3. Plan d'amélioration (réalisé)

| Priorité | Élément | État |
|---|---|---|
| **P1** | Distinction Main Gauche / Main Droite (handedness MediaPipe, tranchée par la position si les deux mains reçoivent le même label) | ✅ |
| **P1** | Au moins 5 gestes : Main ouverte, Poing fermé, Pouce levé, Pouce baissé, Victoire, OK, plus Index pointé en bonus | ✅ |
| **P1** | Commandes vocales : ouvre, ferme, ok, stop, gauche, droite, avec filtre passe-haut, VAD et thread séparé | ✅ |
| **P1** | Affichage : squelette, geste, main, confiance, FPS, dernière commande vocale | ✅ |
| P2 | Prétraitement activable (touche P) : Gaussien, médian, CLAHE, gamma automatique, combiné | ✅ |
| P2 | Stabilisation : moyenne glissante sur 7 frames par main, seuil à 0,60, geste validé après 5 frames stables | ✅ |
| P2 | Multi-mains (2) avec labels indépendants | ✅ |
| P2 | Messages « aucune main » et « micro inactif / bloqué » | ✅ |
| P3 | Historique des 5 derniers gestes et des 5 dernières commandes, compteur par geste | ✅ |
| P3 | Touches : P, M, A, R, H, C, 1–6, Q / Échap | ✅ |
| P3 | Enregistrement de la démo : vidéo AVI et audio WAV (fusionnés en MP4 si ffmpeg est présent) | ✅ |
| + | Classifieur à règles géométriques (touche M) pour expliquer le principe et servir de secours | ✅ |
| + | Mode `--video` pour rejouer une vidéo de secours | ✅ |

## 4. Tests réalisés

### Gestes (jeu de test, 360 exemples × 2 avec les miroirs)

| Modèle | Main d'origine | Main opposée (miroir) |
|---|---|---|
| Ancien RF | 99,4 % | **24,4 %** |
| Nouveau RF (augmentation miroir) | 99,4 % | **99,4 %** |
| Règles géométriques (1800 exemples) | 88,6 % | 88,6 % |

Geste bonus « Index pointé » : 3 faux déclenchements sur 1800 exemples (0,2 %).

### Audio (même chaîne que le live : passe-haut → VAD → Vosk), sur des fichiers vocaux de synthèse en français

| Test | Résultat |
|---|---|
| 6 commandes isolées | 6/6 ✅ |
| Séquence des 6 commandes | 6/6 dans l'ordre ✅ |
| Phrase contenant « ouvre » au milieu d'une conversation | ignorée ✅ (segment de plus de 3 mots) |
| Phrase sans commande (« il fait beau… ») | ignorée ✅ (avant correction : faux « ferme » à 0,57 de confiance) |
| Bruit blanc, SNR 20 dB | 6/6 |
| Bruit blanc, SNR 10 dB | 5/6 |
| Bruit blanc, SNR 5 dB | 2/6 (limite connue) |

### Fusion : 8 scénarios, tous conformes

« ouvre » + mauvais geste : en attente, puis exécution dès que le bon geste apparaît. « ferme » sans geste : rejet après 2,5 s. « gauche » puis « ferme » : seule la main gauche est prise en compte. « stop » + paume : pause. En pause, « ouvre » est ignoré et « ok » + pouce levé fait reprendre.

### Live (webcam réelle)

- 640×480 : **23 à 26 FPS** avec le thread audio, **27 à 29 FPS** sans (`--benchmark 400`, FPS mesuré par tranche de 50 images). MediaPipe prend environ 23 ms par image.
- **Session live réelle de 14 min, avec des mains** : une main détectée sur 71 % des images, et les 7 gestes reconnus au moins une fois. **FPS moyen 9,7, sous l'objectif.** Cause : `predict_proba` de scikit-learn coûtait 26,5 ms par main, à cause des vérifications refaites à chaque appel. Correction : interrogation directe des 200 arbres (`GestureClassifier.fast_proba`). Probabilités identiques (écart 0,0 sur le jeu de test), 6,7 ms par main. **FPS avec des mains à re-mesurer en live.**
- Point d'attention : l'ouverture de la caméra prend parfois jusqu'à 20 s. Une fois, le flux a été lent juste après l'ouverture (5,6 FPS en moyenne sur 200 images). **Le jour J, lancer la démo une minute avant de présenter.**
- Message « aucune main » vérifié.
- **À valider par l'étudiante devant la webcam** : la reconnaissance des gestes sur ses propres mains et la distinction G/D en conditions réelles. Le test automatique n'a pas pu utiliser de vraies mains.
- **Micro réel : à tester une fois l'accès autorisé dans Windows.**

## 5. Critères de validation finale (section 7)

| Critère | Niveau | État |
|---|---|---|
| Main Gauche et Main Droite | Obligatoire | ✅ implémenté, à confirmer en live |
| Au moins 5 gestes distincts | Obligatoire | ✅ 7 gestes |
| Keypoints visibles et stables | Obligatoire | ✅ |
| Affichage geste + main + FPS | Obligatoire | ✅ |
| Au moins 3 commandes vocales | Obligatoire | ✅ 6/6 sur fichiers ; micro réel après autorisation Windows |
| ≥ 15 FPS | Obligatoire | ✅ 23–28 FPS |
| Code propre, commenté, lançable | Obligatoire | ✅ `lancer_demo.bat` |
| Prétraitement activable | Recommandé | ✅ |
| Multi-mains + stabilisation | Recommandé | ✅ |
| Historique / compteur / touches | Bonus | ✅ et enregistrement |

## 6. Deuxième collecte et réentraînement

Constat en live : le geste affiché était souvent « Geste inconnu ». L'ancien script de collecte ne permettait plus d'ajouter d'exemples, car il s'arrêtait à 300 par geste. Il a été réécrit : les exemples s'ajoutent au fichier, et « Index pointé » devient un geste appris.

Session de collecte : +150 exemples pour chacun des 7 gestes, en variant la main, la distance et l'angle. Total : 2 850 exemples.

| Mesure | Ancien modèle (v2) | Nouveau modèle (v3) |
|---|---|---|
| Bonnes réponses sur les 900 nouveaux exemples | **50,2 %** | appris |
| Confiance < 60 % (« Geste inconnu ») | 39,2 % des nouveaux exemples | 2,0 % du jeu de test |
| Précision sur le jeu de test, 7 gestes, deux mains | – | **98,8 %** (14 erreurs sur 1 140) |
| Pouce levé / pouce baissé sur les nouveaux exemples | 7 % / 0 % | 100 % / 98,9 % (rappel) |
| Index pointé | règle géométrique | appris, 100 % |

Sauvegardes : `models/random_forest_v2_miroir.joblib` (modèle précédent) et `data/gestures_backup_avant_collecte.csv` (données avant la collecte).

## 7. Optimisation de la fluidité

Deuxième session live (3 min 20, mains visibles sur 92 % des images) : 13,4 FPS. Le détail par étape est maintenant affiché à la fermeture de la démo.

| Étape | Avant | Après | Correction |
|---|---|---|---|
| Classification (par main) | 26,5 ms | **0,8 ms** | les 200 arbres sont parcourus en un seul calcul NumPy ; probabilités identiques (écart 0) |
| Dessin de l'interface | 14,6 ms | **5,6 ms** | pas de contour de texte sur le panneau ; panneau redessiné 1 image sur 3 |
| Attente de la caméra | en série avec le traitement | en parallèle | lecture de la webcam dans un thread séparé |
| MediaPipe | 26 à 35 ms | inchangé | limite matérielle : réduire l'image ou passer en `--complexity 0` n'apporte rien |

Mesure sans main, sur un processeur i7-7600U (2 cœurs) déjà occupé à 68 % par d'autres programmes : **16,5 FPS** avec l'audio, **18,3 FPS** sans.

**Pour la présentation**, fermer Chrome, le fond d'écran animé Lively et SQL Server (si vous ne l'utilisez pas), et brancher le chargeur : un portable sur batterie bride son processeur.

Troisième session live (4 min, mains visibles sur 89 % des images) : **18,0 FPS en moyenne, objectif ≥ 15 atteint.** Temps par image : MediaPipe 41,3 ms, dessin 7,1 ms, attente de la caméra 4,1 ms, classification 0,4 ms.

## 8. Micro

L'accès au micro est désormais autorisé dans Windows, mais **toutes les entrées audio renvoient un silence quasi total** (pic inférieur à 0,0001). Le micro interne est coupé au niveau du système : touche F4 (micro barré) ou volume d'entrée à 0. La démo le détecte maintenant après 3 s de silence total et affiche « Micro muet » dans le panneau. Les commandes vocales n'ont donc pas encore été testées au vrai micro, seulement sur des fichiers audio.
