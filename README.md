# Projet A – SAM et MedSAM pour annoter les lésions de la bouche

Projet final du cours *Deep Learning: Methods and Applications* (Aivancity, PGE4).

Pour entraîner une IA qui repère le cancer de la bouche, des médecins doivent dessiner à la main le contour de chaque lésion sur des photos. C'est long. L'idée « expert-in-the-loop » est que l'IA propose un contour et que le médecin le corrige seulement si besoin.

**Notre question** : est-ce que SAM et MedSAM peuvent dessiner un bon contour de lésion à partir d'un simple rectangle ou de quelques clics, et peut-on repérer automatiquement les contours ratés ?

---

## 1. Les données (pas dans ce dépôt)

Nous utilisons le dataset du Sri Lanka publié sur Zenodo : 3 000 photos de bouche prises au téléphone, 714 patients, 4 classes (sain, bénin, OPMD, cancer), avec les contours des lésions au format COCO.

- **Accès** : les fichiers sont en accès restreint. Il faut un compte Zenodo avec une adresse institutionnelle et faire une demande sur https://zenodo.org/records/10664056 (réponse en 2 à 3 jours ouvrables).
- **Licence** : CC BY-NC-ND 4.0. Pas d'usage commercial, et **interdiction de republier les images, les masques ou les prédictions**. C'est pour ça que ce dépôt ne contient que du code et des tableaux de scores.
- **Article à citer** : Piyarathne N. et al. (2024). *A comprehensive dataset of annotated oral cavity images for diagnosis of oral cancer and oral potentially malignant disorders*. Oral Oncology, 156, 106946. https://doi.org/10.1016/j.oraloncology.2024.106946

---

## 2. Organisation

**Sur GitHub** (ce dépôt) : les notebooks, ce README et les tableaux de résultats (fichiers `.csv`, `.json`, `.md`).

**Sur Google Drive**, dans un dossier `projet_A` :

```
projet_A/
├── donnees/              les fichiers du dataset + ce qu'on en a tiré (découpage, masques, prompts)
├── predictions_sam/      les masques prédits par SAM, un sous-dossier par prompt
├── predictions_medsam/   les masques prédits par MedSAM, un sous-dossier par prompt
├── resultats/            les scores (csv, json) et le dossier figures/
└── notebooks/            les notebooks Colab
```

Les sous-dossiers de prédictions s'appellent `rectangle`, `clics_fixes_1`, `clics_fixes_3`, `clics_fixes_5`, `clics_interactifs_1`, `clics_interactifs_3`, `clics_interactifs_5`, `clics_interactifs_10`.

**Règle commune pour les masques prédits** : un PNG noir et blanc par lésion, de la même taille que la photo, avec **le même nom que le vrai masque** (par exemple `R-01-01_l1.png`). C'est ce qui permet à l'évaluation de retrouver chaque paire.

---

## 3. Avant de lancer

1. Placer les 4 fichiers du dataset (`Images.zip`, `Annotation.json`, `Imagewise_Data.csv`, `Patientwise_Data.csv`) dans `projet_A/donnees/`.
2. Si le dossier `projet_A` est partagé avec vous : dans Drive, clic droit → *Organiser* → *Ajouter un raccourci* → *Mon Drive*. Les notebooks le cherchent dans `/content/drive/MyDrive/projet_A`.
3. Dans Colab : *Exécution* → *Modifier le type d'exécution* → **GPU T4** (nécessaire pour SAM et MedSAM).

---

## 4. Ordre d'exécution

| Ordre | Notebook | Auteur | Ce qu'il fait | Ce qu'il produit |
|---|---|---|---|---|
| 1 | `00_preparation_donnees_et_evaluation.ipynb` (partie préparation) | Marie | Vérifie les données, fixe la correspondance des classes, découpe train / val / test **par patient** (70 / 15 / 15 %, stratifié, graine 42), transforme les contours en masques | `donnees/decoupage_patients.csv`, `donnees/masques.zip`, `donnees/index_masques.csv`, `resultats/correspondance_classes.json` |
| 2 | `01_sam_medsam_rectangles.ipynb` | Ashton | Installe SAM et MedSAM, calcule le rectangle de chaque lésion, premier test | `donnees/prompts_rectangles.csv`, `resultats/test_rapide_rectangles.csv` |
| 3 | `02_sam_clics_evaluation.ipynb` | Ashton | Simule les clics (fixes et interactifs), lance SAM sur les 505 lésions du test avec rectangles et clics, trace la courbe des clics | `predictions_sam/<prompt>/`, `donnees/prompts_clics.csv`, `resultats/sam_par_lesion.csv`, `resultats/sam_par_classe.csv`, `resultats/sam_clics_interactifs.csv` |
| 4 | `evaluation_MedSAM&Calul_Score_incertitude.ipynb` | Sidibé | Lance MedSAM avec les rectangles et calcule le score d'incertitude (rectangles légèrement décalés) | `predictions_medsam/rectangle/`, `resultats/medsam_rectangles.csv`, `resultats/medsam_rectangles_par_classe.csv`, `resultats/medsam_rectangles_pires_cas.csv` |
| 5 | `02_medsam_clics_evaluation.ipynb` | Sidibé | Lance MedSAM avec les mêmes clics que SAM | `predictions_medsam/<prompt>/`, `resultats/medsam_par_lesion.csv`, `resultats/medsam_par_classe.csv`, `resultats/medsam_clics_interactifs.csv` |
| 6 | `03_incertitude_correlation.ipynb` | Sidibé | Vérifie si l'incertitude repère les contours ratés (Spearman, AUROC, comparaison avec la taille de la lésion, scénario de relecture par le médecin) | `resultats/incertitude_correlation.csv`, `resultats/incertitude_quintiles.csv`, `resultats/incertitude_tri_expert.csv`, `resultats/figures/incertitude_medsam.png` et `.pdf` |
| 7 | `00_preparation_donnees_et_evaluation.ipynb` (partie évaluation) | Marie | Compare chaque masque prédit au vrai masque (Dice, IoU), par classe, avec une baseline ; fige les résultats ; fait le tableau final SAM contre MedSAM | `resultats/evaluation_par_lesion.csv`, `resultats/evaluation_par_classe.csv`, `resultats/evaluation_fiche.json`, `resultats/tableau_final_sam_vs_medsam.csv`, `resultats/comparaison_sam_medsam.csv`, `resultats/tableau_final.md` |
| 8 | `00_preparation_donnees_et_evaluation.ipynb` (dernières cellules) | Marie | Analyse du Dice selon la taille de la lésion ; score d'incertitude pour SAM (même méthode que pour MedSAM) et scénario de relecture par le médecin (GPU T4) | `resultats/dice_selon_taille.csv`, `resultats/figures/dice_selon_taille.png`, `resultats/sam_incertitude_par_lesion.csv`, `resultats/sam_incertitude_correlation.csv`, `resultats/sam_incertitude_quintiles.csv`, `resultats/sam_incertitude_tri_expert.csv`, `resultats/figures/incertitude_sam.png` |

L'évaluation (étape 7) dure environ une heure, car elle relit tous les masques prédits depuis le Drive.

---

## 5. Comment on évalue

- **Ensemble** : les 505 lésions du **test** (108 patients). Les photos saines n'ont pas de lésion, elles ne sont pas évaluées.
- **Scores** : Dice et IoU entre le masque prédit et le vrai masque (de 0 à 1). Un masque est jugé **acceptable** si son Dice est ≥ 0,8.
- **Baseline** : le rectangle de la lésion rempli en entier, sans modèle. SAM et MedSAM doivent faire mieux.
- **Intervalles de confiance** : bootstrap par patient (2 000 tirages, graine 42), parce que les lésions d'un même patient se ressemblent.
- **Comparaison SAM / MedSAM** : sur les mêmes lésions, test de Wilcoxon apparié.

### Reproductibilité

- Le découpage par patient et le bootstrap utilisent tous la graine **42**.
- L'évaluation écrit une fiche `resultats/evaluation_fiche.json` : date, versions des bibliothèques, réglages, et une empreinte MD5 des vrais masques et de chaque dossier de prédictions. Si un fichier change, son empreinte change : on sait alors que les résultats doivent être recalculés.
- Seuls les résultats marqués **complets** (aucune prédiction manquante) sont utilisés dans le rapport.

---

## 6. Principaux résultats

Les tableaux complets, avec les intervalles de confiance, sont dans `resultats/tableau_final.md`.

| Méthode (505 lésions du test) | Dice moyen [IC 95 %] |
|---|---|
| Baseline (rectangle rempli) | 0,698 [0,685 – 0,713] |
| SAM, rectangle | 0,719 [0,691 – 0,745] |
| MedSAM, rectangle | 0,542 [0,512 – 0,570] |
| SAM, 10 clics interactifs | 0,892 [0,884 – 0,900] |
| MedSAM, 10 clics interactifs | 0,694 [0,672 – 0,715] |

- **SAM est significativement meilleur que MedSAM** avec un rectangle et avec des clics interactifs, dans les trois classes (test de Wilcoxon apparié, p < 0,001). Avec 10 clics interactifs, SAM fait mieux sur 99 % des lésions. Avec des clics fixes, il n'y a pas de différence significative.
- Avec un rectangle, le Dice moyen de SAM n'est pas nettement supérieur à celui de la baseline (intervalles qui se chevauchent), mais SAM produit deux fois plus de masques acceptables (44 % contre 20 %).
- MedSAM avec un rectangle fait moins bien que la baseline sur ces photos de téléphone. Il a été entraîné surtout sur des images médicales (scanners, IRM…), très différentes.
- Les clics interactifs sont la méthode la plus efficace : il faut en médiane 4 clics à SAM pour un masque acceptable (67 % des lésions après 5 clics, 94 % après 10).
- **Taille des lésions** : avec un rectangle, SAM a du mal sur les petites lésions (Dice ≈ 0,67 pour les 60 % les plus petites, sous la baseline pour les 20 % les plus petites) et réussit mieux les grandes (≈ 0,79). Avec 10 clics, SAM reste ≥ 0,87 quelle que soit la taille. MedSAM avec 10 clics baisse sur les plus grandes lésions (0,652).
- **Incertitude de MedSAM** : le score va dans le bon sens (Spearman −0,43, AUROC 0,67 pour repérer les contours ratés), mais il ne fait pas mieux que la simple petitesse de la lésion (AUROC 0,70). Comme 84 % des contours de MedSAM sont ratés, relire en priorité les 20 % les plus incertains n'attrape que 23 % des échecs (20 % au hasard).
- **Incertitude de SAM** : le meilleur score est celui que SAM donne lui-même, son **IoU prédit** : il repère les contours ratés avec une AUROC de 0,83 [0,79 – 0,87], bien mieux que la taille de la lésion (0,65). Le score par rectangles décalés fait moins bien (0,67). Si le médecin relit la moitié des contours, ceux dont SAM est le moins sûr, il attrape 71 % des contours ratés (50 % au hasard). Ce score ne coûte rien : SAM le renvoie avec chaque masque.

---

## 7. Limites

- Seulement 15 lésions de cancer (OCA) dans le test : les scores de cette classe sont très incertains.
- La classe « bénin » du dataset n'est pas exactement la « variation normale » du sujet du cours.
- Les clics et les rectangles sont simulés à partir des vrais contours, pas tracés par de vrais médecins.
- Le score d'incertitude par perturbation utilise un seul type de perturbation (rectangle décalé).
- Les scores d'incertitude ont été testés avec le prompt rectangle seulement, pas avec les clics.

---

## 8. Équipe

- **Marie Ediawo** : données, masques, découpage, évaluation, tableau final, analyse selon la taille, incertitude de SAM, README
- **Ashton Meuret** : rectangles, clics simulés, SAM, courbe des clics
- **Ali Sidibé** : MedSAM, score d'incertitude de MedSAM, analyse de l'incertitude

Encadrement : Dr. Anuradha Kar.
