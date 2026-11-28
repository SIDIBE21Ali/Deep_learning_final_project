# Deep_learning_final_project
Projet final de deep learning : **Projet A, modèles de fondation**.
SAM et MedSAM peuvent-ils dessiner le contour d'une lésion de la bouche à partir d'un rectangle ou de quelques clics ? Et peut-on repérer automatiquement les contours ratés ?

## Organisation
- **Code** : ce dépôt (notebooks Colab).
- **Données, masques, prédictions** : dossier Drive partagé `projet_A` (`donnees`, `predictions_sam`, `predictions_medsam`, `resultats`).
  Licence du dataset CC BY-NC-ND : aucune image, aucun masque, aucune prédiction sur GitHub (voir `.gitignore`).

## Notebooks
| Notebook | Ce qu'il fait | Produit sur le Drive |
|---|---|---|
| `notebooks/01_sam_medsam_rectangles.ipynb` | Installe SAM / MedSAM, calcule les rectangles à partir des masques, premier Dice | `donnees/prompts_rectangles.csv`, `predictions_*/rectangle/`, `resultats/test_rapide_rectangles.csv` |

## Lancer un notebook
1. Dans Drive : clic droit sur `projet_A` → *Ajouter un raccourci* → *Mon Drive*.
2. Ouvrir le notebook dans Colab (*Fichier* → *Ouvrir* → onglet GitHub), avec un GPU T4.
3. Tout exécuter.
