# Project A – SAM vs MedSAM for expert-in-the-loop annotation of oral lesions

Final project for *Deep Learning: Methods and Applications* (Aivancity, PGE4). Supervisor: Dr. Anuradha Kar.

**Question:** can SAM and MedSAM draw an acceptable lesion mask on smartphone photos of the mouth from a single box or a few clicks, and can an uncertainty score tell the expert which masks to check first?

---

## For the reviewer (Dr. Kar)

All results are already computed and stored in the shared Drive folder `projet_A` (`projet_A/resultats/`), so **nothing has to be re-run to check the numbers**: the tables (`tableau_final.md`, `sam_ft_tableau_final.md`, `evaluation_par_classe.csv`, …) can be opened directly in Drive.

1. **Open the shared folder**: <DRIVE_LINK> (use the Google account the folder was shared with).
2. **Add it to your Drive** (Colab only sees shared folders through a shortcut): drive.google.com → *Shared with me* → right-click `projet_A` → *Organize* → *Add shortcut* → *My Drive* → *Add*. Put it directly in *My Drive* and keep the name `projet_A`: the notebooks look for `/content/drive/MyDrive/projet_A`.
3. **Open a notebook in Colab**: colab.research.google.com → *File* → *Open notebook* → *GitHub* tab → paste `https://github.com/SIDIBE21Ali/Deep_learning_final_project` (the repository is private: tick *Include private repos* and authorise Colab on GitHub when asked) → pick the notebook. Run the first cells and accept the Drive access prompt with the same Google account as in step 1.
4. **Quick check (no GPU, a few minutes)**: `05_incertitude_correlation.ipynb` and `06_analyse_echecs.ipynb` only read the result files in `projet_A/resultats/` and recompute the uncertainty and failure analyses (default CPU runtime is enough). They write their tables and figures back under the same names, so running them needs edit access to the folder.
5. **Full reproduction (T4 GPU, several hours)**: *Runtime* → *Change runtime type* → **T4 GPU**, then follow the order in [How to run](#how-to-run). Notebooks 02 and 04 take ≈ 20–30 min each, 08 ≈ 45 min–1 h 15, and the evaluation part of 00 ≈ 1 h. These notebooks overwrite the files in `projet_A` with the new run.

Re-running notebooks rewrites files in `projet_A/resultats/`; the submitted numbers stay unchanged in `projet_A/resultats_FINAL_14dec (frozen copy, do not edit)/`.

---

## Team

| Member | Main contributions |
|---|---|
| Marie Ediawo | Data preparation, class mapping, polygon → mask conversion, patient-level split, evaluation (Dice, IoU, baseline, bootstrap, Wilcoxon), final tables, lesion-size analysis, SAM uncertainty |
| Ashton Meuret | Box and click prompt simulation, zero-shot SAM, clicks-to-acceptable-mask curve, SAM fine-tuning code (notebook `07_sam_finetune_decodeur.ipynb` and `scripts/run_finetune.py`) and fine-tuning run 2 |
| Ali Sidibé | Zero-shot MedSAM, MedSAM uncertainty score, uncertainty analysis, failure analysis, SAM fine-tuning run 1 (prompt encoder + decoder, notebook `08_sam_finetuning.ipynb`), Gradio demo (not in this repository) |

---

## Data and licence

Sri Lankan oral cavity dataset (Piyarathne et al., *Oral Oncology* 156, 106946, 2024; Zenodo record [10664056](https://zenodo.org/records/10664056), restricted access): 3,000 smartphone photos, 714 patients, 4 classes (healthy, benign, OPMD, OCA), lesion contours as COCO polygons.

The licence is **CC BY-NC-ND 4.0**: no image, mask, prediction or model weight is in this repository, and `.gitignore` blocks them (`*.png`, `*.jpg`, `*.zip`, `*.pth`, `*.safetensors`, `data/`, `predictions*/`, …). Everything else lives in the team's shared Google Drive folder `projet_A`:

```
projet_A/
├── donnees/              dataset files + split, masks, prompts
├── predictions_sam/      SAM masks, one sub-folder per prompt
├── predictions_medsam/   MedSAM masks, one sub-folder per prompt
├── predictions_sam_finetune/  fine-tuned SAM masks, run 1 (notebook 08)
├── predictions_sam_ft/   fine-tuned SAM masks, run 2 (created when notebook 07 is run)
├── modeles/              fine-tuned SAM weights written by notebook 08 (run 1) and by notebook 07 if re-run
├── modeles_ft_run2_ashton/  fine-tuned SAM weights of run 2 (notebook 07)
├── resultats/            scores (csv, json, md) and figures/
├── resultats_FINAL_14dec (frozen copy, do not edit)/  read-only snapshot of resultats/ at submission; the numbers in the report come from here
└── notebooks/            Colab copies of the notebooks
```

Predicted masks are one black-and-white PNG per lesion, same size as the photo, **same file name as the ground-truth mask** (e.g. `R-01-01_l1.png`), so the evaluation can pair them.

---

## Repository layout

```
README.md
.gitignore
notebooks/        the 9 notebooks, numbered in run order
scripts/          run_finetune.py (local version of the fine-tuning notebook)
```

| File | Author | What it does | Writes to Drive (`projet_A/…`) |
|---|---|---|---|
| `notebooks/00_preparation_donnees_et_evaluation.ipynb` – preparation | Marie | Checks the data, fixes the class mapping, patient-level split 70/15/15 (stratified, seed 42), polygons → masks | `donnees/decoupage_patients.csv`, `donnees/masques.zip`, `donnees/index_masques.csv`, `resultats/correspondance_classes.json` |
| `notebooks/01_sam_medsam_rectangles.ipynb` | Ashton | Installs SAM and MedSAM, builds the box of every lesion, first Dice | `donnees/prompts_rectangles.csv`, `resultats/test_rapide_rectangles.csv` |
| `notebooks/02_sam_clics_evaluation.ipynb` | Ashton | Simulates fixed and interactive clicks; runs SAM on the 505 test lesions with boxes and clicks; clicks curve | `predictions_sam/<prompt>/`, `donnees/prompts_clics.csv`, `resultats/sam_par_lesion.csv`, `sam_par_classe.csv`, `sam_clics_interactifs.csv` |
| `notebooks/03_medsam_rectangles_incertitude.ipynb` | Ali | MedSAM with boxes + prompt-perturbation uncertainty (10 shifted boxes) | `predictions_medsam/rectangle/`, `resultats/medsam_rectangles*.csv` |
| `notebooks/04_medsam_clics_evaluation.ipynb` | Ali | MedSAM with the same clicks as SAM | `predictions_medsam/<prompt>/`, `resultats/medsam_par_lesion.csv`, `medsam_par_classe.csv`, `medsam_clics_interactifs.csv` |
| `notebooks/05_incertitude_correlation.ipynb` | Ali | Does uncertainty flag failed masks? (Spearman, AUROC, vs lesion size, expert-review scenario) | `resultats/incertitude_*.csv`, `resultats/figures/incertitude_medsam.*` |
| `notebooks/00_preparation_donnees_et_evaluation.ipynb` – evaluation | Marie | Dice/IoU of every prediction vs ground truth, per class, filled-box baseline, bootstrap CIs, Wilcoxon, final table; lesion-size analysis; SAM uncertainty (perturbation and predicted IoU) | `resultats/evaluation_*.csv/json`, `tableau_final*.csv/md`, `dice_selon_taille.csv`, `sam_incertitude_*.csv`, `figures/` |
| `notebooks/06_analyse_echecs.ipynb` | Ali | Failure analysis from the result files (no GPU): failure rates, shape/size/class factors, MedSAM failure modes, effect of clicks | `resultats/echecs/` (tables, figures, `resume_echecs.md`) |
| `notebooks/07_sam_finetune_decodeur.ipynb` | Ashton | Stretch goal, fine-tuning code (run 2): fine-tunes SAM's mask decoder (image encoder frozen) on train, picks the epoch on val, evaluates once on test, compares with SAM/MedSAM, exports the model | `resultats/sam_ft_*`, `predictions_sam_ft/`, `modeles/sam_finetune/` |
| `notebooks/08_sam_finetuning.ipynb` | Ali | Stretch goal, fine-tuning run 1 (numbers quoted in the report): retrains SAM's prompt encoder + mask decoder (image encoder frozen) on train with jittered boxes and simulated correction clicks (BCE + Dice + predicted-IoU loss, batch 16, AdamW lr 5e-5, early stopping on val), evaluates once on the 505 test lesions with the notebook 02 protocol, compares with zero-shot SAM lesion by lesion (patient bootstrap CI, Wilcoxon) | `resultats/sam_finetune_par_lesion.csv`, `_par_classe.csv`, `_clics_interactifs.csv`, `resultats/finetuning/` (history, training curves, zero-shot comparison, figure, summary), `predictions_sam_finetune/`, `modeles/sam_finetune/` |
| `scripts/run_finetune.py` | Ashton | Same code as notebook 07, without Colab (Apple MPS, CUDA or CPU) | same as above, in the folder given as argument |

---

## How to run

1. Put the 4 dataset files (`Images.zip`, `Annotation.json`, `Imagewise_Data.csv`, `Patientwise_Data.csv`) in `projet_A/donnees/`.
2. If `projet_A` is shared with you: Google Drive → *Shared with me* → right-click `projet_A` → *Organize* → *Add shortcut* → *My Drive*. The notebooks look for `/content/drive/MyDrive/projet_A`. Use the same Google account in Colab.
3. Colab → *Runtime* → *Change runtime type* → **T4 GPU**.
4. Run in this order: `00` (preparation) → `01` → `02` → `03` → `04` → `05` → `00` (evaluation, ≈ 1 h) → `06` → `07` and/or `08` (fine-tuning, optional). Notebook `00` is run twice: its first part prepares the data, its second part scores every prediction.

Fine-tuning without Colab (e.g. on a Mac with Apple Silicon, ≈ 1.5–2 h):

```bash
pip install torch transformers pandas numpy scipy scikit-learn matplotlib pillow
python3 scripts/run_finetune.py /path/to/projet_A
```

---

## Evaluation protocol

- **Test set:** 505 lesions (147 benign, 343 OPMD, 15 OCA) from the 108 test patients (94 of them have at least one lesion). Healthy photos have no lesion and are not scored. Train and val are used only for fine-tuning.
- **Scores:** Dice and IoU. A mask is **acceptable** if Dice ≥ 0.8.
- **Baseline:** the ground-truth box filled in, used as a mask.
- **95 % CIs:** bootstrap over patients (2,000 resamples, seed 42). SAM vs MedSAM: paired Wilcoxon test on the same lesions.
- **Reproducibility:** seed 42 everywhere; `resultats/evaluation_fiche.json` stores library versions, settings and an MD5 fingerprint of every prediction folder; only complete runs (505/505) are reported.

---

## Key results (test set, 505 lesions)

| Method | Mean Dice [95 % CI] | Acceptable (Dice ≥ 0.8) |
|---|---|---|
| Baseline · filled box | 0.698 [0.685 – 0.713] | 20 % |
| SAM · box | 0.719 [0.691 – 0.745] | 44 % |
| MedSAM · box | 0.542 [0.512 – 0.570] | 16 % |
| SAM · 10 interactive clicks | 0.892 [0.884 – 0.900] | 92 % |
| MedSAM · 10 interactive clicks | 0.694 [0.672 – 0.715] | 31 % |
| **SAM fine-tuned, run 1 (Ali, prompt encoder + decoder) · box** | **0.843** | **76 %** |
| **SAM fine-tuned, run 1 (Ali, prompt encoder + decoder) · 10 interactive clicks** | **0.922** | **99 %** |
| SAM fine-tuned, run 2 (Ashton, decoder only) · box | 0.834 [0.820 – 0.847] | 72 % |
| SAM fine-tuned, run 2 (Ashton, decoder only) · 10 interactive clicks | 0.893 [0.885 – 0.901] | 90 % |

- Zero-shot **SAM beats MedSAM** with a box and with interactive clicks, in every class (Wilcoxon p < 0.001). With fixed clicks they are equivalent.
- With a box, MedSAM is worse than the filled box: it under-segments these phone photos, which are far from the radiology images it was adapted on.
- SAM needs a median of **4 interactive clicks** for an acceptable mask.
- **Uncertainty:** the prompt-perturbation score works but is weak (AUROC 0.67 for both models, close to lesion size alone). SAM's own **predicted IoU** is much better (AUROC 0.83) and free.
- **Fine-tuning** SAM (image encoder frozen) improves every prompt. It was run twice, with two configurations; both give a box Dice ≈ 0.84:
  - **Run 1** (Ali): prompt encoder + decoder, batch 16, AdamW lr 5e-5, best epoch 8 (chosen on val, early stop after epoch 12), notebook `08_sam_finetuning.ipynb` on a Colab T4. These are the numbers quoted in the report.
  - **Run 2** (Ashton): decoder only, batch 8, 800 training photos, best epoch 1 (chosen on val), run locally on Apple MPS with `scripts/run_finetune.py`, same code as notebook `07_sam_finetune_decodeur.ipynb`.

Full tables: `resultats/tableau_final.md`, `resultats/sam_ft_tableau_final.md` and `resultats/sam_finetune_*` on the Drive. Fine-tuned weights are in the Drive, not in this repository: run 1 in `projet_A/modeles/`, run 2 in `projet_A/modeles_ft_run2_ashton/`.

---

## Limitations

- Boxes and clicks are simulated from the ground truth, not drawn by real experts.
- One expert contour per lesion; 0.8 is a convention.
- Only 15 OCA lesions in the test set; the dataset's "benign" class is not exactly the brief's "normal variation".
- One dataset, ViT-B models only; uncertainty tested with the box prompt only.
- Fine-tuning: one seed per run, no image augmentation, image encoder never retrained, MedSAM not fine-tuned.
