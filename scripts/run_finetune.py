#!/usr/bin/env python3
# Projet A · fine-tuning du décodeur de SAM, version LOCALE (Mac Apple Silicon / CPU / CUDA).
# Même code que le notebook 04_sam_finetune_decodeur.ipynb, sans Colab.
#
# Usage :  python3 run_finetune.py /chemin/vers/projet_A
# Le dossier doit contenir :
#   donnees/index_masques.csv, donnees/prompts_rectangles.csv, donnees/masques.zip, donnees/Images.zip
#   resultats/evaluation_par_lesion.csv
# Les résultats sont écrits dans ce même dossier (resultats/sam_ft_*, predictions_sam_ft/, modeles/sam_finetune/).
import sys, os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import matplotlib; matplotlib.use("Agg")
def display(x): print(x.to_string() if hasattr(x, "to_string") else x)

from pathlib import Path

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  À FAIRE UNE FOIS AVANT DE LANCER : le raccourci vers projet_A           ║
# ║                                                                          ║
# ║  projet_A est un dossier PARTAGÉ (il appartient à Marie). Colab ne voit  ║
# ║  un dossier partagé QUE si tu as un raccourci vers lui dans ton Drive.   ║
# ║                                                                          ║
# ║  1. drive.google.com → « Partagés avec moi »                             ║
# ║  2. clic droit sur projet_A → Organiser → Ajouter un raccourci           ║
# ║     → Mon Drive                                                          ║
# ║  3. Dans Colab : connecte-toi avec CE MÊME compte Google, puis           ║
# ║     Exécution → Modifier le type d'exécution → GPU T4 → Tout exécuter.   ║
# ║                                                                          ║
# ║  Le notebook trouve ensuite projet_A tout seul (Mon Drive, sous-dossier, ║
# ║  etc.). S'il ne le trouve pas, il s'arrête et réaffiche ces étapes.      ║
# ║  Si ton raccourci est ailleurs, tu peux aussi écrire le chemin ci-       ║
# ║  dessous, ex. Path("/content/drive/MyDrive/Cours/projet_A").             ║
# ╚══════════════════════════════════════════════════════════════════════════╝
DRIVE_PROJET = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else None   # None = trouvé automatiquement (cellule 1). Sinon, mettre le chemin exact, ex. Path("/content/drive/MyDrive/projet_A")
LOCAL = Path(os.environ.get("PROJET_A_CACHE", "~/projet_A_cache")).expanduser()
SAM_ID = "facebook/sam-vit-base"

# Données d'entraînement (photos tirées au hasard, découpage par patient déjà fait dans l'index)
N_PHOTOS_TRAIN = 800        # None = toutes les photos du train (plus long à préparer, plus de RAM)
N_PHOTOS_VAL = 150          # sert à choisir la meilleure époque

# Entraînement
EPOQUES = 12
BATCH = 8
LR = 5e-5                   # prudent : le décodeur part déjà d'un bon point (SAM pré-entraîné)
WEIGHT_DECAY = 0.01
PATIENCE = 3                # arrêt si le Dice val ne progresse plus pendant 3 époques
BRUIT_RECTANGLE = 0.10      # chaque bord du rectangle bouge de ±10 % de sa taille (évite d'apprendre par cœur)
PART_POINTS = 0.5           # moitié des batchs avec des clics, pour ne pas perdre le mode « clics »
MAX_POINTS = 5

# Évaluation (même protocole que le notebook 02)
N_CLICS_MAX = 10
K_FIXES = [1, 3, 5]
SEUIL = 0.8
SEED = 42

NOM_MODELE = "SAM_FT"                       # nom dans les tableaux
DOSSIER_PRED = "predictions_sam_ft"         # à côté de predictions_sam et predictions_medsam
DOSSIER_EXPORT = "modeles/sam_finetune"

import time, zipfile, shutil, json, copy, random
import numpy as np, pandas as pd, cv2, torch, transformers
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image, ImageOps, ImageFile
from tqdm import tqdm
# N-260-01.jpg (val) est tronquée dans le dataset d'origine (les ~220 dernières lignes, sous la lésion) :
# sans ceci, PIL refuse de la lire et le script s'arrête.
ImageFile.LOAD_TRUNCATED_IMAGES = True

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("torch", torch.__version__, "| transformers", transformers.__version__, "| device", DEVICE)
if DEVICE == "cpu":
    print("⚠️ Pas de GPU : ça va marcher, mais lentement.")

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


assert DRIVE_PROJET is not None and (DRIVE_PROJET / "donnees" / "index_masques.csv").exists(), \
    "Usage : python3 run_finetune.py /chemin/vers/projet_A (dossier contenant donnees/ et resultats/)"
DONNEES, RESULTATS = DRIVE_PROJET / "donnees", DRIVE_PROJET / "resultats"
manquants = [f for f in ["prompts_rectangles.csv", "masques.zip", "Images.zip", "index_masques.csv"] if not (DONNEES / f).exists()]
if not (RESULTATS / "evaluation_par_lesion.csv").exists():
    manquants.append("resultats/evaluation_par_lesion.csv")
assert not manquants, f"Fichiers manquants : {manquants}"
print("✓ données OK :", DRIVE_PROJET)


rect = pd.read_csv(DONNEES / "prompts_rectangles.csv")
rect = rect[rect.x_min >= 0].copy()

def tirer(ens, n):
    photos = sorted(rect.loc[rect.ensemble == ens, "photo"].unique())
    if n is not None and n < len(photos):
        photos = list(np.random.RandomState(SEED).choice(photos, n, replace=False))
    return rect[(rect.ensemble == ens) & rect.photo.isin(photos)].copy()

train, val = tirer("train", N_PHOTOS_TRAIN), tirer("val", N_PHOTOS_VAL)
test = rect[rect.ensemble == "test"].copy()
assert not set(train.patient) & set(test.patient), "fuite : un patient du test est dans le train"
assert not set(val.patient) & set(test.patient), "fuite : un patient du test est dans le val"
for nom, d in [("train", train), ("val", val), ("test", test)]:
    print(f"{nom:5s} {d.photo.nunique():4d} photos, {len(d):4d} lésions", d.classe.value_counts().to_dict())

def extraire(zip_path, dest, garder):
    dest.mkdir(parents=True, exist_ok=True)
    trouves = {}
    with zipfile.ZipFile(zip_path) as z:
        for m in tqdm(z.infolist(), desc=zip_path.name):
            nom = Path(m.filename).name
            if m.is_dir() or nom not in garder or "__MACOSX" in m.filename:
                continue
            cible = dest / nom
            if not cible.exists():
                with z.open(m) as src, open(cible, "wb") as out:
                    out.write(src.read())
            trouves[nom] = cible
    return trouves

tout = pd.concat([train, val, test])
chemins_masques = extraire(DONNEES / "masques.zip", LOCAL / "masques", set(tout.masque))
chemins_photos = extraire(DONNEES / "Images.zip", LOCAL / "images", set(tout.photo))
manque = (set(tout.masque) - set(chemins_masques)) | (set(tout.photo) - set(chemins_photos))
assert not manque, f"{len(manque)} fichiers manquants, ex. {list(manque)[:3]}"
print("✓", len(chemins_masques), "masques,", len(chemins_photos), "photos")

MOY = np.array([123.675, 116.28, 103.53], np.float32); STD = np.array([58.395, 57.12, 57.375], np.float32)

def lire_masque(nom):
    return cv2.imread(str(chemins_masques[nom]), cv2.IMREAD_GRAYSCALE) > 0

def lire_photo(nom, taille):
    with Image.open(chemins_photos[nom]) as im:
        brut = im.convert("RGB")
        if brut.size[::-1] == tuple(taille):
            return np.asarray(brut)
        tourne = ImageOps.exif_transpose(im).convert("RGB")
        if tourne.size[::-1] == tuple(taille):
            return np.asarray(tourne)
    raise ValueError(f"{nom}: photo {brut.size[::-1]} ≠ masque {taille}")

def preparer_sam(img):
    # Recette SAM officielle : plus grand côté -> 1024, normalisation ImageNet, bord noir.
    H, W = img.shape[:2]
    s = 1024 / max(H, W); h, w = int(H * s + 0.5), int(W * s + 0.5)
    x = (np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR), np.float32) - MOY) / STD
    x = np.pad(x, ((0, 1024 - h), (0, 1024 - w), (0, 0)))
    return torch.from_numpy(x).permute(2, 0, 1)[None], {"sx": s, "sy": s, "h": h, "w": w, "H": H, "W": W}

def distance_bord(m):
    return cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]

def cible_256(m, info):
    # Vrai masque (H, W) -> masque 256x256 dans le repère de SAM (redimensionné, bord noir, /4).
    mw = cv2.resize(m.astype(np.float32), (info["w"], info["h"]), interpolation=cv2.INTER_AREA)
    mw = np.pad(mw, ((0, 1024 - info["h"]), (0, 1024 - info["w"])))
    return cv2.resize(mw, (256, 256), interpolation=cv2.INTER_AREA) >= 0.5

from transformers import SamModel
model = SamModel.from_pretrained(SAM_ID).to(DEVICE).eval()

@torch.no_grad()
def preparer_ensemble(df, desc):
    emb, exemples = {}, []
    for photo, g in tqdm(df.groupby("photo"), desc=desc):
        gts = [lire_masque(m) for m in g.masque]
        img = lire_photo(photo, gts[0].shape)
        px, info = preparer_sam(img)
        emb[photo] = model.get_image_embeddings(px.to(DEVICE))[0].half().cpu()
        for gt, r in zip(gts, g.itertuples(index=False)):
            c256 = cible_256(gt, info)
            if not c256.any():          # lésion trop petite pour exister à 256 px : on la saute
                continue
            s = info["sx"]
            boite = np.array([r.x_min, r.y_min, r.x_max, r.y_max], np.float32) * s
            exemples.append({"photo": photo, "masque": r.masque, "classe": r.classe,
                             "boite": boite, "h": info["h"], "w": info["w"],
                             "cible": torch.from_numpy(c256)})
    return emb, exemples

t0 = time.time()
EMB_TRAIN, EX_TRAIN = preparer_ensemble(train, "train")
EMB_VAL, EX_VAL = preparer_ensemble(val, "val")
EMB = {**EMB_TRAIN, **EMB_VAL}
print(f"✓ {len(EX_TRAIN)} lésions train, {len(EX_VAL)} lésions val en {(time.time() - t0) / 60:.1f} min")

for p in model.parameters():
    p.requires_grad = False
for p in model.mask_decoder.parameters():
    p.requires_grad = True
opt = torch.optim.AdamW(model.mask_decoder.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
print("paramètres entraînés :", sum(p.numel() for p in model.mask_decoder.parameters() if p.requires_grad))

def batch_prompts(exs, mode, n_pts, bruit):
    if mode == "rectangle":
        b = np.stack([e["boite"] for e in exs]).copy()
        if bruit:
            taille = np.stack([b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]] * 2, 1)
            b += np.random.uniform(-1, 1, b.shape) * BRUIT_RECTANGLE * taille
            lim = np.array([[e["w"], e["h"], e["w"], e["h"]] for e in exs], np.float32)
            b = np.clip(b, 0, lim)
        return {"input_boxes": torch.from_numpy(b.astype(np.float32))[:, None].to(DEVICE)}
    pts = []
    for e in exs:
        ys, xs = np.nonzero(e["cible"].numpy())
        k = np.random.randint(len(ys), size=n_pts)
        pts.append(np.stack([xs[k] * 4 + 2, ys[k] * 4 + 2], 1))
    pts = torch.from_numpy(np.stack(pts).astype(np.float32))[:, None].to(DEVICE)   # (B, 1, n, 2)
    return {"input_points": pts, "input_labels": torch.ones(pts.shape[:3], dtype=torch.long, device=DEVICE)}

def pertes(exs, mode="rectangle", n_pts=1, bruit=True):
    emb = torch.stack([EMB[e["photo"]] for e in exs]).to(DEVICE).float()
    cible = torch.stack([e["cible"] for e in exs]).to(DEVICE).float()[:, None]      # (B, 1, 256, 256)
    multi = mode == "points" and n_pts == 1
    out = model(image_embeddings=emb, multimask_output=multi, **batch_prompts(exs, mode, n_pts, bruit))
    lg, iou_pred = out.pred_masks[:, 0], out.iou_scores[:, 0]                        # (B, k, 256, 256), (B, k)
    cible_k = cible.expand_as(lg)
    bce = F.binary_cross_entropy_with_logits(lg, cible_k, reduction="none").mean((2, 3))
    p = torch.sigmoid(lg)
    dice_l = 1 - (2 * (p * cible_k).sum((2, 3)) + 1) / (p.sum((2, 3)) + cible_k.sum((2, 3)) + 1)
    perte_k = bce + dice_l                                                           # (B, k)
    best = perte_k.argmin(1)                                                         # SAM : on n'entraîne que le meilleur masque
    idx = torch.arange(len(exs), device=DEVICE)
    pred = lg[idx, best] > 0
    inter = (pred & (cible[:, 0] > 0)).sum((1, 2)).float()
    union = (pred | (cible[:, 0] > 0)).sum((1, 2)).float()
    iou_vrai = inter / union.clamp(min=1)
    perte = perte_k[idx, best].mean() + F.mse_loss(iou_pred[idx, best], iou_vrai)
    dice_dur = (2 * inter / (pred.sum((1, 2)) + (cible[:, 0] > 0).sum((1, 2))).clamp(min=1)).mean()
    return perte, dice_dur.item()

@torch.no_grad()
def dice_val():
    model.mask_decoder.eval()
    d = [pertes(EX_VAL[i:i + 16], "rectangle", bruit=False)[1] * len(EX_VAL[i:i + 16])
         for i in range(0, len(EX_VAL), 16)]
    return sum(d) / len(EX_VAL)

historique = [{"epoque": 0, "perte_train": np.nan, "dice_val": dice_val()}]
print(f"époque 0 (SAM d'origine) : Dice val {historique[0]['dice_val']:.3f}")
meilleur, meilleur_etat, sans_progres = historique[0]["dice_val"], copy.deepcopy(model.mask_decoder.state_dict()), 0

for ep in range(1, EPOQUES + 1):
    model.mask_decoder.train()
    ordre = np.random.permutation(len(EX_TRAIN)); somme = 0.0; t0 = time.time()
    for i in range(0, len(ordre) - BATCH + 1, BATCH):
        exs = [EX_TRAIN[j] for j in ordre[i:i + BATCH]]
        if np.random.rand() < PART_POINTS:
            perte, _ = pertes(exs, "points", n_pts=np.random.randint(1, MAX_POINTS + 1))
        else:
            perte, _ = pertes(exs, "rectangle")
        opt.zero_grad(); perte.backward(); opt.step()
        somme += perte.item()
    dv = dice_val()
    historique.append({"epoque": ep, "perte_train": somme / (len(ordre) // BATCH), "dice_val": dv})
    print(f"époque {ep:2d} : perte train {historique[-1]['perte_train']:.4f} | Dice val {dv:.3f} | {time.time() - t0:.0f} s")
    if dv > meilleur + 1e-4:
        meilleur, meilleur_etat, sans_progres = dv, copy.deepcopy(model.mask_decoder.state_dict()), 0
    else:
        sans_progres += 1
        if sans_progres >= PATIENCE:
            print("arrêt : plus de progrès sur le val"); break

model.mask_decoder.load_state_dict(meilleur_etat); model.eval()
historique = pd.DataFrame(historique)
meilleure_epoque = int(historique.loc[historique.dice_val.idxmax(), "epoque"])
print(f"✓ meilleure époque : {meilleure_epoque} (Dice val {meilleur:.3f}, contre {historique.dice_val[0]:.3f} pour SAM d'origine)")
if meilleure_epoque == 0:
    print("⚠️ Le fine-tuning n'a pas amélioré le val : le modèle exporté est SAM d'origine. C'est un résultat à écrire dans le rapport.")

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(historique.epoque, historique.dice_val, marker="o"); ax.axhline(historique.dice_val[0], ls="--", color="grey", label="SAM d'origine")
ax.set(xlabel="époque", ylabel="Dice val (rectangle, 256 px)", title="Fine-tuning du décodeur"); ax.grid(alpha=.3); ax.legend()
plt.tight_layout(); plt.savefig(RESULTATS / "sam_ft_apprentissage.png", dpi=150); plt.close()
historique.to_csv(RESULTATS / "sam_ft_apprentissage.csv", index=False)

EXPORT = DRIVE_PROJET / DOSSIER_EXPORT
EXPORT.mkdir(parents=True, exist_ok=True)
model.save_pretrained(EXPORT)
torch.save(model.mask_decoder.state_dict(), EXPORT / "decodeur_seul.pt")   # 16 Mo, si on veut juste le décodeur

infos = {"base": SAM_ID, "date": time.strftime("%Y-%m-%d %H:%M"), "partie_entrainee": "mask_decoder",
         "photos_train": int(train.photo.nunique()), "lesions_train": len(EX_TRAIN),
         "photos_val": int(val.photo.nunique()), "lesions_val": len(EX_VAL),
         "meilleure_epoque": meilleure_epoque, "dice_val_avant": round(float(historique.dice_val[0]), 4),
         "dice_val_apres": round(float(meilleur), 4),
         "reglages": {"epoques_max": EPOQUES, "batch": BATCH, "lr": LR, "weight_decay": WEIGHT_DECAY,
                      "bruit_rectangle": BRUIT_RECTANGLE, "part_points": PART_POINTS, "max_points": MAX_POINTS,
                      "seed": SEED},
         "versions": {"torch": torch.__version__, "transformers": transformers.__version__}}
(EXPORT / "infos_entrainement.json").write_text(json.dumps(infos, indent=2, ensure_ascii=False))

(EXPORT / "LISEZMOI.md").write_text(f'''# SAM fine-tuné (décodeur) · Projet A

Base : `{SAM_ID}`. Seul le décodeur de masques a été réentraîné, sur {len(EX_TRAIN)} lésions du **train**
({int(train.photo.nunique())} photos). Meilleure époque : {meilleure_epoque}. Dice val (rectangle) : {historique.dice_val[0]:.3f} → {meilleur:.3f}.

## Charger le modèle (Colab, Drive monté)

```python
from transformers import SamModel
model = SamModel.from_pretrained("{DRIVE_PROJET / DOSSIER_EXPORT}").to("cuda").eval()
```

Ensuite, **même code que pour SAM** (notebook 01 ou 02, `MODELE = "sam"`) : même préparation de l'image
(plus grand côté → 1024, normalisation ImageNet, bord noir) et même seuil (logit > 0). Il suffit de remplacer
`SamModel.from_pretrained("facebook/sam-vit-base")` par la ligne ci-dessus.

Pour la démo Gradio : même chose, remplacer l'identifiant du modèle SAM par ce dossier.

## À ne pas faire

Licence du dataset CC BY-NC-ND : ces poids ont été appris sur les photos. Ils restent dans ce Drive :
pas de GitHub public, pas de Hugging Face public.
''')
print("✓ exporté dans", EXPORT)
for f in sorted(EXPORT.iterdir()):
    print(f"   {f.name:35s} {f.stat().st_size / 1e6:7.1f} Mo")

@torch.no_grad()
def encoder(img):
    px, info = preparer_sam(img)
    info["emb"] = model.get_image_embeddings(px.to(DEVICE))
    return info

@torch.no_grad()
def decoder(enc, boites=None, points=None, labels=None, masque_prec=None, multi=False):
    kw = {}
    if boites is not None:
        b = np.asarray(boites, np.float32).reshape(-1, 4).copy()
        b[:, [0, 2]] *= enc["sx"]; b[:, [1, 3]] *= enc["sy"]
        kw["input_boxes"] = torch.from_numpy(b)[None].to(DEVICE)
    if points is not None:
        p = np.asarray(points, np.float32).reshape(-1, 2).copy()
        p[:, 0] *= enc["sx"]; p[:, 1] *= enc["sy"]
        kw["input_points"] = torch.from_numpy(p)[None, None].to(DEVICE)
        kw["input_labels"] = torch.as_tensor(labels, dtype=torch.long).reshape(1, 1, -1).to(DEVICE)
    if masque_prec is not None:
        kw["input_masks"] = masque_prec
    out = model(image_embeddings=enc["emb"], multimask_output=multi, **kw)
    return out.pred_masks[0], out.iou_scores[0]

def vers_taille(enc, lg, taille):
    lg = F.interpolate(lg, (1024, 1024), mode="bilinear", align_corners=False)[..., : enc["h"], : enc["w"]]
    return F.interpolate(lg, taille, mode="bilinear", align_corners=False)[:, 0] > 0

def grille_travail(H, W):
    s = 1024 / max(H, W)
    return s, (int(H * s + 0.5), int(W * s + 0.5))

def vers_photo(y, x, s):
    return (x + 0.5) / s - 0.5, (y + 0.5) / s - 0.5

def clics_fixes(gt_w, k, s):
    score = distance_bord(gt_w)
    yy, xx = np.indices(gt_w.shape)
    pts = []
    for _ in range(k):
        y, x = np.unravel_index(np.argmax(score), score.shape)
        if score[y, x] <= 0:
            break
        pts.append(vers_photo(y, x, s))
        score = np.minimum(score, np.hypot(yy - y, xx - x))
    return pts

def clic_suivant(gt_w, pred_w, s):
    d_rate = distance_bord(gt_w & ~pred_w); d_trop = distance_bord(pred_w & ~gt_w)
    if max(d_rate.max(), d_trop.max()) == 0:
        return None
    positif = d_rate.max() >= d_trop.max()
    d = d_rate if positif else d_trop
    y, x = np.unravel_index(np.argmax(d), d.shape)
    return vers_photo(y, x, s), int(positif)

def scores(pred, gt):
    inter = (pred & gt).sum().item(); sp, sg = pred.sum().item(), gt.sum().item()
    union = sp + sg - inter
    return (2 * inter / (sp + sg) if sp + sg else 1.0), (inter / union if union else 1.0), sp == 0

PNG_GARDES = {"rectangle"} | {f"clics_fixes_{k}" for k in K_FIXES} | {f"clics_interactifs_{n}" for n in (1, 3, 5, N_CLICS_MAX)}
PRED_LOCAL = LOCAL / DOSSIER_PRED
lignes = []

def noter(r, prompt, pred, gt):
    d, j, vide = scores(pred, gt)
    lignes.append({"masque": r.masque, "photo": r.photo, "patient": r.patient, "classe": r.classe,
                   "surface_pixels": r.surface_masque, "modele": NOM_MODELE, "prompt": prompt,
                   "dice": d, "iou": j, "predit_absent": vide})
    if prompt in PNG_GARDES:
        dossier = PRED_LOCAL / prompt; dossier.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dossier / r.masque), pred.cpu().numpy().astype(np.uint8) * 255, [cv2.IMWRITE_PNG_COMPRESSION, 1])

t0 = time.time()
for photo, g in tqdm(test.groupby("photo"), desc=f"{NOM_MODELE} · photos test"):
    gts = [lire_masque(m) for m in g.masque]
    img = lire_photo(photo, gts[0].shape)
    H, W = img.shape[:2]
    enc = encoder(img)
    s, taille_w = grille_travail(H, W)

    lg, _ = decoder(enc, boites=g[["x_min", "y_min", "x_max", "y_max"]].to_numpy())
    preds = vers_taille(enc, lg[:, :1], (H, W))
    for k_l, r in enumerate(g.itertuples(index=False)):
        noter(r, "rectangle", preds[k_l], torch.from_numpy(gts[k_l]).to(DEVICE))
    del preds

    for k_l, r in enumerate(g.itertuples(index=False)):
        gt = torch.from_numpy(gts[k_l]).to(DEVICE)
        gt_w = cv2.resize(gts[k_l].astype(np.float32), taille_w[::-1], interpolation=cv2.INTER_AREA) >= 0.5

        pts = clics_fixes(gt_w, max(K_FIXES), s)
        for k in K_FIXES:
            p = pts[:k]
            lg, sc = decoder(enc, points=p, labels=[1] * len(p), multi=(len(p) == 1))
            best = int(sc[0].argmax())
            noter(r, f"clics_fixes_{k}", vers_taille(enc, lg[:, best:best + 1], (H, W))[0], gt)

        pts_i, labs_i, prec = [], [], None
        pred_w = np.zeros_like(gt_w)
        for n in range(1, N_CLICS_MAX + 1):
            c = clic_suivant(gt_w, pred_w, s)
            if c is not None:
                pts_i.append(c[0]); labs_i.append(c[1])
                lg, sc = decoder(enc, points=pts_i, labels=labs_i, masque_prec=prec, multi=(n == 1))
                best = int(sc[0].argmax())
                lg_best = lg[:, best:best + 1]
                prec = lg_best
                pred_w = vers_taille(enc, lg_best, taille_w)[0].cpu().numpy()
                pred = vers_taille(enc, lg_best, (H, W))[0]
            noter(r, f"clics_interactifs_{n}", pred, gt)

res = pd.DataFrame(lignes)
res.to_csv(RESULTATS / "sam_ft_par_lesion.csv", index=False)
shutil.copytree(PRED_LOCAL, DRIVE_PROJET / DOSSIER_PRED, dirs_exist_ok=True)
print(f"✓ {len(res)} lignes en {(time.time() - t0) / 60:.1f} min → resultats/sam_ft_par_lesion.csv et {DOSSIER_PRED}/")

from scipy.stats import wilcoxon

def charger_masque(chemin, taille=None):   # copie conforme du script figé (notebook 00)
    img = Image.open(chemin).convert("L")
    if taille is not None and img.size != tuple(taille):
        img = img.resize(tuple(taille), Image.NEAREST)
    return np.array(img) > 127

def dice_fige(vrai, predit):
    commun = np.logical_and(vrai, predit).sum(); total = vrai.sum() + predit.sum()
    return 1.0 if total == 0 else float(2 * commun / total)

def iou_fige(vrai, predit):
    commun = np.logical_and(vrai, predit).sum(); union = np.logical_or(vrai, predit).sum()
    return 1.0 if union == 0 else float(commun / union)

ref = pd.read_csv(RESULTATS / "evaluation_par_lesion.csv")
prompts_png = sorted(p.name for p in (DRIVE_PROJET / DOSSIER_PRED).iterdir() if p.is_dir())
lignes_ft = []
for r in tqdm(test.itertuples(index=False), total=len(test), desc="réévaluation (script figé)"):
    vrai = charger_masque(chemins_masques[r.masque]); taille = (vrai.shape[1], vrai.shape[0])
    for prompt in prompts_png:
        chemin = DRIVE_PROJET / DOSSIER_PRED / prompt / r.masque
        absent = not chemin.exists()
        predit = np.zeros_like(vrai) if absent else charger_masque(chemin, taille)
        lignes_ft.append({"masque": r.masque, "photo": r.photo, "patient": r.patient, "classe": r.classe,
                          "surface_pixels": r.surface_masque, "modele": NOM_MODELE, "prompt": prompt,
                          "dice": dice_fige(vrai, predit), "iou": iou_fige(vrai, predit), "predit_absent": absent})
ft = pd.DataFrame(lignes_ft)
assert ft.groupby("prompt").masque.nunique().eq(len(test)).all(), "il manque des lésions"
print("prédictions absentes :", int(ft.predit_absent.sum()))
tous = pd.concat([ref, ft], ignore_index=True)
tous.to_csv(RESULTATS / "sam_ft_evaluation_par_lesion.csv", index=False)
print("✓ resultats/sam_ft_evaluation_par_lesion.csv :", tous.groupby("modele").size().to_dict())

N_BOOT, CLASSES = 2000, ["Benign", "OPMD", "OCA", "Toutes"]
ORDRE = ["rectangle", "clics_interactifs_1", "clics_interactifs_3", "clics_interactifs_5",
         "clics_interactifs_10", "clics_fixes_3", "clics_fixes_5"]
NOMS = {"rectangle": "Rectangle", "clics_interactifs_1": "1 clic", "clics_interactifs_3": "3 clics interactifs",
        "clics_interactifs_5": "5 clics interactifs", "clics_interactifs_10": "10 clics interactifs",
        "clics_fixes_3": "3 clics fixes", "clics_fixes_5": "5 clics fixes"}
MODELES = ["SAM", "MedSAM", NOM_MODELE]

def ic_patient(g, rng):
    # IC 95 % du Dice moyen par bootstrap sur les PATIENTS (comme le tableau final de Marie).
    par_pat = g.groupby("patient").dice.agg(["sum", "count"])
    s, c = par_pat["sum"].to_numpy(), par_pat["count"].to_numpy()
    tirs = rng.randint(len(s), size=(N_BOOT, len(s)))
    moy = s[tirs].sum(1) / c[tirs].sum(1)
    return np.percentile(moy, [2.5, 97.5])

rng = np.random.RandomState(42)
lignes_t = []
base = tous[(tous.modele == "Baseline") & (tous.prompt == "rectangle")]
for nom_ligne, g0 in [("Baseline · rectangle rempli", base)] + [
        (f"{m} · {NOMS[p]}", tous[(tous.modele == m) & (tous.prompt == p)]) for p in ORDRE for m in MODELES]:
    ligne = {"Méthode": nom_ligne}
    for c in CLASSES:
        g = g0 if c == "Toutes" else g0[g0.classe == c]
        if len(g) == 0:
            ligne[c] = "–"; continue
        lo, hi = ic_patient(g, rng)
        ligne[c] = f"{g.dice.mean():.3f} [{lo:.3f} – {hi:.3f}]"
    ligne["% Dice ≥ 0,8"] = f"{100 * (g0.dice >= SEUIL).mean():.0f} %"
    lignes_t.append(ligne)
tableau = pd.DataFrame(lignes_t)

comp = []
for p in ORDRE:
    a = tous[(tous.modele == NOM_MODELE) & (tous.prompt == p)].set_index("masque").dice
    for autre in ["SAM", "MedSAM"]:
        b = tous[(tous.modele == autre) & (tous.prompt == p)].set_index("masque").dice
        commun = a.index.intersection(b.index)
        if len(commun) == 0:
            continue
        x, y = a[commun], b[commun]
        pv = wilcoxon(x, y).pvalue if (x != y).any() else 1.0
        comp.append({"prompt": NOMS[p], "contre": autre, "nb_lesions": len(commun),
                     f"dice_{NOM_MODELE}": round(x.mean(), 4), "dice_autre": round(y.mean(), 4),
                     "difference": round(x.mean() - y.mean(), 4), "part_lesions_FT_meilleur": round((x > y).mean(), 3),
                     "p_valeur_wilcoxon": pv, "significatif_5%": pv < 0.05})
comp = pd.DataFrame(comp)

tableau.to_csv(RESULTATS / "sam_ft_tableau_final.csv", index=False)
comp.to_csv(RESULTATS / "sam_ft_comparaison.csv", index=False)
(RESULTATS / "sam_ft_tableau_final.md").write_text(
    "Dice moyen [IC 95 %, bootstrap par patient], ensemble test\n\n" + tableau.to_markdown(index=False)
    + f"\n\n{NOM_MODELE} contre SAM et MedSAM (mêmes lésions, Wilcoxon apparié)\n\n" + comp.to_markdown(index=False))
display(tableau); display(comp)
print("✓ resultats/sam_ft_tableau_final.md, sam_ft_tableau_final.csv, sam_ft_comparaison.csv")

# Courbe des clics : % de lésions avec Dice >= 0,8 après n clics interactifs
# (SAM_FT : 1 à 10 clics ; SAM et MedSAM : les étapes présentes dans l'évaluation figée)
couleurs = {"SAM": "#2ca02c", "MedSAM": "#9467bd", NOM_MODELE: "#d62728"}
inter = tous[tous.prompt.str.startswith("clics_interactifs_")].copy()
inter["n"] = inter.prompt.str.rsplit("_", n=1).str[-1].astype(int)
ft_tous = res[res.prompt.str.startswith("clics_interactifs_")].copy()       # 1..10 pour le modèle fine-tuné
ft_tous["n"] = ft_tous.prompt.str.rsplit("_", n=1).str[-1].astype(int)

fig, ax = plt.subplots(figsize=(7, 4.2))
for m in MODELES:
    g = ft_tous if m == NOM_MODELE else inter[inter.modele == m]
    ok = g.assign(ok=g.dice >= SEUIL).groupby("n").ok.mean() * 100
    ax.plot(ok.index, ok.values, marker="o", color=couleurs[m], label=m)
    r_ok = 100 * (tous[(tous.modele == m) & (tous.prompt == "rectangle")].dice >= SEUIL).mean()
    ax.axhline(r_ok, ls="--", color=couleurs[m], alpha=.5, label=f"{m} rectangle ({r_ok:.0f} %)")
ax.set(xlabel="Nombre de clics", ylabel="% lésions avec Dice ≥ 0,8", xticks=range(1, N_CLICS_MAX + 1),
       title="SAM, MedSAM et SAM fine-tuné · 505 lésions du test")
ax.grid(alpha=.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(RESULTATS / "sam_ft_courbe_clics.png", dpi=150); plt.close()

print("\n✓ TERMINÉ")
