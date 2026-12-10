"""
Démo Gradio (bonus) : rectangle -> masque avec MedSAM, + score d'incertitude.

C'est le scénario expert-in-the-loop en petit : le médecin trace un rectangle
autour de la lésion, MedSAM propose un contour, et la démo dit si le modèle est
sûr de lui ou si le contour est à vérifier.

Le modèle et le score d'incertitude sont EXACTEMENT ceux du notebook
evaluation_MedSAM&Calul_Score_incertitude.ipynb :
  - MedSAM via transformers (wanglab/medsam-vit-base) ;
  - 10 rectangles perturbés, chaque bord bougé d'au plus 10 % de la largeur/hauteur ;
  - incertitude = 1 − Dice moyen entre le masque de référence et les masques perturbés,
    calculé à 1/4 de la résolution.
Le score affiché est donc comparable à la colonne « incertitude » de medsam_rectangles.csv.

Utilisation :
  1. Charger une photo.
  2. Cliquer sur deux coins opposés de la lésion (un 3e clic recommence).
  3. Le masque s'affiche avec le score d'incertitude.

Installation :  pip install gradio torch transformers pillow
Lancement :     python demo_gradio.py
                python demo_gradio.py --exemples dossier_local   # photos d'exemple

Seuil par défaut 0,25 : c'est environ le 80e percentile de l'incertitude sur le test
(début du quintile le plus incertain, Dice moyen 0,33 contre 0,65 pour le plus sûr).
Le médecin relirait donc ~20 % des cas.

Licence du dataset (CC BY-NC-ND) : ne pas mettre de photos du dataset dans le dépôt
ni en exemples d'une démo partagée publiquement (pas de --share avec les photos).
"""

import argparse
import hashlib
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SamModel

MEDSAM_ID = "wanglab/medsam-vit-base"
K_PERTURB = 10
AMPLEUR = 0.10
RESO_INCERT = 4
TAILLE_MAX = 1024          # on réduit les grandes photos de téléphone pour l'affichage
COULEUR_MASQUE = np.array([255, 60, 60])
COULEUR_RECT = (40, 200, 255)


# --------------------------------------------------------------------------- #
# MedSAM (mêmes fonctions que le notebook d'évaluation)
# --------------------------------------------------------------------------- #
class MedSAM:
    def __init__(self, modele_id=MEDSAM_ID, device=None, modele=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else \
                     "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.modele = (modele or SamModel.from_pretrained(modele_id)).to(device).eval()
        self._cache = {}  # empreinte de l'image -> embedding (l'encodeur est la partie lente)

    @torch.no_grad()
    def encoder(self, img):
        cle = hashlib.md5(img.tobytes()).hexdigest()
        if cle not in self._cache:
            H, W = img.shape[:2]
            x = np.asarray(Image.fromarray(img).resize((1024, 1024), Image.BICUBIC), dtype=np.float32)
            x = (x - x.min()) / max(x.max() - x.min(), 1e-8)
            px = torch.from_numpy(x).permute(2, 0, 1)[None].to(self.device)
            emb = self.modele.get_image_embeddings(px)
            self._cache = {cle: {"H": H, "W": W, "sx": 1024 / W, "sy": 1024 / H, "emb": emb}}
        return self._cache[cle]

    @torch.no_grad()
    def masques(self, img, boites, taille):
        """boites : (n, 4) en pixels [x0, y0, x1, y1] -> masques booléens (n, *taille)."""
        enc = self.encoder(img)
        b = np.asarray(boites, dtype=np.float32).reshape(-1, 4).copy()
        b[:, [0, 2]] *= enc["sx"]
        b[:, [1, 3]] *= enc["sy"]
        out = self.modele(image_embeddings=enc["emb"],
                          input_boxes=torch.from_numpy(b)[None].to(self.device),
                          multimask_output=False)
        lg = out.pred_masks[0, :, 0]
        p = F.interpolate(torch.sigmoid(lg[:, None]), taille, mode="bilinear", align_corners=False)
        return p[:, 0] > 0.5


def perturber(boite, H, W, k, ampleur, rng):
    x0, y0, x1, y1 = boite
    w, h = x1 - x0, y1 - y0
    d = rng.uniform(-ampleur, ampleur, size=(k, 4)) * np.array([w, h, w, h])
    b = np.array(boite, dtype=np.float64)[None] + d
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, W - 1)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, H - 1)
    b[:, 2] = np.maximum(b[:, 2], b[:, 0] + 2)
    b[:, 3] = np.maximum(b[:, 3], b[:, 1] + 2)
    return b


def scores_incertitude(ref, perturbes):
    ref = ref.float()
    p = perturbes.float()
    inter = (p * ref).sum(dim=(1, 2))
    s = p.sum(dim=(1, 2)) + ref.sum()
    d = torch.where(s > 0, 2 * inter / s.clamp(min=1), torch.ones_like(s))
    return float(1 - d.mean())


def predire(modele, img, boite, k=K_PERTURB, ampleur=AMPLEUR, seed=42):
    """Masque pleine résolution, score d'incertitude, carte de désaccord."""
    H, W = img.shape[:2]
    pert = perturber(boite, H, W, k, ampleur, np.random.default_rng(seed))
    toutes = np.vstack([np.array(boite, float)[None], pert])
    plein = modele.masques(img, toutes[:1], (H, W))[0].cpu().numpy()
    bas = modele.masques(img, toutes, (H // RESO_INCERT, W // RESO_INCERT))
    u = scores_incertitude(bas[0], bas[1:])
    # carte : fraction des rectangles perturbés qui changent l'avis sur chaque pixel
    desac = (bas[1:].float() - bas[0].float()).abs().mean(0)[None, None]
    desac = F.interpolate(desac, (H, W), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    return plein.astype(np.uint8), u, desac


# --------------------------------------------------------------------------- #
# Dessin
# --------------------------------------------------------------------------- #
def dessiner_points(img, points):
    out = img.copy()
    for x, y in points:
        out[max(0, y - 4):y + 5, max(0, x - 4):x + 5] = COULEUR_RECT
    return out


def dessiner_rect(out, boite, epaisseur=3):
    x0, y0, x1, y1 = [int(round(v)) for v in boite]
    out[y0:y0 + epaisseur, x0:x1] = COULEUR_RECT
    out[max(y0, y1 - epaisseur):y1, x0:x1] = COULEUR_RECT
    out[y0:y1, x0:x0 + epaisseur] = COULEUR_RECT
    out[y0:y1, max(x0, x1 - epaisseur):x1] = COULEUR_RECT
    return out


def superposer(img, masque, boite, alpha=0.45):
    out = img.astype(float).copy()
    m = masque.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * COULEUR_MASQUE
    p = np.pad(m, 1)
    bord = m & ~(p[2:, 1:-1] & p[:-2, 1:-1] & p[1:-1, 2:] & p[1:-1, :-2])
    out[bord] = COULEUR_MASQUE
    return dessiner_rect(out.astype(np.uint8), boite)


def carte_chaleur(img, desaccord):
    gris = img.mean(2, keepdims=True).repeat(3, 2) * 0.5
    chaud = np.stack([desaccord * 255, desaccord * 120, np.zeros_like(desaccord)], -1)
    return np.clip(gris + chaud, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #
def construire(modele, seuil_defaut, dossier_exemples=None):
    dossier_tmp = Path(tempfile.mkdtemp())

    def charger(img):
        if img is None:
            return None, None, [], None, None, None, "Charge une photo."
        img = np.asarray(Image.fromarray(img).convert("RGB"))
        h, w = img.shape[:2]
        if max(h, w) > TAILLE_MAX:
            r = TAILLE_MAX / max(h, w)
            img = np.asarray(Image.fromarray(img).resize((round(w * r), round(h * r)), Image.LANCZOS))
        modele.encoder(img)  # précalcul : les clics seront ensuite instantanés
        return img, img, [], None, None, None, "Clique sur un premier coin de la lésion."

    def clic(originale, points, seuil, evt: gr.SelectData):
        if originale is None:
            return gr.update(), points, None, None, None, "Charge d'abord une photo."
        x, y = int(evt.index[0]), int(evt.index[1])
        points = [] if len(points) >= 2 else points
        points = points + [(x, y)]
        if len(points) == 1:
            return dessiner_points(originale, points), points, None, None, None, \
                   "Clique sur le coin opposé."

        (xa, ya), (xb, yb) = points
        boite = [min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)]
        if boite[2] - boite[0] < 5 or boite[3] - boite[1] < 5:
            return dessiner_points(originale, []), [], None, None, None, \
                   "Rectangle trop petit, recommence."

        masque, u, desaccord = predire(modele, originale, boite)
        if u > seuil:
            verdict = f"### ⚠️ À vérifier par le médecin\nIncertitude **{u:.2f}** (> seuil {seuil:.2f})"
        else:
            verdict = f"### ✅ Contour probablement correct\nIncertitude **{u:.2f}** (≤ seuil {seuil:.2f})"
        verdict += f"\n\n{K_PERTURB} rectangles décalés de ±{100 * AMPLEUR:.0f} %, comme dans nos expériences."
        chemin = dossier_tmp / "masque_medsam.png"
        Image.fromarray(masque * 255).save(chemin)
        return dessiner_rect(originale.copy(), boite), points, superposer(originale, masque, boite), \
               carte_chaleur(originale, desaccord), str(chemin), verdict

    def effacer(originale):
        return originale, [], None, None, None, "Clique sur un premier coin de la lésion."

    with gr.Blocks(title="MedSAM – lésions buccales") as demo:
        gr.Markdown(
            "# MedSAM : rectangle → contour de lésion\n"
            "Clique sur **deux coins opposés** de la lésion. MedSAM propose un contour ; "
            "on décale un peu le rectangle plusieurs fois et, si le contour change beaucoup, "
            "le modèle n'est pas sûr de lui → le cas est à revoir par le médecin.\n\n"
            "*Projet A – outil de recherche, pas un dispositif médical.*"
        )
        originale = gr.State(None)
        points = gr.State([])
        with gr.Row():
            with gr.Column():
                entree = gr.Image(label="Photo (clique deux coins)", type="numpy", sources=["upload"])
                bouton_effacer = gr.Button("Effacer le rectangle")
                seuil = gr.Slider(0.0, 0.6, value=seuil_defaut, step=0.01, label="Seuil « à vérifier »")
                statut = gr.Markdown("Charge une photo.")
            with gr.Column():
                sortie = gr.Image(label="Contour proposé par MedSAM", interactive=False)
                chaleur = gr.Image(label="Où le modèle hésite (zones claires)", interactive=False)
                fichier = gr.File(label="Masque (PNG noir et blanc)")

        entree.upload(charger, entree, [originale, entree, points, sortie, chaleur, fichier, statut])
        entree.clear(lambda: (None, [], None, None, None, "Charge une photo."), None,
                     [originale, points, sortie, chaleur, fichier, statut])
        entree.select(clic, [originale, points, seuil], [entree, points, sortie, chaleur, fichier, statut])
        bouton_effacer.click(effacer, originale, [entree, points, sortie, chaleur, fichier, statut])

        if dossier_exemples:
            ex = sorted(str(p) for p in Path(dossier_exemples).glob("*")
                        if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:8]
            if ex:
                gr.Examples(ex, inputs=entree)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modele", default=MEDSAM_ID)
    ap.add_argument("--seuil", type=float, default=0.25)
    ap.add_argument("--exemples", help="dossier local de photos d'exemple (ne pas versionner)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="lien public temporaire (attention à la licence)")
    args = ap.parse_args()

    modele = MedSAM(args.modele, args.device)
    print(f"MedSAM chargé sur {modele.device}")
    construire(modele, args.seuil, args.exemples).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
