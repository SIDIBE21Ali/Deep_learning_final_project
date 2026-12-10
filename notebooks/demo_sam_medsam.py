"""
Démo Gradio : SAM et MedSAM côte à côte, avec un rectangle ou des clics.

Ce qu'il y a derrière : les MÊMES modèles et les MÊMES réglages que dans nos notebooks
(01, 02 et le notebook d'incertitude). On n'a entraîné aucun modèle : le projet est
« zero-shot », on utilise les poids publiés tels quels.
  - SAM    : facebook/sam-vit-base     (poids officiels de Meta)
  - MedSAM : wanglab/medsam-vit-base   (poids officiels de l'équipe MedSAM)
Au premier lancement, transformers télécharge ces poids depuis Hugging Face (~375 Mo chacun),
puis les garde en cache sur l'ordinateur.

Si un jour on fine-tune un modèle (bonus d'Ashton), on le sauvegarde avec
model.save_pretrained("dossier") et on le branche ici :
  python demo_sam_medsam.py --sam chemin/vers/dossier_sam_finetune

Utilisation :
  1. Charger une photo (et, si on l'a, le vrai masque du médecin pour afficher le Dice).
  2. Choisir le mode :
       - Rectangle : cliquer deux coins opposés de la lésion ;
       - Clic positif : « c'est de la lésion » ;  Clic négatif : « ce n'est pas de la lésion ».
  3. Les contours de SAM et de MedSAM s'affichent côte à côte.

Installation :  pip install gradio torch transformers pillow
Lancement :     python demo_sam_medsam.py       puis ouvrir http://127.0.0.1:7860

Sur un ordinateur sans GPU : ~20-30 s par modèle quand on charge une photo (l'encodeur),
puis chaque rectangle ou clic prend une à quelques secondes.

Licence du dataset (CC BY-NC-ND) : pas de photos du dataset dans le dépôt, pas de --share avec elles.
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

TAILLE_MAX = 1024
MOY = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
K_PERTURB, AMPLEUR, RESO_INCERT = 10, 0.10, 4          # comme dans le notebook d'incertitude
COULEURS = {"SAM": np.array([59, 117, 175]), "MedSAM": np.array([200, 66, 59])}
VERT, JAUNE, CYAN = (60, 220, 60), (255, 220, 0), (0, 230, 255)


# --------------------------------------------------------------------------- #
# Modèles : même préparation des images que dans le notebook 02
# --------------------------------------------------------------------------- #
class Segmenteur:
    def __init__(self, nom, source, device, modele=None):
        self.nom, self.device = nom, device
        self.modele = (modele or SamModel.from_pretrained(source)).to(device).eval()
        self._cache = {}

    @torch.no_grad()
    def encoder(self, img):
        cle = hashlib.md5(img.tobytes()).hexdigest()
        if cle in self._cache:
            return self._cache[cle]
        H, W = img.shape[:2]
        if self.nom == "SAM":         # plus grand côté -> 1024, normalisation ImageNet, bord noir
            s = 1024 / max(H, W)
            h, w = int(H * s + 0.5), int(W * s + 0.5)
            x = (np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR), np.float32) - MOY) / STD
            x = np.pad(x, ((0, 1024 - h), (0, 1024 - w), (0, 0)))
            enc = {"sx": s, "sy": s, "h": h, "w": w}
        else:                         # MedSAM : 1024 x 1024 direct, min-max
            x = np.asarray(Image.fromarray(img).resize((1024, 1024), Image.BICUBIC), np.float32)
            x = (x - x.min()) / max(x.max() - x.min(), 1e-8)
            enc = {"sx": 1024 / W, "sy": 1024 / H}
        px = torch.from_numpy(x).permute(2, 0, 1)[None].to(self.device)
        enc.update(emb=self.modele.get_image_embeddings(px), H=H, W=W)
        self._cache = {cle: enc}      # une seule photo en mémoire
        return enc

    @torch.no_grad()
    def decoder(self, enc, boites=None, points=None, labels=None, masque_prec=None, multi=False):
        kw = {}
        if boites is not None:
            b = np.asarray(boites, np.float32).reshape(-1, 4).copy()
            b[:, [0, 2]] *= enc["sx"]; b[:, [1, 3]] *= enc["sy"]
            kw["input_boxes"] = torch.from_numpy(b)[None].to(self.device)
        if points is not None:
            p = np.asarray(points, np.float32).reshape(-1, 2).copy()
            p[:, 0] *= enc["sx"]; p[:, 1] *= enc["sy"]
            kw["input_points"] = torch.from_numpy(p)[None, None].to(self.device)
            kw["input_labels"] = torch.as_tensor(labels, dtype=torch.long).reshape(1, 1, -1).to(self.device)
        if masque_prec is not None:
            kw["input_masks"] = masque_prec
        out = self.modele(image_embeddings=enc["emb"], multimask_output=multi, **kw)
        return out.pred_masks[0], out.iou_scores[0]

    @torch.no_grad()
    def vers_taille(self, enc, lg, taille):
        if self.nom == "SAM":
            lg = F.interpolate(lg, (1024, 1024), mode="bilinear", align_corners=False)[..., : enc["h"], : enc["w"]]
            return F.interpolate(lg, taille, mode="bilinear", align_corners=False)[:, 0] > 0
        return F.interpolate(torch.sigmoid(lg), taille, mode="bilinear", align_corners=False)[:, 0] > 0.5

    # -- les deux façons de demander un contour -- #
    def avec_rectangle(self, img, boite):
        """Masque + incertitude (rectangle décalé 10 fois de ±10 %, comme dans le notebook)."""
        enc = self.encoder(img)
        H, W = img.shape[:2]
        pert = perturber(boite, H, W, np.random.default_rng(42))
        toutes = np.vstack([np.array(boite, float)[None], pert])
        lg, _ = self.decoder(enc, boites=toutes)
        lg = lg[:, :1]
        plein = self.vers_taille(enc, lg[:1], (H, W))[0].cpu().numpy()
        bas = self.vers_taille(enc, lg, (H // RESO_INCERT, W // RESO_INCERT))
        ref, p = bas[0].float(), bas[1:].float()
        inter = (p * ref).sum(dim=(1, 2)); s = p.sum(dim=(1, 2)) + ref.sum()
        dices = torch.where(s > 0, 2 * inter / s.clamp(min=1), torch.ones_like(s))
        return plein, float(1 - dices.mean())

    def avec_clics(self, img, points, labels):
        """Comme le protocole interactif du notebook : 1 clic -> meilleur des 3 masques,
        ensuite on redonne au modèle son masque précédent."""
        enc = self.encoder(img)
        H, W = img.shape[:2]
        prec = None
        for n in range(1, len(points) + 1):
            lg, sc = self.decoder(enc, points=points[:n], labels=labels[:n], masque_prec=prec, multi=(n == 1))
            best = int(sc[0].argmax())
            prec = lg[:, best:best + 1]
        return self.vers_taille(enc, prec, (H, W))[0].cpu().numpy()


def perturber(boite, H, W, rng):
    x0, y0, x1, y1 = boite
    w, h = x1 - x0, y1 - y0
    b = np.array(boite, np.float64)[None] + rng.uniform(-AMPLEUR, AMPLEUR, (K_PERTURB, 4)) * np.array([w, h, w, h])
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, W - 1)
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, H - 1)
    b[:, 2] = np.maximum(b[:, 2], b[:, 0] + 2)
    b[:, 3] = np.maximum(b[:, 3], b[:, 1] + 2)
    return b


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2 * np.logical_and(a, b).sum() / s


# --------------------------------------------------------------------------- #
# Dessin
# --------------------------------------------------------------------------- #
def contour(m):
    p = np.pad(m, 1)
    return m & ~(p[2:, 1:-1] & p[:-2, 1:-1] & p[1:-1, 2:] & p[1:-1, :-2])


def epaissir(b, k=2):
    out = b.copy()
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            out |= np.roll(np.roll(b, dy, 0), dx, 1)
    return out


def dessiner_rect(out, boite, couleur=JAUNE, e=3):
    x0, y0, x1, y1 = [int(round(v)) for v in boite]
    out[y0:y0 + e, x0:x1] = couleur; out[max(y0, y1 - e):y1, x0:x1] = couleur
    out[y0:y1, x0:x0 + e] = couleur; out[y0:y1, max(x0, x1 - e):x1] = couleur
    return out


def dessiner_points(out, points, labels, r=6):
    for (x, y), l in zip(points, labels):
        x, y = int(x), int(y)
        c = JAUNE if l == 1 else CYAN
        if l == 1:   # +
            out[max(0, y - 1):y + 2, max(0, x - r):x + r + 1] = c
            out[max(0, y - r):y + r + 1, max(0, x - 1):x + 2] = c
        else:        # ×
            for t in range(-r, r + 1):
                for yy, xx in ((y + t, x + t), (y + t, x - t)):
                    if 0 <= yy < out.shape[0] and 0 <= xx < out.shape[1]:
                        out[max(0, yy - 1):yy + 2, max(0, xx - 1):xx + 2] = c
    return out


def superposer(img, masque, couleur, vrai=None, alpha=0.45):
    out = img.astype(float).copy()
    m = masque.astype(bool)
    out[m] = (1 - alpha) * out[m] + alpha * couleur
    out[epaissir(contour(m), 1)] = couleur
    if vrai is not None:
        out[epaissir(contour(vrai), 1)] = VERT
    return out.astype(np.uint8)


# --------------------------------------------------------------------------- #
# Interface
# --------------------------------------------------------------------------- #
def construire(modeles, seuil):
    tmp = Path(tempfile.mkdtemp())
    vide = {"rect": [], "points": [], "labels": []}

    def reduire(img, nearest=False):
        h, w = img.shape[:2]
        if max(h, w) <= TAILLE_MAX:
            return img
        r = TAILLE_MAX / max(h, w)
        return np.asarray(Image.fromarray(img).resize((round(w * r), round(h * r)),
                                                      Image.NEAREST if nearest else Image.LANCZOS))

    def charger(img):
        if img is None:
            return None, None, dict(vide), None, None, None, "Charge une photo."
        img = reduire(np.asarray(Image.fromarray(img).convert("RGB")))
        for m in modeles.values():
            m.encoder(img)                # le plus long : fait une fois par photo
        return img, img, dict(vide), None, None, None, "Photo prête. Choisis un mode et clique sur la lésion."

    def charger_vrai(vrai, originale):
        if vrai is None or originale is None:
            return None
        v = np.asarray(Image.fromarray(vrai).convert("L"))
        v = np.asarray(Image.fromarray(v).resize(originale.shape[1::-1], Image.NEAREST)) > 127
        return v

    def rendu(originale, etat, vrai):
        """Calcule les deux masques et prépare les trois images + le texte."""
        dessin = originale.copy()
        if etat["rect"]:
            if len(etat["rect"]) == 1:
                dessiner_points(dessin, etat["rect"], [1])
            else:
                dessiner_rect(dessin, boite_de(etat["rect"]))
        dessiner_points(dessin, etat["points"], etat["labels"])

        a_calculer = (len(etat["rect"]) == 2) or etat["points"]
        if not a_calculer:
            return dessin, None, None, None, aide(etat)

        sorties, lignes, fichiers = {}, [], []
        for nom, m in modeles.items():
            if len(etat["rect"]) == 2:
                masque, u = m.avec_rectangle(originale, boite_de(etat["rect"]))
                info = f"incertitude {u:.2f}" + (" ⚠️ à vérifier" if u > seuil else " ✅")
            else:
                masque = m.avec_clics(originale, etat["points"], etat["labels"])
                info = f"{len(etat['points'])} clic(s)"
            if vrai is not None:
                info = f"**Dice {dice(masque, vrai):.2f}** · " + info
            lignes.append(f"- **{nom}** : {info}")
            img = superposer(originale, masque, COULEURS[nom], vrai)
            if len(etat["rect"]) == 2:
                dessiner_rect(img, boite_de(etat["rect"]))
            dessiner_points(img, etat["points"], etat["labels"])
            sorties[nom] = img
            f = tmp / f"masque_{nom}.png"
            Image.fromarray(masque.astype(np.uint8) * 255).save(f)
            fichiers.append(str(f))
        texte = "\n".join(lignes)
        if vrai is not None:
            texte += "\n\n*Contour vert = vrai contour du médecin.*"
        return dessin, sorties.get("SAM"), sorties.get("MedSAM"), fichiers, texte

    def aide(etat):
        if len(etat["rect"]) == 1:
            return "Clique sur le coin opposé du rectangle."
        return "Choisis un mode et clique sur la lésion."

    def boite_de(r):
        (xa, ya), (xb, yb) = r
        return [min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)]

    def clic(originale, etat, mode, vrai, evt: gr.SelectData):
        if originale is None:
            return gr.update(), etat, None, None, None, "Charge d'abord une photo."
        x, y = float(evt.index[0]), float(evt.index[1])
        etat = {k: list(v) for k, v in etat.items()}
        if mode.startswith("Rectangle"):
            etat["points"], etat["labels"] = [], []          # on ne mélange pas les deux modes
            etat["rect"] = [] if len(etat["rect"]) >= 2 else etat["rect"]
            etat["rect"].append((x, y))
            if len(etat["rect"]) == 2:
                b = boite_de(etat["rect"])
                if b[2] - b[0] < 5 or b[3] - b[1] < 5:
                    etat["rect"] = []
                    return originale, etat, None, None, None, "Rectangle trop petit, recommence."
        else:
            etat["rect"] = []
            etat["points"].append((x, y))
            etat["labels"].append(1 if "positif" in mode else 0)
        r = rendu(originale, etat, vrai)
        return r[0], etat, *r[1:]

    def annuler(originale, etat, vrai):
        if originale is None:
            return gr.update(), etat, None, None, None, "Charge une photo."
        etat = {k: list(v) for k, v in etat.items()}
        if etat["points"]:
            etat["points"].pop(); etat["labels"].pop()
        elif etat["rect"]:
            etat["rect"].pop()
        r = rendu(originale, etat, vrai)
        return r[0], etat, *r[1:]

    def effacer(originale):
        return originale, dict(vide), None, None, None, "Choisis un mode et clique sur la lésion."

    with gr.Blocks(title="SAM vs MedSAM – lésions buccales") as demo:
        gr.Markdown(
            "# SAM vs MedSAM : contour de lésion à partir d'un rectangle ou de clics\n"
            "Modèles utilisés **tels quels** (zero-shot), avec les mêmes réglages que nos expériences. "
            "Contour **bleu** = SAM, **rouge** = MedSAM, **vert** = vrai contour (si on charge le masque du médecin). "
            "**+** jaune = clic positif, **×** cyan = clic négatif.\n\n"
            "*Projet A – outil de recherche, pas un dispositif médical.*")
        originale, vrai_etat = gr.State(None), gr.State(None)
        etat = gr.State(dict(vide))
        with gr.Row():
            with gr.Column(scale=1):
                entree = gr.Image(label="Photo (clique dessus)", type="numpy", sources=["upload"])
                mode = gr.Radio(["Rectangle (2 coins)", "Clic positif (+)", "Clic négatif (×)"],
                                value="Rectangle (2 coins)", label="Mode")
                with gr.Row():
                    b_annuler = gr.Button("Annuler le dernier clic")
                    b_effacer = gr.Button("Tout effacer")
                vrai = gr.Image(label="Vrai masque du médecin (facultatif, pour le Dice)", type="numpy",
                                sources=["upload"], height=160)
                statut = gr.Markdown("Charge une photo.")
            with gr.Column(scale=2):
                with gr.Row():
                    sortie_sam = gr.Image(label="SAM", interactive=False)
                    sortie_medsam = gr.Image(label="MedSAM", interactive=False)
                fichiers = gr.File(label="Masques (PNG)", file_count="multiple")

        sorties = [sortie_sam, sortie_medsam, fichiers, statut]
        entree.upload(charger, entree, [originale, entree, etat, *sorties])
        entree.clear(lambda: (None, dict(vide), None, None, None, "Charge une photo."), None,
                     [originale, etat, *sorties])
        vrai.change(charger_vrai, [vrai, originale], vrai_etat)
        entree.select(clic, [originale, etat, mode, vrai_etat], [entree, etat, *sorties])
        b_annuler.click(annuler, [originale, etat, vrai_etat], [entree, etat, *sorties])
        b_effacer.click(effacer, originale, [entree, etat, *sorties])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam", default="facebook/sam-vit-base", help="nom Hugging Face ou dossier local")
    ap.add_argument("--medsam", default="wanglab/medsam-vit-base", help="nom Hugging Face ou dossier local")
    ap.add_argument("--seuil", type=float, default=0.25, help="incertitude au-dessus de laquelle on affiche ⚠️")
    ap.add_argument("--device", default=None)
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Chargement des modèles sur {device} (premier lancement : téléchargement ~750 Mo)…")
    modeles = {"SAM": Segmenteur("SAM", args.sam, device), "MedSAM": Segmenteur("MedSAM", args.medsam, device)}
    print("Modèles prêts. Ouvre http://127.0.0.1:%d dans ton navigateur." % args.port)
    construire(modeles, args.seuil).launch(server_port=args.port, inbrowser=True)


if __name__ == "__main__":
    main()
