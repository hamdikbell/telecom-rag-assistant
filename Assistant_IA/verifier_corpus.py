

import os
import csv
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    print("ERREUR : la librairie pypdf n'est pas installée.")
    print("Lancez d'abord : pip install pypdf")
    exit(1)

# --- Configuration ---
DOSSIER_CORPUS = "corpus"          
DOSSIER_METADATA = "metadata"       
NOM_RAPPORT = "rapport_verification_texte.csv"


SEUIL_CARACTERES_PAR_PAGE = 20


def analyser_pdf(chemin_fichier):
   
    resultat = {
        "nb_pages": 0,
        "nb_pages_avec_texte": 0,
        "caracteres_totaux": 0,
        "diagnostic": "",
        "erreur": ""
    }

    try:
        lecteur = PdfReader(chemin_fichier)
        resultat["nb_pages"] = len(lecteur.pages)

        for page in lecteur.pages:
            texte = page.extract_text() or ""
            texte = texte.strip()
            resultat["caracteres_totaux"] += len(texte)
            if len(texte) >= SEUIL_CARACTERES_PAR_PAGE:
                resultat["nb_pages_avec_texte"] += 1

        if resultat["nb_pages"] == 0:
            resultat["diagnostic"] = "ERREUR - 0 page detectee"
        else:
            ratio = resultat["nb_pages_avec_texte"] / resultat["nb_pages"]
            if ratio >= 0.8:
                resultat["diagnostic"] = "natif"
            elif ratio >= 0.2:
                resultat["diagnostic"] = "mixte"
            else:
                resultat["diagnostic"] = "scan (probable)"

    except Exception as e:
        resultat["diagnostic"] = "ERREUR"
        resultat["erreur"] = str(e)

    return resultat


def parcourir_corpus():
    chemin_corpus = Path(DOSSIER_CORPUS)

    if not chemin_corpus.exists():
        print(f"ERREUR : le dossier '{DOSSIER_CORPUS}' est introuvable.")
        print("Assurez-vous de lancer ce script depuis la racine de 'Assistant-IA'.")
        return []

    lignes_resultats = []
    fichiers_pdf = list(chemin_corpus.rglob("*.pdf"))

    if not fichiers_pdf:
        print(f"Aucun fichier PDF trouve dans '{DOSSIER_CORPUS}'.")
        return []

    print(f"{len(fichiers_pdf)} fichier(s) PDF trouve(s). Analyse en cours...\n")

    for chemin_pdf in fichiers_pdf:
        print(f"Analyse : {chemin_pdf.name} ...")
        resultat = analyser_pdf(chemin_pdf)

        lignes_resultats.append({
            "fichier": chemin_pdf.name,
            "sous_dossier": chemin_pdf.parent.name,
            "chemin_relatif": str(chemin_pdf.as_posix()),
            "nb_pages": resultat["nb_pages"],
            "nb_pages_avec_texte": resultat["nb_pages_avec_texte"],
            "caracteres_totaux": resultat["caracteres_totaux"],
            "diagnostic": resultat["diagnostic"],
            "erreur": resultat["erreur"]
        })

        print(f"   -> Diagnostic : {resultat['diagnostic']} "
              f"({resultat['nb_pages_avec_texte']}/{resultat['nb_pages']} pages avec texte)\n")

    return lignes_resultats


def sauvegarder_rapport(lignes_resultats):
    Path(DOSSIER_METADATA).mkdir(exist_ok=True)
    chemin_rapport = Path(DOSSIER_METADATA) / NOM_RAPPORT

    colonnes = [
        "fichier", "sous_dossier", "chemin_relatif",
        "nb_pages", "nb_pages_avec_texte", "caracteres_totaux",
        "diagnostic", "erreur"
    ]

    with open(chemin_rapport, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=colonnes, delimiter=";")
        writer.writeheader()
        writer.writerows(lignes_resultats)

    print(f"\nRapport sauvegarde dans : {chemin_rapport}")


def afficher_synthese(lignes_resultats):
    total = len(lignes_resultats)
    natifs = sum(1 for l in lignes_resultats if l["diagnostic"] == "natif")
    mixtes = sum(1 for l in lignes_resultats if l["diagnostic"] == "mixte")
    scans = sum(1 for l in lignes_resultats if l["diagnostic"] == "scan (probable)")
    erreurs = sum(1 for l in lignes_resultats if l["diagnostic"] == "ERREUR" or l["diagnostic"].startswith("ERREUR"))

    print("\n" + "=" * 50)
    print("SYNTHESE DE LA VERIFICATION DU CORPUS")
    print("=" * 50)
    print(f"Total de documents analyses : {total}")
    print(f"  - Texte natif      : {natifs}")
    print(f"  - Mixte            : {mixtes}")
    print(f"  - Scan (probable)  : {scans}")
    print(f"  - Erreurs          : {erreurs}")
    print("=" * 50)


if __name__ == "__main__":
    resultats = parcourir_corpus()
    if resultats:
        sauvegarder_rapport(resultats)
        afficher_synthese(resultats)
