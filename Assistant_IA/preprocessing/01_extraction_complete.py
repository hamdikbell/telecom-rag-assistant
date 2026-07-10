import pdfplumber
import csv
import re
from pathlib import Path

# --- Configuration ---
DOSSIER_CORPUS = Path("corpus")
DOSSIER_CLEAN  = Path("corpus_Extraction_complete")
FICHIER_CSV    = Path("metadata/extraction_complete.csv")

DOSSIER_CLEAN.mkdir(parents=True, exist_ok=True)
FICHIER_CSV.parent.mkdir(parents=True, exist_ok=True)

# --- Mapping type par dossier ---
TYPE_DOCUMENT = {
    "01_guides":                   "Guide d'installation",
    "02_procedures":               "Procédure technique",
    "03_fiches_methodes":          "Fiche méthode",
    "04_notes_techniques":         "Note d'ingénierie",
    "05_comptes_rendus":           "Compte rendu technique",
    "06_DOE":                      "DOE textuel",
    "07_consignes_maintenance":    "Consigne de maintenance",
    "08_Documents d'exploitation": "Document d'exploitation",
    "09_Documents de référence":   "Document de référence",
}

DOMAINE_PAR_FICHIER = {
    "Guide to the Installation of Telecoms Infrastructure.pdf": "Infra Civile",
    "Guide Objectif Fibre 2023.pdf":                           "Réseau FTTH",
    "Guide installation immeubles neufs — ARCEP2016.pdf":      "Réglementation FTTH",
    "Guide raccordement locaux individuels neufs.pdf":         "FTTH Zone rurale",
    "Guide précâblage fibre optique lotissements — RIP BFC.pdf": "FTTH",
    "Guide procédures installation site GSM.pdf":              "Réseaux Mobiles",
    "Cahier des charges DOE réseau fibre — Numérique 66.pdf":  "Gestion de projet FTTH",
    "Règles ingénierie nouvelles constructions — CAP FIBRE.pdf": "Génie Civil",
    "Guide mesure et recette câblage optique — CREDO 1998.pdf": "Métrologie Optique",
    "Fiche OTDR — comprendre la réflectométrie.pdf":           "Métrologie Optique",
    "Kit fibre optique FTTH — procédures TP.pdf":              "Formation / Épissurage",
    "Note technique réseaux mobiles 4G_5G_ARCEP 2026.pdf":    "Réseaux Mobiles",
    "Dossier technique fibres optiques — SYCABEL.pdf":         "Normalisation Câbles",
    "Spécifications interfaces radioélectriques LTE — UIT-R.pdf": "Standards Radio",
    "Compte rendu travaux GRACO — ARCEP 2011.pdf":             "Régulation / Partage infra",
    "Règles ingénierie DOE — CAP FIBRE lotissements.pdf":      "Clôture de Chantier",
    "Guide conformité raccordement et DOE — Altitude Infra.pdf": "Audit Réseau",
    "Document promoteurs DOE — Doubs THD.pdf":                 "Obligations Promoteurs",
    "Brochure maintenance réseau 5G — VIAVI.pdf":              "Maintenance 5G",
    "Procédure installation antennes — Hypercable.pdf":        "Sécurité / Hauteur",
    "Guide technique travaux réseaux — INERIS.pdf":            "Sécurité Génie Civil",
    "Guide services généraux raccordement fibre — ARCEP 2018.pdf": "Exploitation FTTH",
    "Guide pratique télécom TPE_PME — ARCEP 2019.pdf":        "Services Télécoms",
    "Guide numérique entreprises — ARCEP 2026.pdf":            "Migration IP / Fin du Cuivre",
    "Note technique réseaux mobiles — ITU Dakar.pdf":          "Topologie Réseaux Mobiles",
    "Guide immeubles neufs fibre — ARCEP 2012.pdf":            "Réglementation FTTH",
    "Règles ingénierie nouvelles constructions — GO TELECOM.pdf": "Génie Civil",
}

TITRE_PAR_FICHIER = {
    "Guide to the Installation of Telecoms Infrastructure.pdf":
        "Guide to the Installation of Telecoms Infrastructure",
    "Guide Objectif Fibre 2023.pdf":
        "Guide Objectif Fibre 2023",
    "Guide installation immeubles neufs — ARCEP2016.pdf":
        "Installation d'un réseau en fibre optique dans les constructions neuves",
    "Guide raccordement locaux individuels neufs.pdf":
        "Guide de raccordement des locaux individuels neufs",
    "Guide précâblage fibre optique lotissements — RIP BFC.pdf":
        "Guide pratique pour le précâblage fibre optique des lotissements",
    "Guide procédures installation site GSM.pdf":
        "Guide de procédures d'installation d'un site GSM",
    "Cahier des charges DOE réseau fibre — Numérique 66.pdf":
        "Cahier des charges techniques - Acteurs de l'aménagement et de la construction",
    "Règles ingénierie nouvelles constructions — CAP FIBRE.pdf":
        "Cahier des charges - Nouvelles constructions CAP FIBRE",
    "Guide mesure et recette câblage optique — CREDO 1998.pdf":
        "Mesure et recette d'un câblage optique",
    "Fiche OTDR — comprendre la réflectométrie.pdf":
        "Comprendre la réflectométrie OTDR",
    "Kit fibre optique FTTH — procédures TP.pdf":
        "Kit fibre optique FTTH - Procédures",
    "Note technique réseaux mobiles 4G_5G_ARCEP 2026.pdf":
        "Rapport d'impact couverture - Extinction 2G/3G",
    "Dossier technique fibres optiques — SYCABEL.pdf":
        "Dossier technique fibres optiques SYCABEL",
    "Spécifications interfaces radioélectriques LTE — UIT-R.pdf":
        "Spécifications des interfaces radioélectriques LTE (UIT-R M.2150)",
    "Compte rendu travaux GRACO — ARCEP 2011.pdf":
        "Rapport du groupe GRACO",
    "Règles ingénierie DOE — CAP FIBRE lotissements.pdf":
        "Cahier des charges techniques - Nouvelles constructions CAP FIBRE",
    "Guide conformité raccordement et DOE — Altitude Infra.pdf":
        "Guide de document de conformité Altitude Infra",
    "Document promoteurs DOE — Doubs THD.pdf":
        "Document à destination des promoteurs",
    "Brochure maintenance réseau 5G — VIAVI.pdf":
        "Solutions d'installation et de maintenance de réseau 5G",
    "Procédure installation antennes — Hypercable.pdf":
        "Installation des antennes",
    "Guide technique travaux réseaux — INERIS.pdf":
        "Guide technique des travaux à proximité des réseaux",
    "Guide services généraux raccordement fibre — ARCEP 2018.pdf":
        "Fascicule complémentaire - Guide fibre",
    "Guide pratique télécom TPE_PME — ARCEP 2019.pdf":
        "Guide pratique télécom pour les TPE/PME",
    "Guide numérique entreprises — ARCEP 2026.pdf":
        "Guide numérique des entreprises",
    "Note technique réseaux mobiles — ITU Dakar.pdf":
        "Introduction aux réseaux mobiles",
    "Guide immeubles neufs fibre — ARCEP 2012.pdf":
        "Installation d'un réseau en fibre optique dans les immeubles neufs",
    "Règles ingénierie nouvelles constructions — GO TELECOM.pdf":
        "Cahier des charges - Nouvelles constructions GO TELECOM",
}




def extraire_titre_par_police(page) -> str:
   
    try:
        mots = page.extract_words(extra_attrs=["size"])
    except Exception:
        return ""

    if not mots:
        return ""

    taille_max = max(m["size"] for m in mots)
    mots_max = [m for m in mots if abs(m["size"] - taille_max) < 0.3]
    if not mots_max:
        return ""

    mots_max.sort(key=lambda m: (round(m["top"]), m["x0"]))
    top_ref = round(mots_max[0]["top"])
    ligne_mots = [m["text"] for m in mots_max if abs(round(m["top"]) - top_ref) <= 2]

    titre = " ".join(ligne_mots).strip()
    return titre


def extraire_titre_par_heuristique_texte(premiere_page_texte: str) -> str:
   
    candidates = []
    for ligne in premiere_page_texte.split("\n")[:15]:
        ligne_strip = ligne.strip()
        if not ligne_strip:
            continue
        if re.fullmatch(r'[\d\s\.\-]{1,10}', ligne_strip):
            continue
        nb_mots = len(ligne_strip.split())
        if nb_mots < 3:
            continue
        if len(ligne_strip) < 10 or len(ligne_strip) > 150:
            continue
        candidates.append(ligne_strip)

    if candidates:
        return max(candidates, key=len)
    return "Titre non détecté"


def extraire_titre_document(page, premiere_page_texte: str) -> str:
   
    titre_police = extraire_titre_par_police(page)
    if titre_police and len(titre_police) >= 6 and len(titre_police.split()) >= 2:
        return titre_police
    return extraire_titre_par_heuristique_texte(premiere_page_texte)


def extraire_texte_complet(chemin_pdf: Path) -> dict:
    resultat = {
        "pages_texte": [],      
        "titre_document": "",
        "nb_pages": 0,
        "nb_pages_avec_texte": 0,
        "nb_pages_vides": 0,
        "qualite": "",
        "erreur": ""
    }

    try:
        with pdfplumber.open(chemin_pdf) as pdf:
            resultat["nb_pages"] = len(pdf.pages)
            titre_trouve = ""

            for num, page in enumerate(pdf.pages, start=1):
                texte = page.extract_text() or ""
                texte = texte.strip()
                if texte:
                    resultat["pages_texte"].append((num, texte))
                    resultat["nb_pages_avec_texte"] += 1
                else:
                    resultat["pages_texte"].append((num, ""))
                    resultat["nb_pages_vides"] += 1

            resultat["titre_document"] = titre_trouve or "Titre non détecté"

            ratio = resultat["nb_pages_avec_texte"] / resultat["nb_pages"]
            if ratio >= 0.8:
                resultat["qualite"] = "bonne"
            elif ratio >= 0.4:
                resultat["qualite"] = "moyenne"
            else:
                resultat["qualite"] = "mediocre"

    except Exception as e:
        resultat["erreur"] = str(e)
        resultat["qualite"] = "erreur"

    return resultat
def extraire_date_ou_version(nom_fichier: str) -> str:
    match = re.search(r'(19|20)\d{2}', nom_fichier)
    if match:
        return match.group(0)
    return "Non renseignée"

def generer_remarques(resultat: dict) -> str:
    if resultat.get("erreur"):
        return "Erreur d'extraction"
    if resultat.get("qualite") == "mediocre":
        return "Faible taux de pages avec texte, à vérifier"
    if resultat.get("nb_pages_vides", 0) > 0:
        return f"{resultat['nb_pages_vides']} page(s) vide(s) détectée(s)"
    return ""

def main():
    fichiers_pdf = sorted(DOSSIER_CORPUS.rglob("*.pdf"))

    if not fichiers_pdf:
        print("Aucun PDF trouvé.")
        return

    print(f"{len(fichiers_pdf)} documents trouvés dans le corpus.")
    print("Traitement des documents retenus uniquement...\n")

    lignes_csv = []
    idx_retenu = 0
    traites = 0
    ignores = 0
    erreurs = 0

    for chemin_pdf in fichiers_pdf:

        nom_fichier = chemin_pdf.name
        categorie   = chemin_pdf.parent.name
        type_doc    = TYPE_DOCUMENT.get(categorie, "Autre")
        domaine_doc = DOMAINE_PAR_FICHIER.get(nom_fichier, "Non défini")
        titre_doc = TITRE_PAR_FICHIER.get(nom_fichier, "Titre non renseigné")
        date_version = extraire_date_ou_version(nom_fichier)
        format_original = "PDF"

        idx_retenu += 1
        doc_id = f"doc_{idx_retenu:03d}"
        print(f"[{idx_retenu:02d}] Extraction : {nom_fichier}")

        resultat = extraire_texte_complet(chemin_pdf)
        remarques = generer_remarques(resultat)

        if resultat["erreur"]:
            print(f"     ERREUR : {resultat['erreur']}")
            erreurs += 1
        else:
            nom_sortie = DOSSIER_CLEAN / f"{doc_id}_{chemin_pdf.stem[:40]}.txt"
            with open(nom_sortie, "w", encoding="utf-8") as f:
                f.write(f"document_id      : {doc_id}\n")
                f.write(f"nom_fichier      : {nom_fichier}\n")
                f.write(f"titre_document   : {titre_doc}\n")
                f.write(f"type_document    : {type_doc}\n")
                f.write(f"domaine          : {domaine_doc}\n")
                f.write(f"format_original  : {format_original}\n")
                f.write(f"date_version     : {date_version}\n")
                f.write(f"nb_pages         : {resultat['nb_pages']}\n")
                f.write(f"pages_avec_texte : {resultat['nb_pages_avec_texte']}\n")
                f.write(f"pages_vides      : {resultat['nb_pages_vides']}\n")
                f.write(f"qualite          : {resultat['qualite']}\n")
                f.write(f"remarques        : {remarques}\n")
                f.write("=" * 60 + "\n")
                for num_page, texte_page in resultat["pages_texte"]:
                    f.write(f"=== PAGE {num_page} ===\n")
                    f.write(texte_page + "\n")

            print(f"     OK {resultat['nb_pages_avec_texte']}/{resultat['nb_pages']} pages | "
                  f"titre: {titre_doc[:50]}")
            traites += 1

        lignes_csv.append({
            "document_id":        doc_id,
            "nom_fichier":        nom_fichier,
            "type_document":      type_doc,
            "domaine":            domaine_doc,
            "format_original":    format_original,
            "qualite_extraction": resultat["qualite"],
            "remarques":          remarques
        })

    colonnes = [
        "document_id", "nom_fichier", "type_document", "domaine",
        "format_original", "qualite_extraction", "remarques"
    ]

    with open(FICHIER_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=colonnes, delimiter=";")
        writer.writeheader()
        writer.writerows(lignes_csv)

    print(f"\n{'='*60}")
    print("SYNTHESE DE L'EXTRACTION COMPLETE")
    print(f"{'='*60}")
    print(f"Total documents dans corpus : {len(fichiers_pdf)}")
    print(f"  - Traités  : {traites}")
    print(f"  - Erreurs                      : {erreurs}")
    print(f"Fichiers .txt dans : {DOSSIER_CLEAN}/")
    print(f"CSV dans           : {FICHIER_CSV}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
