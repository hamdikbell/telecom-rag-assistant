import re
import csv
from collections import Counter
from pathlib import Path

DOSSIER_ENTREE = Path("corpus_Extraction_complete")
DOSSIER_SORTIE = Path("corpus_clean_nettoye")
FICHIER_CSV    = Path("metadata/rapport_nettoyage.csv")

DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
FICHIER_CSV.parent.mkdir(parents=True, exist_ok=True)


def lire_metadonnees(contenu: str) -> dict:
    meta = {
        "document_id":    "",
        "nom_fichier":    "",
        "titre_document": "",
        "date_version":   "",
        "type_document":  "",
        "domaine":        "",
        "statut":         "",
        "nb_pages":       "",
        "qualite":        ""
    }
    for ligne in contenu.split("\n")[:15]:
        if ":" not in ligne:
            continue
        cle_brute, valeur = ligne.split(":", 1)
        cle_normalisee = cle_brute.strip().lower().replace(" ", "_")
        cle_normalisee = re.sub(r'_+', '_', cle_normalisee)
        if cle_normalisee in meta:
            meta[cle_normalisee] = valeur.strip()
    return meta


def extraire_pages(contenu: str) -> list:
    
    separateur = "=" * 60
    if separateur in contenu:
        corps = contenu.split(separateur, 1)[1]
    else:
        corps = contenu

    morceaux = re.split(r'=== PAGE (\d+) ===\n', corps)
    pages = []
    for i in range(1, len(morceaux), 2):
        num_page = int(morceaux[i])
        texte_page = morceaux[i + 1] if i + 1 < len(morceaux) else ""
        pages.append((num_page, texte_page))
    return pages


def nettoyer_texte_page(texte: str) -> str:

    texte = re.sub(r'^\s*\d{1,4}\s*$', '', texte, flags=re.MULTILINE)
    texte = re.sub(r'^\s*[-–—=_\.]{3,}\s*$', '', texte, flags=re.MULTILINE)
    texte = re.sub(r'(\s*,\s*){3,}', ' ', texte)
    texte = re.sub(
        r'^\s*(\d+[,\.]?\d*\s+){1,5}\s*$', '', texte, flags=re.MULTILINE
    )
    texte = re.sub(r'(\w+)-\s*\n\s*(\w+)', r'\1\2', texte)

    lignes_brutes = texte.split('\n')
    lignes_filtrees = []
    for ligne in lignes_brutes:
        mots = ligne.split()
        if len(mots) > 6:
            mots_un_char = sum(1 for m in mots if len(m) <= 2)
            ratio_charabia = mots_un_char / len(mots)
            if ratio_charabia > 0.45:
                continue
        lignes_filtrees.append(ligne)
    texte = '\n'.join(lignes_filtrees)

    texte = re.sub(
        r'^\s*\d+[,\.]\d+\s+\w{1,4}[\d\',\.]+.*$', '', texte, flags=re.MULTILINE
    )

    texte = re.sub(r'[ \t]+', ' ', texte)
    texte = re.sub(r'\n{3,}', '\n\n', texte)

    lignes = [ligne.strip() for ligne in texte.split('\n')]
    lignes_nettoyees = []
    ligne_vide_precedente = False
    for ligne in lignes:
        if ligne == '':
            if not ligne_vide_precedente:
                lignes_nettoyees.append(ligne)
            ligne_vide_precedente = True
        else:
            lignes_nettoyees.append(ligne)
            ligne_vide_precedente = False
    texte = '\n'.join(lignes_nettoyees)

    lignes = texte.split('\n')
    lignes = [l for l in lignes if len(l.strip()) >= 3 or l.strip() == '']
    texte = '\n'.join(lignes).strip()

    return texte


def supprimer_repetitions(texte):

    lignes = texte.split("\n")
    resultat = []

    for ligne in lignes:
        mots = ligne.split()

        if len(mots) >= 2:
            milieu = len(mots)//2

            if mots[:milieu] == mots[milieu:]:
                ligne = " ".join(mots[:milieu])

        resultat.append(ligne)

    return "\n".join(resultat)

def supprimer_entetes_pieds_page(pages: list) -> list:
    
    if len(pages) < 4:
        return pages  

    compteur = Counter()
    lignes_bordure_par_page = []

    for _, texte in pages:
        lignes = [l.strip() for l in texte.split('\n') if l.strip()]
        bordure = lignes[:2] + lignes[-2:] if len(lignes) >= 4 else lignes
        lignes_bordure_par_page.append(bordure)
        for ligne in set(bordure):
            if 0 < len(ligne) <= 100:
                compteur[ligne] += 1

    seuil = max(3, int(len(pages) * 0.3))
    lignes_a_supprimer = {ligne for ligne, freq in compteur.items() if freq >= seuil}

    if not lignes_a_supprimer:
        return pages

    pages_nettoyees = []
    for num_page, texte in pages:
        lignes = texte.split('\n')
        lignes_filtrees = [l for l in lignes if l.strip() not in lignes_a_supprimer]
        pages_nettoyees.append((num_page, '\n'.join(lignes_filtrees)))

    return pages_nettoyees, lignes_a_supprimer


def calculer_statistiques(texte_brut: str, texte_nettoye: str) -> dict:
    nb_chars_avant  = len(texte_brut)
    nb_chars_apres  = len(texte_nettoye)
    nb_lignes_avant = len(texte_brut.split('\n'))
    nb_lignes_apres = len(texte_nettoye.split('\n'))
    nb_mots_apres   = len(texte_nettoye.split())

    reduction = 0
    if nb_chars_avant > 0:
        reduction = round((1 - nb_chars_apres / nb_chars_avant) * 100, 1)

    return {
        "nb_chars_avant":  nb_chars_avant,
        "nb_chars_apres":  nb_chars_apres,
        "nb_lignes_avant": nb_lignes_avant,
        "nb_lignes_apres": nb_lignes_apres,
        "nb_mots_apres":   nb_mots_apres,
        "reduction_pct":   reduction
    }


def evaluer_qualite_nettoyage(texte_nettoye: str, reduction: float) -> str:
    nb_mots = len(texte_nettoye.split())
    if nb_mots < 100:
        return "insuffisant"
    elif reduction > 60:
        return "nettoyage_agressif"
    elif reduction < 5:
        return "peu_de_bruit"
    else:
        return "satisfaisant"
def determiner_statut(qualite_nettoyage: str) -> str:

    correspondance = {
        "satisfaisant": "Retenu",
        "peu_de_bruit": "Retenu",
        "nettoyage_agressif": "À vérifier",
        "insuffisant": "Rejeté"
    }

    return correspondance.get(qualite_nettoyage, "À vérifier")

def main():
    fichiers_txt = sorted(DOSSIER_ENTREE.glob("*.txt"))

    if not fichiers_txt:
        print(f"Aucun fichier .txt trouvé dans '{DOSSIER_ENTREE}'.")
        return

    print(f"{len(fichiers_txt)} fichier(s) trouvé(s) dans {DOSSIER_ENTREE}/")
    print("Nettoyage en cours...\n")

    lignes_csv = []
    total   = len(fichiers_txt)
    reussis = 0
    erreurs = 0

    for chemin_txt in fichiers_txt:
        print(f"Nettoyage : {chemin_txt.name}")

        try:
            with open(chemin_txt, "r", encoding="utf-8") as f:
                contenu_complet = f.read()

            meta  = lire_metadonnees(contenu_complet)
            pages = extraire_pages(contenu_complet)

            texte_brut_total = "\n".join(t for _, t in pages)

            pages_nettoyees_brut = [(n, nettoyer_texte_page(t)) for n, t in pages]

            resultat_entetes = supprimer_entetes_pieds_page(pages_nettoyees_brut)
            if isinstance(resultat_entetes, tuple):
                pages_finales, lignes_supprimees = resultat_entetes
            else:
                pages_finales, lignes_supprimees = resultat_entetes, set()

            texte_nettoye_total = "\n\n".join(t for _, t in pages_finales if t.strip())

            stats   = calculer_statistiques(texte_brut_total, texte_nettoye_total)
            qualite = evaluer_qualite_nettoyage(texte_nettoye_total, stats["reduction_pct"])
            statut = determiner_statut(qualite)

            print(f"   Mots : {stats['nb_mots_apres']} | "
                  f"Réduction : {stats['reduction_pct']}% | "
                  f"Qualité : {qualite} | "
                  f"En-têtes/pieds supprimés : {len(lignes_supprimees)}")

            nom_sortie = DOSSIER_SORTIE / chemin_txt.name
            with open(nom_sortie, "w", encoding="utf-8") as f:
                f.write(f"document_id       : {meta.get('document_id', '')}\n")
                f.write(f"nom_fichier       : {meta.get('nom_fichier', '')}\n")
                f.write(f"titre_document    : {meta.get('titre_document', '')}\n")
                f.write(f"date_version      : {meta.get('date_version', '')}\n")
                f.write(f"type_document     : {meta.get('type_document', '')}\n")
                f.write(f"domaine           : {meta.get('domaine', '')}\n")
                f.write(f"statut            : {statut}\n")
                f.write(f"nb_pages          : {meta.get('nb_pages', '')}\n")
                f.write(f"qualite_extraction : {meta.get('qualite', '')}\n")
                f.write(f"qualite_nettoyage : {qualite}\n")
                f.write(f"nb_mots           : {stats['nb_mots_apres']}\n")
                f.write(f"reduction_pct     : {stats['reduction_pct']}%\n")
                f.write("=" * 60 + "\n")
                for num_page, texte_page in pages_finales:
                    f.write(f"=== PAGE {num_page} ===\n")
                    f.write(texte_page + "\n")

            reussis += 1

            lignes_csv.append({
                "fichier":          chemin_txt.name,
                "document_id":      meta.get("document_id", ""),
                "nom_fichier":      meta.get("nom_fichier", ""),
                "titre_document":   meta.get("titre_document", ""),
                "date_version":     meta.get("date_version", ""),
                "type_document":    meta.get("type_document", ""),
                "domaine":          meta.get("domaine", ""),
                "statut": statut,
                "nb_lignes_avant":  stats["nb_lignes_avant"],
                "nb_lignes_apres":  stats["nb_lignes_apres"],
                "reduction_pct":    stats["reduction_pct"],
                "qualite_nettoyage": qualite,
                "entetes_supprimes": len(lignes_supprimees)
            })

        except Exception as e:
            print(f"   ERREUR : {e}")
            erreurs += 1

    colonnes = [
        "fichier", "document_id", "nom_fichier", "titre_document", "date_version", "type_document",
        "domaine", "statut", "nb_lignes_avant", "nb_lignes_apres",
        "reduction_pct", "qualite_nettoyage", "entetes_supprimes"
    ]

    with open(FICHIER_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=colonnes, delimiter=";")
        writer.writeheader()
        writer.writerows(lignes_csv)

    print(f"\n{'='*60}")
    print("SYNTHESE DU NETTOYAGE")
    print(f"{'='*60}")
    print(f"Total fichiers traités : {total}")
    print(f"  - Réussis            : {reussis}")
    print(f"  - Erreurs            : {erreurs}")
    print(f"Fichiers nettoyés dans : {DOSSIER_SORTIE}/")
    print(f"Rapport CSV dans       : {FICHIER_CSV}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
