import csv
import re
from pathlib import Path

DOSSIER_ENTREE = Path("corpus_clean_nettoye")
FICHIER_CSV        = Path("metadata/corpus_chunks.csv")
FICHIER_COMPARAISON = Path("metadata/comparaison_chunking.csv")
FICHIER_CSV.parent.mkdir(parents=True, exist_ok=True)

TAILLE_CHUNK  = 400
CHEVAUCHEMENT = 80


def lire_metadonnees(contenu: str) -> dict:
    meta = {
        "document_id": "", "nom_fichier": "", "titre_document": "","date_version": "",
        "type_document": "", "domaine": "", "statut": "Retenu", "nb_pages": "",
    }
    for ligne in contenu.split("\n")[:20]:
        if ":" in ligne:
            cle_brute, _, valeur = ligne.partition(":")
            cle = cle_brute.strip().lower().replace(" ", "_")
            valeur = valeur.strip()
            if cle in meta:
                meta[cle] = valeur
    return meta


def extraire_pages(contenu: str) -> list:
    separateur = "=" * 60
    corps = contenu.split(separateur, 1)[1] if separateur in contenu else contenu
    morceaux = re.split(r'=== PAGE (\d+) ===\n', corps)
    pages = []
    for i in range(1, len(morceaux), 2):
        num_page = int(morceaux[i])
        texte_page = morceaux[i + 1] if i + 1 < len(morceaux) else ""
        pages.append((num_page, texte_page))
    return pages


def construire_texte_et_cartes(pages: list):
  
    texte_complet = ""
    carte_pages = []
    mot_courant = 0

    for num_page, texte_page in pages:
        texte_page = texte_page.strip()
        if not texte_page:
            continue
        nb_mots_page = len(texte_page.split())
        carte_pages.append((mot_courant, mot_courant + nb_mots_page, num_page))
        texte_complet += texte_page + "\n\n"
        mot_courant += nb_mots_page

    return texte_complet.strip(), carte_pages


def pages_pour_intervalle(carte_pages: list, mot_debut: int, mot_fin: int) -> str:
    pages_trouvees = []
    for debut, fin, num_page in carte_pages:
        if mot_debut < fin and mot_fin > debut:
            pages_trouvees.append(num_page)
    if not pages_trouvees:
        return ""
    if len(pages_trouvees) == 1:
        return str(pages_trouvees[0])
    return f"{min(pages_trouvees)}-{max(pages_trouvees)}"


def detecter_sections(texte: str) -> list:
    sections = []
    mots_cumules = 0
    for ligne in texte.split('\n'):
        nb_mots_ligne = len(ligne.split())
        ligne_strip = ligne.strip()
        if ligne_strip and (
            (len(ligne_strip) < 80 and ligne_strip.isupper()) or
            ligne_strip.startswith('#') or
            re.match(r'^\d+[\.\)]\s+[A-ZÀ-Ü]', ligne_strip) or
            re.match(r'^[A-ZÀ-Ü][A-ZÀ-Üa-zà-ü\s]{3,50}$', ligne_strip)
        ):
            sections.append((mots_cumules, ligne_strip))
        mots_cumules += nb_mots_ligne
    return sections


def section_pour_position(sections: list, position_mot: int) -> str:
    section_courante = ""
    for pos, titre in sections:
        if pos <= position_mot:
            section_courante = titre
        else:
            break
    return section_courante


def chunking_fixe(texte: str, taille: int, chevauchement: int) -> list:
    mots = texte.split()
    chunks = []
    debut = 0
    while debut < len(mots):
        fin = min(debut + taille, len(mots))
        chunk = ' '.join(mots[debut:fin])
        chunks.append((chunk, debut, fin))
        if fin == len(mots):
            break
        debut += taille - chevauchement
    return chunks


def chunking_par_paragraphe(texte: str, taille_max: int) -> list:
    paragraphes = re.split(r'\n{2,}', texte)
    chunks = []
    chunk_courant = ""
    mots_courant = 0
    mot_debut_chunk = 0
    position_globale = 0

    for para in paragraphes:
        para = para.strip()
        if not para:
            continue
        nb_mots_para = len(para.split())

        if nb_mots_para > taille_max:
            if chunk_courant:
                chunks.append((chunk_courant.strip(), mot_debut_chunk, position_globale))
                chunk_courant = ""
                mots_courant = 0
            sous_chunks = chunking_fixe(para, taille_max, taille_max // 5)
            for sc_texte, sc_debut, sc_fin in sous_chunks:
                chunks.append((sc_texte, position_globale + sc_debut, position_globale + sc_fin))
            position_globale += nb_mots_para
            mot_debut_chunk = position_globale
            continue

        if mots_courant + nb_mots_para > taille_max and chunk_courant:
            chunks.append((chunk_courant.strip(), mot_debut_chunk, position_globale))
            chunk_courant = para
            mots_courant = nb_mots_para
            mot_debut_chunk = position_globale
        else:
            chunk_courant = (chunk_courant + "\n\n" + para).strip()
            mots_courant += nb_mots_para

        position_globale += nb_mots_para

    if chunk_courant.strip():
        chunks.append((chunk_courant.strip(), mot_debut_chunk, position_globale))

    return chunks


def choisir_strategie(texte: str) -> str:
    nb_doubles_sauts = len(re.findall(r'\n{2,}', texte))
    nb_mots = len(texte.split())
    ratio = nb_doubles_sauts / (nb_mots / 100) if nb_mots > 0 else 0
    return "paragraphe" if ratio >= 0.5 else "fixe"


def generer_remarque(nb_mots: int, texte_chunk: str) -> str:
    if nb_mots < 30:
        return "chunk très court - à vérifier"
    if nb_mots > TAILLE_CHUNK + 50:
        return "chunk plus long que prévu"
    mots = texte_chunk.split()
    if mots:
        ratio_courts = sum(1 for m in mots if len(m) <= 2) / len(mots)
        if ratio_courts > 0.4:
            return "texte possiblement bruité"
    return ""


def main():
    fichiers_txt = sorted(DOSSIER_ENTREE.glob("*.txt"))
    if not fichiers_txt:
        print(f"Aucun fichier .txt trouvé dans '{DOSSIER_ENTREE}'.")
        return

    print(f"{len(fichiers_txt)} fichier(s) trouvé(s) dans {DOSSIER_ENTREE}/")
    print(f"Paramètres : taille={TAILLE_CHUNK} mots | chevauchement={CHEVAUCHEMENT} mots\n")

    toutes_lignes_csv = []
    lignes_comparaison = []
    chunk_global_id = 0
    total_chunks = 0
    total_docs = 0
    nb_strategie_paragraphe = 0
    nb_strategie_fixe = 0

    for chemin_txt in fichiers_txt:
        try:
            with open(chemin_txt, "r", encoding="utf-8") as f:
                contenu = f.read()

            meta  = lire_metadonnees(contenu)
            meta["statut"] = "Retenu"
            pages = extraire_pages(contenu)
            texte, carte_pages = construire_texte_et_cartes(pages)
            sections = detecter_sections(texte)
            strategie = choisir_strategie(texte)

            if strategie == "paragraphe":
                chunks_retenus = chunking_par_paragraphe(texte, TAILLE_CHUNK)
                nb_strategie_paragraphe += 1
            else:
                chunks_retenus = chunking_fixe(texte, TAILLE_CHUNK, CHEVAUCHEMENT)
                nb_strategie_fixe += 1

            chunks_fixe_test = chunking_fixe(texte, TAILLE_CHUNK, CHEVAUCHEMENT)
            chunks_para_test = chunking_par_paragraphe(texte, TAILLE_CHUNK)

            def stats_chunks(liste):
                tailles = [len(t.split()) for t, _, _ in liste]
                moyenne = round(sum(tailles) / len(tailles), 1) if tailles else 0
                return len(liste), moyenne, min(tailles) if tailles else 0, max(tailles) if tailles else 0

            nb_f, moy_f, min_f, max_f = stats_chunks(chunks_fixe_test)
            nb_p, moy_p, min_p, max_p = stats_chunks(chunks_para_test)

            lignes_comparaison.append({
                "document_id": meta.get("document_id", ""),
                "nom_fichier": meta.get("nom_fichier", ""),
                "strategie_retenue": strategie,
                "nb_chunks_fixe": nb_f, "taille_moy_fixe": moy_f,
                "taille_min_fixe": min_f, "taille_max_fixe": max_f,
                "nb_chunks_paragraphe": nb_p, "taille_moy_paragraphe": moy_p,
                "taille_min_paragraphe": min_p, "taille_max_paragraphe": max_p,
            })

            nb_chunks = len(chunks_retenus)
            total_chunks += nb_chunks
            total_docs += 1

            print(f"[{meta.get('document_id', chemin_txt.stem[:10])}] "
                  f"{chemin_txt.name[:45]} -> {nb_chunks} chunks ({strategie}) | "
                  f"comparaison: fixe={nb_f} para={nb_p}")

            for i, (chunk_texte, mot_debut, mot_fin) in enumerate(chunks_retenus, start=1):
                chunk_global_id += 1
                nb_mots_chunk = len(chunk_texte.split())
                page_src = pages_pour_intervalle(carte_pages, mot_debut, mot_fin)
                section_src = section_pour_position(sections, mot_debut)
                remarque = generer_remarque(nb_mots_chunk, chunk_texte)

                toutes_lignes_csv.append({
                    "chunk_id": f"chunk_{chunk_global_id:05d}",
                    "document_id": meta.get("document_id", ""),
                    "nom_fichier": meta.get("nom_fichier", ""),
                    "titre_document": meta.get("titre_document", ""),
                    "date_version": meta.get("date_version", ""),
                    "type_document": meta.get("type_document", ""),
                    "domaine": meta.get("domaine", ""),
                    "statut": meta.get("statut", "Retenu"),
                    "page_source": page_src,
                    "section_source": section_src,
                    "chunk_local": i,
                    "nb_chunks_doc": nb_chunks,
                    "nb_mots": nb_mots_chunk,
                    "strategie": strategie,
                    "remarques": remarque,
                    "texte_chunk": chunk_texte.replace("\n", " ").strip()
                })

        except Exception as e:
            print(f"ERREUR sur {chemin_txt.name} : {e}")

    colonnes = [
        "chunk_id", "document_id", "nom_fichier", "titre_document","date_version",
        "type_document", "domaine", "statut", "page_source", "section_source",
        "chunk_local", "nb_chunks_doc", "nb_mots", "strategie", "remarques",
        "texte_chunk"
    ]
    with open(FICHIER_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=colonnes, delimiter=";")
        writer.writeheader()
        writer.writerows(toutes_lignes_csv)

    colonnes_comp = [
        "document_id", "nom_fichier", "strategie_retenue",
        "nb_chunks_fixe", "taille_moy_fixe", "taille_min_fixe", "taille_max_fixe",
        "nb_chunks_paragraphe", "taille_moy_paragraphe", "taille_min_paragraphe", "taille_max_paragraphe"
    ]
    with open(FICHIER_COMPARAISON, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=colonnes_comp, delimiter=";")
        writer.writeheader()
        writer.writerows(lignes_comparaison)

    print(f"\n{'='*60}")
    print("SYNTHESE DU CHUNKING")
    print(f"{'='*60}")
    print(f"Documents traités        : {total_docs}")
    print(f"Total chunks              : {total_chunks}")
    print(f"Moyenne chunks/doc        : {round(total_chunks/total_docs, 1) if total_docs > 0 else 0}")
    print(f"Stratégie 'paragraphe'    : {nb_strategie_paragraphe} documents")
    print(f"Stratégie 'fixe'          : {nb_strategie_fixe} documents")
    print(f"CSV chunks                : {FICHIER_CSV}")
    print(f"CSV comparaison strategies: {FICHIER_COMPARAISON}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
