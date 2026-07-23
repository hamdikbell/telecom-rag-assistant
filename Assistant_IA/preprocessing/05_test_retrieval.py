import csv
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# --- Configuration ---
DOSSIER_CHROMA   = Path("chroma_db")
NOM_COLLECTION   = "corpus_telecom"
NOM_MODELE_EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

FICHIER_RESULTATS = Path("metadata/resultats_retrieval.csv")

NB_RESULTATS_PAR_QUESTION = 5  

QUESTIONS_TEST = [
    "Quelle est la procédure d'installation d'un site GSM ?",
    "Comment effectuer une mesure OTDR sur une liaison fibre optique ?",
    "Quelles sont les règles d'ingénierie pour le raccordement fibre en immeuble neuf ?",
    "Qu'est-ce qu'un DOE et quels documents doit-il contenir ?",
    "Quelles sont les consignes de sécurité pour l'installation d'antennes en hauteur ?",
    "Comment raccorder un abonné FTTH en zone rurale pavillonnaire ?",
    "Quelles sont les spécifications des interfaces radioélectriques LTE ?",
    "Comment identifier et localiser un défaut sur une fibre optique ?",
    "Quelles sont les règles de précâblage fibre pour un lotissement ?",
    "Quels équipements sont nécessaires pour déployer un réseau 5G ?",
    "Comment vérifier la conformité d'un raccordement fibre avant livraison ?",
    "Quelles sont les étapes de recette d'un câblage optique ?",
    "Quels sont les types de fibres optiques utilisés dans les réseaux télécom ?",
    "Comment gérer la mutualisation des réseaux fibre entre opérateurs ?",
    "Quelles sont les obligations réglementaires pour le raccordement fibre en immeuble neuf ?",
    "Quelles consignes respecter lors de travaux à proximité des réseaux enterrés ?",
    "Comment dimensionner un réseau radio 4G pour améliorer la couverture ?",
    "Quelles sont les spécifications d'un Point de Branchement Optique (PBO) ?",
    "Comment exploiter les services télécom pour une TPE ou PME ?",
    "Quelles sont les étapes de déploiement d'une infrastructure télécom en immeuble résidentiel ?",
]


def charger_base_vectorielle():
    print(f"Chargement du modele d'embedding : {NOM_MODELE_EMBEDDING}")
    embeddings = HuggingFaceEmbeddings(model_name=NOM_MODELE_EMBEDDING)

    print(f"Rechargement de la base ChromaDB depuis : {DOSSIER_CHROMA}/")
    vectorstore = Chroma(
        collection_name=NOM_COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(DOSSIER_CHROMA)
    )
    return vectorstore

def enrichir_question_definition(question: str) -> str:
    
    if question.lower().startswith(("qu'est-ce qu'un", "qu'est-ce qu'une", "que signifie")):
        return question + " définition acronyme sigle glossaire"
    return question

def tester_question(vectorstore, question: str, k: int) -> list:
    
    question_recherche = enrichir_question_definition(question)
    resultats = vectorstore.similarity_search_with_score(question_recherche, k=k)
    

    lignes = []
    for rang, (document, score) in enumerate(resultats, start=1):
        lignes.append({
            "rang":            rang,
            "score_distance":  round(score, 4),
            "chunk_id":        document.metadata.get("chunk_id", ""),
            "document_id":     document.metadata.get("document_id", ""),
            "titre_document":  document.metadata.get("titre_document", ""),
            "domaine":         document.metadata.get("domaine", ""),
            "page_source":     document.metadata.get("page_source", ""),
            "section_source":  document.metadata.get("section_source", ""),
            "extrait_texte":   document.page_content[:200].replace("\n", " ")
        })
    return lignes


def main():
    print("=" * 60)
    print("TESTS DE RETRIEVAL - SEMAINE 4")
    print("=" * 60)

    vectorstore = charger_base_vectorielle()

    toutes_lignes_csv = []

    for num_question, question in enumerate(QUESTIONS_TEST, start=1):
        print(f"\n{'='*60}")
        print(f"Q{num_question}: {question}")
        print(f"{'='*60}")

        resultats = tester_question(vectorstore, question, NB_RESULTATS_PAR_QUESTION)

        for res in resultats:
            print(f"  [{res['rang']}] score={res['score_distance']} | "
                  f"{res['titre_document'][:40]} | "
                  f"page={res['page_source']} | section={res['section_source'][:30]}")
            print(f"      -> {res['extrait_texte']}...")

            ligne_csv = {"question_num": num_question, "question": question}
            ligne_csv.update(res)
            toutes_lignes_csv.append(ligne_csv)

    FICHIER_RESULTATS.parent.mkdir(parents=True, exist_ok=True)
    colonnes = [
        "question_num", "question", "rang", "score_distance",
        "chunk_id", "document_id", "titre_document", "domaine",
        "page_source", "section_source", "extrait_texte"
    ]

    with open(FICHIER_RESULTATS, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=colonnes, delimiter=";")
        writer.writeheader()
        writer.writerows(toutes_lignes_csv)

    print(f"\n{'='*60}")
    print("SYNTHESE DES TESTS DE RETRIEVAL")
    print(f"{'='*60}")
    print(f"Questions testees    : {len(QUESTIONS_TEST)}")
    print(f"Resultats par question : {NB_RESULTATS_PAR_QUESTION}")
    print(f"Total resultats       : {len(toutes_lignes_csv)}")
    print(f"CSV sauvegarde dans   : {FICHIER_RESULTATS}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()