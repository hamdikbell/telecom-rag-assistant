import pandas as pd
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_core.documents import Document

# --- Configuration ---
FICHIER_CHUNKS   = Path("metadata/corpus_chunks.csv")
DOSSIER_CHROMA   = Path("chroma_db")
NOM_COLLECTION   = "corpus_telecom"

NOM_MODELE_EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def charger_chunks(fichier_csv: Path) -> pd.DataFrame:
    if not fichier_csv.exists():
        raise FileNotFoundError(f"Fichier introuvable : {fichier_csv}")
    df = pd.read_csv(fichier_csv, sep=";", encoding="utf-8-sig")
    print(f"{len(df)} chunks charges depuis {fichier_csv}")
    return df


def construire_documents(df: pd.DataFrame) -> list:
    
    documents = []
    for _, ligne in df.iterrows():
        texte = str(ligne.get("texte_chunk", "")).strip()
        if not texte:
            continue

        metadonnees = {
            "chunk_id":        str(ligne.get("chunk_id", "")),
            "document_id":     str(ligne.get("document_id", "")),
            "nom_fichier":     str(ligne.get("nom_fichier", "")),
            "titre_document":  str(ligne.get("titre_document", "")),
            "type_document":   str(ligne.get("type_document", "")),
            "domaine":         str(ligne.get("domaine", "")),
            "page_source":     str(ligne.get("page_source", "")),
            "section_source":  str(ligne.get("section_source", "")),
            "strategie":       str(ligne.get("strategie", "")),
        }

        documents.append(Document(page_content=texte, metadata=metadonnees))

    print(f"{len(documents)} documents LangChain construits (avec texte non vide)")
    return documents


def main():
    print("=" * 60)
    print("VECTORISATION ET INDEXATION - SEMAINE 4")
    print("=" * 60)

    df = charger_chunks(FICHIER_CHUNKS)
    documents = construire_documents(df)
    print(f"\nChargement du modele d'embedding : {NOM_MODELE_EMBEDDING}")
    print("(premier lancement : telechargement du modele, peut prendre 1-2 min)")
    embeddings = HuggingFaceEmbeddings(model_name=NOM_MODELE_EMBEDDING)

    print(f"\nCreation de la base vectorielle dans : {DOSSIER_CHROMA}/")
    print("(cette etape peut prendre plusieurs minutes selon le nombre de chunks)")

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=NOM_COLLECTION,
        persist_directory=str(DOSSIER_CHROMA)
    )

    print("\n" + "=" * 60)
    print("SYNTHESE DE L'INDEXATION")
    print("=" * 60)
    print(f"Chunks indexes       : {len(documents)}")
    print(f"Modele d'embedding   : {NOM_MODELE_EMBEDDING}")
    print(f"Base ChromaDB        : {DOSSIER_CHROMA}/")
    print(f"Collection           : {NOM_COLLECTION}")
    print("=" * 60)
    print("\nLa base vectorielle est prete pour les tests de retrieval.")


if __name__ == "__main__":
    main()