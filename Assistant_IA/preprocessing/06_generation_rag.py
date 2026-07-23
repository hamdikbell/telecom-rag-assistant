import csv
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

# --- Configuration ---
DOSSIER_CHROMA   = Path("chroma_db")
NOM_COLLECTION   = "corpus_telecom"
NOM_MODELE_EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
NOM_MODELE_LLM   = "llama3"
NB_CHUNKS_CONTEXTE = 5

FICHIER_RESULTATS = Path("metadata/resultats_generation.csv")

PROMPT_TEMPLATE = """Tu es un assistant technique specialise dans la documentation d'ingenierie telecom.

REGLES STRICTES A RESPECTER :
1. Reponds UNIQUEMENT a partir des extraits fournis ci-dessous. N'utilise JAMAIS
   tes connaissances generales, meme si elles semblent liees au sujet.
2. Si les extraits ne contiennent pas l'information demandee (meme partiellement),
   dis explicitement : "Cette information n'est pas presente dans les extraits fournis."
   Ne complete jamais avec des connaissances externes.
3. Ne mentionne JAMAIS le nom d'un document, un numero de page, ou "selon le guide X"
   dans ta reponse. Les sources seront affichees separement par le systeme.
4. Reste strictement factuel : ne developpe pas d'acronymes ou de sigles si leur
   signification n'apparait pas explicitement dans les extraits fournis.

Extraits disponibles :
{contexte}

Question : {question}

Reponse (en respectant strictement les 4 regles ci-dessus) :"""

QUESTIONS_A_TESTER = [
    "Quelle est la procédure d'installation d'un site GSM ?",
    "Comment effectuer une mesure OTDR sur une liaison fibre optique ?",
    "Quelles sont les règles d'ingénierie pour le raccordement fibre en immeuble neuf ?",
    "Comment raccorder un abonné FTTH en zone rurale pavillonnaire ?",
    "Quels sont les types de fibres optiques utilisés dans les réseaux télécom ?",
    "Comment gérer la mutualisation des réseaux fibre entre opérateurs ?",
    "Quelles sont les obligations réglementaires pour le raccordement fibre en immeuble neuf ?",
]


def charger_base_vectorielle():
    embeddings = HuggingFaceEmbeddings(model_name=NOM_MODELE_EMBEDDING)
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

def construire_contexte(resultats) -> str:
    blocs = []
    for document, score in resultats:
        meta = document.metadata
        bloc = (
            f"[Source : {meta.get('titre_document', 'inconnu')} "
            f"- page {meta.get('page_source', '?')} "
            f"- section {meta.get('section_source', '?')}]\n"
            f"{document.page_content}\n"
        )
        blocs.append(bloc)
    return "\n---\n".join(blocs)

import re

def nettoyer_reponse(reponse: str, titres_documents: list) -> str:
   
    reponse_nettoyee = reponse
    for titre in titres_documents:
        if titre and len(titre) > 5:
            reponse_nettoyee = re.sub(
                re.escape(titre), "[la documentation]", reponse_nettoyee, flags=re.IGNORECASE
            )
    reponse_nettoyee = re.sub(r'\(?page\s*\d+([-–]\d+)?\)?', '', reponse_nettoyee, flags=re.IGNORECASE)
    reponse_nettoyee = re.sub(
        r"^(En respectant strictement les règles[^:]*:\s*)", "", reponse_nettoyee, flags=re.IGNORECASE
    )
    return reponse_nettoyee

def repondre_a_question(vectorstore, llm, question: str) -> dict:
    question_recherche = enrichir_question_definition(question)
    resultats = vectorstore.similarity_search_with_score(question_recherche, k=NB_CHUNKS_CONTEXTE)

    contexte = construire_contexte(resultats)
    prompt = PROMPT_TEMPLATE.format(contexte=contexte, question=question)

    reponse = llm.invoke(prompt)
    titres_sources = [doc.metadata.get("titre_document", "") for doc, _ in resultats]
    reponse = nettoyer_reponse(reponse, titres_sources)

    sources = [
        {
            "titre_document": doc.metadata.get("titre_document", ""),
            "page_source": doc.metadata.get("page_source", ""),
            "section_source": doc.metadata.get("section_source", ""),
            "score": round(score, 4)
        }
        for doc, score in resultats
    ]

    return {"question": question, "reponse": reponse, "sources": sources}


def main():
    print("=" * 60)
    print("PIPELINE RAG COMPLET - RETRIEVAL + GENERATION (multi-questions)")
    print("=" * 60)

    print(f"\nChargement de la base vectorielle...")
    vectorstore = charger_base_vectorielle()

    print(f"Connexion au modele Ollama ({NOM_MODELE_LLM})...")
    llm = OllamaLLM(model=NOM_MODELE_LLM, temperature=0)

    lignes_csv = []

    for num, question in enumerate(QUESTIONS_A_TESTER, start=1):
        print(f"\n{'='*60}")
        print(f"[{num}/{len(QUESTIONS_A_TESTER)}] Question : {question}")
        print("Generation en cours...")

        resultat = repondre_a_question(vectorstore, llm, question)

        print(f"\nReponse :\n{resultat['reponse']}\n")
        print("Sources :")
        for src in resultat["sources"]:
            print(f"  - {src['titre_document']} (page {src['page_source']}, score {src['score']})")

        sources_texte = " | ".join(
            f"{s['titre_document']} (p.{s['page_source']}, score {s['score']})"
            for s in resultat["sources"]
        )

        lignes_csv.append({
            "question_num": num,
            "question": resultat["question"],
            "reponse_generee": resultat["reponse"].replace("\n", " "),
            "nb_sources": len(resultat["sources"]),
            "sources": sources_texte
        })

    FICHIER_RESULTATS.parent.mkdir(parents=True, exist_ok=True)
    colonnes = ["question_num", "question", "reponse_generee", "nb_sources", "sources"]

    with open(FICHIER_RESULTATS, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=colonnes, delimiter=";")
        writer.writeheader()
        writer.writerows(lignes_csv)

    print(f"\n{'='*60}")
    print("SYNTHESE")
    print(f"{'='*60}")
    print(f"Questions testees : {len(QUESTIONS_A_TESTER)}")
    print(f"Resultats sauvegardes dans : {FICHIER_RESULTATS}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()