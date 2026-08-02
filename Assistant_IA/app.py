import json
import streamlit as st
from pathlib import Path
import re

from sqlalchemy import text

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from database.models import Conversation


# ==========================
# DATABASE
# ==========================

from database.postgres import SessionLocal

from database.crud import (
    create_conversation,
    get_all_conversations,
    get_messages,
    add_message,
    delete_conversation
)



# ==========================
# CONFIGURATION
# ==========================

DOSSIER_CHROMA = Path("chroma_db")

NOM_COLLECTION = "corpus_telecom"

NOM_MODELE_EMBEDDING = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

NOM_MODELE_LLM = "llama3"

NB_CHUNKS_CONTEXTE = 5



# ==========================
# PROMPT RAG
# ==========================

PROMPT_TEMPLATE = """
Tu es un assistant spécialisé dans la documentation technique télécom.

Tu peux répondre à trois types de messages :

1. Salutations et politesse
Si l'utilisateur écrit par exemple :
- Bonjour
- Bonsoir
- Salut
- Hello
- Merci
- Au revoir
- Comment vas-tu ?

Réponds naturellement, de manière courte et polie.

Exemples :
Utilisateur : Bonjour
Assistant : Bonjour ! Comment puis-je vous aider concernant la documentation télécom ?

Utilisateur : Merci
Assistant : Avec plaisir !

------------------------------------------------------------

2. Questions techniques télécom

Pour toute question technique :

- Utilise UNIQUEMENT les informations présentes dans les extraits ci-dessous.
- N'utilise jamais tes connaissances personnelles.
- Si l'information n'existe pas dans les extraits, réponds exactement :

Cette information n'est pas présente dans les extraits fournis.

- Structure les réponses avec :
    - des étapes numérotées pour les procédures
    - des listes à puces pour les caractéristiques
    - des phrases courtes et précises

Ne cite jamais le nom des documents ni les numéros de page.

------------------------------------------------------------

3. Questions hors domaine

Si la question ne concerne pas les télécommunications ou la documentation technique
(exemple : météo, cuisine, football, programmation, médecine, politique, histoire, etc.),

réponds exactement :

Je suis un assistant spécialisé dans la documentation technique télécom. Je peux uniquement répondre aux questions liées à cette documentation.

------------------------------------------------------------

Extraits disponibles :

{contexte}

------------------------------------------------------------

Question :

{question}

Réponse :
"""



# ==========================
# PROMPT HISTORIQUE
# ==========================

CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages(
    [

        (
            "system",
            """
Tu reformules la question utilisateur en utilisant l'historique.

Transforme la question en une question autonome.

Si elle est déjà claire, retourne-la directement.

Ne réponds pas.
Retourne uniquement la question, sans aucun commentaire ni guillemets.
"""
        ),

        MessagesPlaceholder(
            "chat_history"
        ),

        (
            "human",
            "{input}"
        )

    ]
)




# ==========================
# CHARGEMENT RESSOURCES
# ==========================


@st.cache_resource
def charger_base_vectorielle():

    embeddings = HuggingFaceEmbeddings(
        model_name=NOM_MODELE_EMBEDDING
    )


    vectorstore = Chroma(

        collection_name=NOM_COLLECTION,

        embedding_function=embeddings,

        persist_directory=str(DOSSIER_CHROMA)

    )

    return vectorstore



@st.cache_resource
def charger_llm():

    return OllamaLLM(

        model=NOM_MODELE_LLM,

        temperature=0

    )




# ==========================
# UTILITAIRES
# ==========================


def construire_contexte(documents):

    blocs = []


    for doc in documents:

        meta = doc.metadata


        bloc = f"""
Document :
{meta.get('titre_document')}

Page :
{meta.get('page_source')}

Contenu :
{doc.page_content}

"""

        blocs.append(bloc)



    return "\n---\n".join(blocs)




def nettoyer_reponse(reponse):

    reponse = re.sub(
        r"\(page\s*\d+\)",
        "",
        reponse,
        flags=re.IGNORECASE
    )


    return reponse.strip()





def nettoyer_titre_conversation(question, max_len=80):
    """Construit un titre simple à partir de la première question complète."""

    texte = re.sub(r"\s+", " ", (question or "").strip())

    if not texte:
        return "Nouvelle conversation"

    if len(texte) > max_len:
        texte = texte[:max_len].rstrip() + "..."

    return texte


def est_question_hors_domaine(question):
    """Détecte rapidement les questions hors documentation technique."""

    texte = (question or "").lower()

    mots_telecom = [
        "fibre", "fibre optique", "optique", "reseau", "réseau", "reseaux", "réseaux",
        "telecom", "télécom", "antenne", "gsm", "4g", "5g", "lte", "otdr",
        "doe", "raccordement", "installation", "cablage", "câblage", "lotissement",
        "local", "locaux", "site", "signal", "bande", "transmission", "internet",
        "connexion", "déploiement", "deploiement", "maintenance", "réception", "recette",
        "configuration", "configurer", "configure", "routeur", "switch", "baie"
    ]

    marqueurs_generiques = [
        "capitale", "capital", "pays", "ville", "président", "president", "population",
        "langue", "date", "qui", "quoi", "quel", "quelle", "quels", "quelles",
        "combien", "pourquoi", "comment", "où", "ou", "est-ce"
    ]

    mots_hors_domaine = [
        "musique", "sport", "football", "basket", "tennis", "météo", "meteo",
        "cuisine", "recette", "programmation", "code", "medecine", "médecine",
        "politique", "histoire", "cinema", "film", "religion", "art", "voyage",
        "jeux", "game", "crypto", "finance", "economique", "weather", "weather forecast"
    ]

    if any(mot in texte for mot in mots_telecom):
        return False

    if any(mot in texte for mot in marqueurs_generiques):
        return True

    return any(mot in texte for mot in mots_hors_domaine)


def mettre_a_jour_titre_conversation(conversation_id, titre):
    """Met à jour le titre si la conversation n'a pas encore de titre utile."""

    if not conversation_id:
        return

    db = SessionLocal()

    try:
        conversation = (
            db.query(Conversation)
            .filter(Conversation.id == conversation_id)
            .first()
        )

        if conversation and (
            not conversation.title or conversation.title == "Nouvelle conversation"
        ):
            conversation.title = titre
            db.commit()
    finally:
        db.close()


def assurer_colonne_sources(db):
    """Ajoute la colonne sources si elle n'existe pas dans la table messages."""

    try:
        db.execute(
            text("ALTER TABLE messages ADD COLUMN IF NOT EXISTS sources TEXT")
        )
        db.commit()
    except Exception:
        db.rollback()


def obtenir_sources_conversation(conversation_id):
    sources_par_conversation = st.session_state.get("sources_par_conversation", {})

    if conversation_id in sources_par_conversation:
        return sources_par_conversation[conversation_id]

    if not conversation_id:
        return []

    db = SessionLocal()

    try:
        assurer_colonne_sources(db)
        row = db.execute(
            text(
                "SELECT sources FROM messages "
                "WHERE conversation_id = :conversation_id AND role = 'assistant' "
                "ORDER BY created_at DESC LIMIT 1"
            ),
            {"conversation_id": conversation_id}
        ).fetchone()

        if row and row[0] is not None:
            try:
                sources = json.loads(row[0])
            except Exception:
                sources = []

            sources_par_conversation[conversation_id] = sources
            st.session_state.sources_par_conversation = sources_par_conversation
            return sources
    finally:
        db.close()

    return []


def enregistrer_sources_conversation(conversation_id, sources):
    sources_par_conversation = st.session_state.setdefault("sources_par_conversation", {})
    sources_par_conversation[conversation_id] = sources if sources else []
    st.session_state.sources_par_conversation = sources_par_conversation

    if not conversation_id:
        return

    db = SessionLocal()

    try:
        assurer_colonne_sources(db)
        result = db.execute(
            text(
                "SELECT id FROM messages "
                "WHERE conversation_id = :conversation_id AND role = 'assistant' "
                "ORDER BY created_at DESC LIMIT 1"
            ),
            {"conversation_id": conversation_id}
        ).fetchone()

        if result:
            db.execute(
                text("UPDATE messages SET sources = :sources WHERE id = :message_id"),
                {"sources": json.dumps(sources if sources else []), "message_id": result[0]}
            )
            db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()


# ==========================
# HISTORIQUE LANGCHAIN
# ==========================


def obtenir_chat_history(conversation_id):


    db = SessionLocal()


    messages = get_messages(
        db,
        conversation_id
    )


    db.close()



    history = []


    for msg in messages:


        if msg.role == "user":

            history.append(
                HumanMessage(
                    content=msg.content
                )
            )


        elif msg.role == "assistant":

            history.append(
                AIMessage(
                    content=msg.content
                )
            )



    return history





# ==========================
# REFORMULATION DE LA QUESTION
# ==========================


def reformuler_question(llm, question, history):
    """
    Reformule la question utilisateur en une question autonome
    en s'appuyant sur l'historique de conversation.
    Nécessaire ici (au lieu de create_history_aware_retriever)
    car on a besoin du TEXTE de la question reformulée pour pouvoir
    ensuite appeler similarity_search_with_score() et récupérer les scores.
    """

    if not history:
        return question

    chaine_reformulation = CONTEXTUALIZE_PROMPT | llm

    question_reformulee = chaine_reformulation.invoke(
        {
            "input": question,
            "chat_history": history
        }
    )

    return question_reformulee.strip()





# ==========================
# REPONSE RAG
# ==========================


def repondre(
        vectorstore,
        llm,
        question,
        conversation_id
):

    if est_question_hors_domaine(question):
        return (
            "Je suis un assistant spécialisé dans la documentation technique télécom. Je peux uniquement répondre aux questions liées à cette documentation.",
            []
        )

    history = obtenir_chat_history(
        conversation_id
    )

    question_reformulee = reformuler_question(
        llm,
        question,
        history
    )

    documents_avec_scores = vectorstore.similarity_search_with_score(
        question_reformulee,
        k=NB_CHUNKS_CONTEXTE
    )

    documents = [doc for doc, score in documents_avec_scores]

    if not documents:
        return "Cette information n'est pas présente dans la base documentaire.", []

    contexte = construire_contexte(
        documents
    )

    if not contexte.strip():
        return "Cette information n'est pas présente dans la base documentaire.", []

    prompt = PROMPT_TEMPLATE.format(
        contexte=contexte,
        question=(question_reformulee if history else question)
    )

    response = llm.invoke(
        prompt
    )

    response = nettoyer_reponse(
        response
    )

    sources = []

    for doc, score in documents_avec_scores:

        sources.append(

            {

                "titre": doc.metadata.get(
                    "titre_document",
                    ""
                ),

                "page": doc.metadata.get(
                    "page_source",
                    ""
                ),

                "section": doc.metadata.get(
                    "section_source",
                    ""
                ),

                "type_document": doc.metadata.get(
                    "type_document",
                    ""
                ),

                "domaine": doc.metadata.get(
                    "domaine",
                    ""
                ),

                "nom_fichier": doc.metadata.get(
                    "nom_fichier",
                    ""
                ),

                "score": round(float(score), 4)

            }

        )

    if "Cette information n'est pas présente dans les extraits fournis" in response:
        return "Cette information n'est pas présente dans la base documentaire.", []

    return response, sources






# ==========================
# INTERFACE
# ==========================


st.set_page_config(

    page_title="Assistant RAG Télécom",

    page_icon="📡",

    layout="wide"

)



st.title(
    "📡 Assistant RAG Télécom"
)




# session

if "conversation_id" not in st.session_state:

    st.session_state.conversation_id = None


if "pending_question" not in st.session_state:

    st.session_state.pending_question = None


if "pending_conversation_id" not in st.session_state:

    st.session_state.pending_conversation_id = None


if "sources_par_conversation" not in st.session_state:

    st.session_state.sources_par_conversation = {}




# ==========================
# SIDEBAR
# ==========================


with st.sidebar:


    st.header(
        "💬 Conversations"
    )


    db = SessionLocal()



    if st.button(
        "➕ Nouvelle conversation"
    ):


        conv = create_conversation(

            db,

            "Nouvelle conversation"

        )


        st.session_state.conversation_id = conv.id
        st.session_state.pending_question = None
        st.session_state.pending_conversation_id = None


        db.close()


        st.rerun()



    st.divider()



    conversations = get_all_conversations(
        db
    )



    for conv in conversations:


        col1, col2 = st.columns(
            [4,1]
        )



        with col1:


            if st.button(

                conv.title,

                key=f"open_{conv.id}"

            ):


                st.session_state.conversation_id = conv.id


                st.rerun()



        with col2:


            if st.button(

                "🗑️",

                key=f"del_{conv.id}"

            ):


                delete_conversation(

                    db,

                    conv.id

                )


                st.session_state.conversation_id = None


                st.rerun()



    db.close()





# ==========================
# CHARGEMENT RAG
# ==========================


try:


    vectorstore = charger_base_vectorielle()

    llm = charger_llm()


except Exception as e:


    st.error(e)

    st.stop()





# ==========================
# AFFICHER CONVERSATION
# ==========================


def afficher_sources(sources):
    """Affiche la liste des sources avec nom du document, page, section, type et domaine."""

    if not sources:
        return

    with st.expander("📚 Sources utilisées"):

        st.caption(
            "Score = distance de similarité (plus la valeur est basse, plus le passage est pertinent)."
        )

        for src in sources:
            titre = src.get("titre", "") or src.get("titre_document", "") or src.get("nom_fichier", "")
            page = src.get("page", "") or src.get("page_source", "")
            section = src.get("section", "") or src.get("section_source", "")
            type_doc = src.get("type_document", "")
            domaine = src.get("domaine", "")

            details = []
            if titre:
                details.append(f"**{titre}**")
            if page:
                details.append(f"page {page}")
            if section:
                details.append(f"section {section}")
            if type_doc:
                details.append(f"type : {type_doc}")
            if domaine:
                details.append(f"domaine : {domaine}")

            if details:
                st.markdown(f"- {' — '.join(details)} — score : `{src.get('score', '')}`")



if st.session_state.conversation_id:


    db = SessionLocal()


    messages = get_messages(

        db,

        st.session_state.conversation_id

    )


    db.close()



    nb_messages = len(messages)


    for idx, msg in enumerate(messages):


        with st.chat_message(
            msg.role
        ):

            st.write(
                msg.content
            )


            # Affiche les sources sous le dernier message assistant
            # si elles ont été calculées pour cette conversation.
            est_dernier_message = (idx == nb_messages - 1)

            if (
                msg.role == "assistant"
                and est_dernier_message
            ):

                sources = obtenir_sources_conversation(
                    st.session_state.conversation_id
                )

                if sources:
                    afficher_sources(sources)





# ==========================
# CHAT
# ==========================


question = st.chat_input(

    "Posez votre question..."

)


if question:

    if st.session_state.conversation_id is None:

        db = SessionLocal()

        conv = create_conversation(
            db,
            "Nouvelle conversation"
        )

        st.session_state.conversation_id = conv.id
        db.close()

    db = SessionLocal()

    add_message(
        db,
        st.session_state.conversation_id,
        "user",
        question
    )
    db.close()

    mettre_a_jour_titre_conversation(
        st.session_state.conversation_id,
        nettoyer_titre_conversation(question)
    )

    st.session_state.pending_question = question
    st.session_state.pending_conversation_id = st.session_state.conversation_id

    st.rerun()


if st.session_state.pending_question is not None:

    with st.spinner(
        "Recherche..."
    ):

        answer, sources = repondre(
            vectorstore,
            llm,
            st.session_state.pending_question,
            st.session_state.pending_conversation_id
        )

    db = SessionLocal()

    add_message(
        db,
        st.session_state.pending_conversation_id,
        "assistant",
        answer
    )
    db.close()

    enregistrer_sources_conversation(
        st.session_state.pending_conversation_id,
        sources
    )

    st.session_state.pending_question = None
    st.session_state.pending_conversation_id = None

    st.rerun()