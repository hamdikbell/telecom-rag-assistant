import streamlit as st
from pathlib import Path
import re

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

from langchain_classic.chains import create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage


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
Retourne uniquement la question.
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
# REPONSE RAG
# ==========================


def repondre(
        history_aware_retriever,
        llm,
        question,
        conversation_id
):


    history = obtenir_chat_history(
        conversation_id
    )



    documents = history_aware_retriever.invoke(

        {

            "input": question,

            "chat_history": history

        }

    )



    contexte = construire_contexte(
        documents
    )



    prompt = PROMPT_TEMPLATE.format(

        contexte=contexte,

        question=question

    )



    response = llm.invoke(
        prompt
    )



    response = nettoyer_reponse(
        response
    )



    sources = []


    for doc in documents:

        sources.append(

            {

                "titre": doc.metadata.get(
                    "titre_document",
                    ""
                ),

                "page": doc.metadata.get(
                    "page_source",
                    ""
                )

            }

        )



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



    retriever = vectorstore.as_retriever(

        search_kwargs={

            "k": NB_CHUNKS_CONTEXTE

        }

    )



    history_aware_retriever = create_history_aware_retriever(

        llm,

        retriever,

        CONTEXTUALIZE_PROMPT

    )


except Exception as e:


    st.error(e)

    st.stop()





# ==========================
# AFFICHER CONVERSATION
# ==========================


if st.session_state.conversation_id:


    db = SessionLocal()


    messages = get_messages(

        db,

        st.session_state.conversation_id

    )


    db.close()



    for msg in messages:


        with st.chat_message(
            msg.role
        ):

            st.write(
                msg.content
            )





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

            question[:50]

        )


        st.session_state.conversation_id = conv.id


        db.close()




    with st.spinner(
        "Recherche..."
    ):



        answer, sources = repondre(

            history_aware_retriever,

            llm,

            question,

            st.session_state.conversation_id

        )




    db = SessionLocal()



    add_message(

        db,

        st.session_state.conversation_id,

        "user",

        question

    )



    add_message(

        db,

        st.session_state.conversation_id,

        "assistant",

        answer

    )



    db.close()



    st.rerun()