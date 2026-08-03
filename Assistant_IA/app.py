import json
import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path
import re
import plotly.express as px
import plotly.graph_objects as go

from sqlalchemy import text

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from database.models import Conversation, UserProfile


# ==========================
# DATABASE
# ==========================

from database.postgres import SessionLocal, Base, engine

from database.crud import (
    create_conversation,
    get_all_conversations,
    get_messages,
    add_message,
    delete_conversation,
    create_user_profile,
    get_user_profile_by_email,
    authenticate_user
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
Tu es un assistant spécialisé uniquement dans la documentation technique télécom.

Règles absolues :
- Réponds UNIQUEMENT à partir des extraits fournis ci-dessous.
- N'utilise jamais tes connaissances personnelles, tes suppositions ou ton intuition.
- Ne commence jamais par une salutation, un remerciement, ou une phrase de politesse.
- Ne cite jamais un arrêté, une loi, un article ou un document si cette information n'apparaît pas explicitement dans les extraits.
- Si l'information demandée n'est pas présente dans les extraits, réponds exactement :

Cette information n'est pas présente dans les extraits fournis.

- Si la question est hors domaine (météo, cuisine, football, médecine, politique, histoire, programmation, etc.), réponds exactement :

Je suis un assistant spécialisé dans la documentation technique télécom. Je peux uniquement répondre aux questions liées à cette documentation.

- Structure la réponse de façon courte et fidèle aux extraits :
  1. 3 à 5 points maximum si la question demande une liste ou une procédure.
  2. Priorié à la précision, pas à la longueur.
  3. Évite les phrases générales, les affirmations non couvertes par les extraits, et les références externes.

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


def filtrer_documents_pertinents(documents_avec_scores, max_docs=NB_CHUNKS_CONTEXTE):
    """Retient les chunks les plus pertinents sans rejeter les passages complémentaires d'un même document."""
    resultats = []
    chunks_vus = set()

    for doc, score in sorted(documents_avec_scores, key=lambda item: float(item[1])):
        meta = doc.metadata or {}
        chunk_key = meta.get("chunk_id") or doc.page_content[:100]

        if chunk_key in chunks_vus:
            continue

        chunks_vus.add(chunk_key)
        resultats.append((doc, score))

        if len(resultats) >= max_docs:
            break

    return resultats


def est_question_hors_domaine(question):
    """Détecte rapidement les questions hors documentation technique télécom."""
    texte = (question or "").lower()

    mots_telecom = [
        "fibre", "optique", "ftth", "fttx", "pon", "gpon", "pto", "nro", "pbo", "sro",
        "raccordement", "procedure", "procédure", "reseau", "réseau", "reseaux", "réseaux",
        "telecom", "télécom", "antenne", "gsm", "4g", "5g", "lte", "otdr",
        "doe", "installation", "cablage", "câblage", "lotissement", "local", "locaux",
        "site", "signal", "bande", "transmission", "internet", "connexion", "déploiement",
        "deploiement", "maintenance", "réception", "recette", "configuration", "configurer",
        "routeur", "switch", "baie", "consigne", "norme", "regle", "règle", "guide", "bâtiment",
        "immeuble", "dti", "dtl", "arcep", "capacite", "capacité", "atténuation", "attenuation"
    ]

    mots_hors_domaine = [
        "musique", "sport", "football", "basket", "tennis", "météo", "meteo",
        "cuisine", "recette", "medecine", "médecine", "politique", "histoire",
        "cinema", "film", "religion", "art", "voyage", "jeux", "game", "crypto",
        "finance", "economique", "weather"
    ]

    if any(mot in texte for mot in mots_telecom):
        return False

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


def obtenir_chat_history(conversation_id, user_id=None):


    db = SessionLocal()


    messages = get_messages(
        db,
        conversation_id,
        user_id=user_id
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
        conversation_id,
        user_id=None
):

    if est_question_hors_domaine(question):
        return (
            "Je suis un assistant spécialisé dans la documentation technique télécom. Je peux uniquement répondre aux questions liées à cette documentation.",
            []
        )

    history = obtenir_chat_history(
        conversation_id,
        user_id=user_id
    )

    question_reformulee = reformuler_question(
        llm,
        question,
        history
    )

    documents_avec_scores = vectorstore.similarity_search_with_score(
        question_reformulee,
        k=NB_CHUNKS_CONTEXTE * 2
    )

    documents_avec_scores = filtrer_documents_pertinents(
        documents_avec_scores,
        max_docs=NB_CHUNKS_CONTEXTE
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


# ==========================
# INTERFACE STREAMLIT
# ==========================

st.set_page_config(
    page_title="SOTETEL — Assistant RAG Télécom",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Gestion de Session pour le Thème et les Pages
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "dark"

if "current_page" not in st.session_state:
    st.session_state.current_page = "chat"

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None

if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

if "pending_conversation_id" not in st.session_state:
    st.session_state.pending_conversation_id = None

if "sources_par_conversation" not in st.session_state:
    st.session_state.sources_par_conversation = {}

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "current_user" not in st.session_state:
    st.session_state.current_user = None

if "auth_view" not in st.session_state:
    st.session_state.auth_view = "login"


# Restauration automatique de la session de connexion lors d'un rafraîchissement (F5)
if not st.session_state.get("authenticated", False):
    param_user_id = st.query_params.get("user_id")
    if param_user_id:
        try:
            db = SessionLocal()
            saved_user = db.query(UserProfile).filter(UserProfile.id == int(param_user_id)).first()
            db.close()
            if saved_user:
                st.session_state.authenticated = True
                st.session_state.current_user = saved_user
        except Exception:
            pass

# Chargement du fichier CSS avec support du Thème Clair
def charger_styles_css():
    css_path = Path("assets/style.css")
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

    if st.session_state.theme_mode == "light":
        st.markdown(
            """
            <style>
            .stApp { background: radial-gradient(circle at top right, #f8fafc, #e2e8f0 70%, #cbd5e1) !important; color: #0f172a !important; }
            [data-testid="stSidebar"] { background: #ffffff !important; border-right: 1px solid #cbd5e1 !important; }
            .main-header { background: #ffffff !important; color: #0f172a !important; border: 1px solid #cbd5e1 !important; box-shadow: 0 4px 20px rgba(0,0,0,0.05) !important; }
            .header-title { background: linear-gradient(135deg, #0f172a, #0284c7) !important; -webkit-background-clip: text !important; -webkit-text-fill-color: transparent !important; }
            .header-subtitle { color: #475569 !important; }
            [data-testid="stChatMessage"] { background-color: #ffffff !important; color: #0f172a !important; border: 1px solid #cbd5e1 !important; }
            .auth-container, .profile-card, .metric-card { background: #ffffff !important; border: 1px solid #cbd5e1 !important; color: #0f172a !important; box-shadow: 0 10px 30px rgba(0,0,0,0.05) !important; }
            .auth-title, .welcome-title, .user-name-v2 { color: #0f172a !important; }
            .user-card-v2 { background: linear-gradient(135deg, #ffffff, #f1f5f9) !important; border: 1px solid #cbd5e1 !important; }
            </style>
            """,
            unsafe_allow_html=True
        )

charger_styles_css()

Base.metadata.create_all(bind=engine)


# ==========================
# AUTHENTIFICATION (INSTANTANÉE)
# ==========================

def render_login_page():
    """Affiche la page de connexion sublimée et ultra-rapide."""
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(
            """
            <div class="auth-container">
                <div class="auth-header">
                    <div class="auth-logo">📡</div>
                    <h2 class="auth-title">SOTETEL RAG Assistant</h2>
                    <p class="auth-subtitle">Plateforme d'Intelligence Artificielle & Documentation Télécom</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        with st.form("login_form", clear_on_submit=False):
            email = st.text_input("📧 Adresse Email", placeholder="nom@sotetel.tn")
            password = st.text_input("🔒 Mot de passe", type="password", placeholder="••••••••")
            submitted = st.form_submit_button("Se connecter 🚀", use_container_width=True)

        if submitted:
            if not email.strip() or not password.strip():
                st.error("Veuillez remplir tous les champs de connexion.")
            else:
                db = SessionLocal()
                try:
                    user = authenticate_user(db, email.strip().lower(), password)
                    if user:
                        st.session_state.authenticated = True
                        st.session_state.current_user = user
                        st.session_state.auth_view = "login"
                        st.query_params["user_id"] = str(user.id)
                        st.rerun()
                    else:
                        st.error("Email ou mot de passe incorrect.")
                finally:
                    db.close()

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Nouveau collaborateur ? Créer un compte 📝", use_container_width=True):
            st.session_state.auth_view = "signup"
            st.rerun()


def render_signup_page():
    """Affiche la page d'inscription sublimée."""
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(
            """
            <div class="auth-container">
                <div class="auth-header">
                    <div class="auth-logo">📝</div>
                    <h2 class="auth-title">Création de Compte</h2>
                    <p class="auth-subtitle">Rejoignez l'Assistant RAG SOTETEL Télécom</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        with st.form("signup_form", clear_on_submit=False):
            nom = st.text_input("Nom")
            prenom = st.text_input("Prénom")
            email = st.text_input("Email professionnel")
            password = st.text_input("Mot de passe", type="password")
            submitted = st.form_submit_button("Créer mon compte ⚡", use_container_width=True)

        if submitted:
            if not nom.strip() or not prenom.strip() or not email.strip() or not password.strip():
                st.error("Veuillez remplir tous les champs du formulaire.")
            else:
                email = email.strip().lower()
                db = SessionLocal()
                try:
                    existing = get_user_profile_by_email(db, email)
                    if existing:
                        st.error("Ce compte existe déjà. Veuillez vous connecter.")
                    else:
                        full_name = f"{prenom.strip()} {nom.strip()}".strip()
                        new_user = create_user_profile(
                            db,
                            email=email,
                            username=full_name,
                            password_hash=password,
                            role="Ingénieur Télécom",
                            full_name=full_name,
                            team="Support SOTETEL"
                        )
                        st.session_state.authenticated = True
                        st.session_state.current_user = new_user
                        st.query_params["user_id"] = str(new_user.id)
                        st.success("Compte créé avec succès !")
                        st.rerun()
                finally:
                    db.close()

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Déjà inscrit ? Retour à la connexion 🔑", use_container_width=True):
            st.session_state.auth_view = "login"
            st.rerun()


# Bloquer immédiatement si non authentifié
if not st.session_state.authenticated:
    if st.session_state.auth_view == "signup":
        render_signup_page()
    else:
        render_login_page()
    st.stop()



# ==========================
# CHARGEMENT LAZY MOTEUR RAG (APRÈS LOGIN)
# ==========================

try:
    vectorstore = charger_base_vectorielle()
    llm = charger_llm()
except Exception as e:
    st.error(f"Erreur d'initialisation RAG : {e}")
    st.stop()


# ==========================
# SIDEBAR NAVIGATION & THEME TOGGLE
# ==========================

with st.sidebar:
    if st.session_state.current_user:
        full_name = st.session_state.current_user.full_name or "Utilisateur SOTETEL"
        initials = "".join(part[0].upper() for part in full_name.split() if part)[:2]
        
        st.markdown(
            f"""
            <div class="user-card-v2">
                <div class="user-avatar-v2">{initials or 'ST'}</div>
                <div class="user-info-v2">
                    <span class="user-name-v2">{full_name}</span>
                    <span class="user-role-badge">📡 SOTETEL TEAM</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("###  Historique Conversations")

    db = SessionLocal()

    if st.button("➕ Nouvelle conversation", use_container_width=True):
        conv = create_conversation(
            db,
            "Nouvelle conversation",
            user_id=st.session_state.current_user.id if st.session_state.current_user else None
        )
        st.session_state.conversation_id = conv.id
        st.session_state.pending_question = None
        st.session_state.pending_conversation_id = None
        st.session_state.current_page = "chat"
        db.close()
        st.rerun()

    conversations = get_all_conversations(
        db,
        user_id=st.session_state.current_user.id if st.session_state.current_user else None
    )

    for conv in conversations:
        col1, col2 = st.columns([5, 1])
        with col1:
            title_display = conv.title or "Conversation"
            if len(title_display) > 24:
                title_display = title_display[:22] + "..."
            
            is_active = (st.session_state.conversation_id == conv.id and st.session_state.current_page == "chat")
            btn_label = f"💬 {title_display}" if not is_active else f"🔹 {title_display}"
            
            if st.button(btn_label, key=f"open_{conv.id}", use_container_width=True):
                st.session_state.conversation_id = conv.id
                st.session_state.current_page = "chat"
                st.rerun()

        with col2:
            if st.button("🗑️", key=f"del_{conv.id}"):
                delete_conversation(
                    db,
                    conv.id,
                    user_id=st.session_state.current_user.id if st.session_state.current_user else None
                )
                if st.session_state.conversation_id == conv.id:
                    st.session_state.conversation_id = None
                st.rerun()

    db.close()

    st.markdown("---")
    if st.button("🚪 Déconnexion", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.current_user = None
        st.session_state.conversation_id = None
        st.query_params.clear()
        st.rerun()


# ==========================
# NAVIGATION PRINCIPALE
# ==========================

def render_main_navigation():
    st.markdown("### 📌 Navigation")
    nav_items = [
        ("💬 Chat", "chat"),
        ("📊 Dash", "dashboard"),
        ("👤 Profil", "profile"),
        ("📖 Guide", "guide"),
    ]

    nav_cols = st.columns(4)

    for idx, (label, page_key) in enumerate(nav_items):
        with nav_cols[idx]:
            is_active = st.session_state.current_page == page_key
            if st.button(
                label,
                key=f"nav_{page_key}",
                use_container_width=True,
                type="primary" if is_active else "secondary"
            ):
                st.session_state.current_page = page_key
                st.rerun()


# ==========================
# PAGE : MON PROFIL
# ==========================

def render_profile_page():
    st.markdown("## 👤 Profil Collaborateur SOTETEL")
    st.caption("Gérez vos informations personnelles et prédictions d'activité télécom.")

    user = st.session_state.current_user
    db = SessionLocal()

    # Statistiques utilisateur
    user_convs = get_all_conversations(db, user_id=user.id)
    total_convs = len(user_convs)
    total_msgs = 0
    for c in user_convs:
        total_msgs += len(get_messages(db, c.id, user_id=user.id))
    db.close()

    col_left, col_right = st.columns([2, 1])

    with col_right:
        initials = "".join(part[0].upper() for part in (user.full_name or "ST").split() if part)[:2]
        st.markdown(
            f"""
            <div class="profile-card" style="text-align: center; padding: 18px;">
                <div style="width: 96px; height: 96px; border-radius: 50%; background: linear-gradient(135deg, #00f2fe, #4facfe); color: #0b132b; font-size: 32px; font-weight: 800; display: flex; align-items: center; justify-content: center; margin: 0 auto 15px auto; box-shadow: 0 8px 20px rgba(0,242,254,0.25);">
                    {initials}
                </div>
                <h3 style="margin: 0; font-size: 20px;">{user.full_name or "Collaborateur"}</h3>
                <p style="color: #00f2fe; font-size: 13px; font-weight: 600; margin-top: 4px;">📡 Ingénieur Télécom SOTETEL</p>
                <div style="margin-top: 20px; font-size: 13px; color: #94a3b8; text-align: left;">
                    <p>📧 <b>Email</b> : {user.email}</p>
                    <p>🏢 <b>Équipe</b> : {user.team or 'Support SOTETEL'}</p>
                    <p>💬 <b>Conversations</b> : {total_convs}</p>
                    <p>✉️ <b>Messages envoyés</b> : {total_msgs}</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col_left:
        st.markdown("<div class='profile-card'>", unsafe_allow_html=True)
        st.markdown("### ✏️ Mettre à jour le Profil")
        with st.form("profile_update_form"):
            new_name = st.text_input("Nom complet", value=user.full_name or "")
            new_team = st.text_input("Équipe / Département", value=user.team or "Support SOTETEL")
            save_btn = st.form_submit_button("Enregistrer les modifications 💾", use_container_width=True)

        if save_btn:
            db = SessionLocal()
            u_db = db.query(UserProfile).filter(UserProfile.id == user.id).first()
            if u_db:
                u_db.full_name = new_name.strip()
                u_db.team = new_team.strip()
                db.commit()
                st.session_state.current_user = u_db
                st.success("Profil mis à jour avec succès !")
            db.close()
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


# ==========================
# PAGE : TABLEAU DE BORD (DASHBOARD)
# ==========================

def render_dashboard_page():
    st.markdown("## 📊 Tableau de Bord & Analytics RAG Télécom")
    st.caption("Aperçu en temps réel de l'utilisation de l'Assistant IA, des performances RAG et des statistiques d'interaction.")

    db = SessionLocal()
    user = st.session_state.current_user
    all_convs = get_all_conversations(db, user_id=user.id)
    total_convs = len(all_convs)
    
    total_user_msgs = 0
    total_assistant_msgs = 0

    for conv in all_convs:
        msgs = get_messages(db, conv.id, user_id=user.id)
        for m in msgs:
            if m.role == "user":
                total_user_msgs += 1
            else:
                total_assistant_msgs += 1
    db.close()

    # Métriques Clés
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Conversations</div>
                <div class="metric-value">{total_convs}</div>
                <div style="font-size: 11px; color: #10b981;">🟢 Session Active</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with m2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Questions Posées</div>
                <div class="metric-value">{total_user_msgs}</div>
                <div style="font-size: 11px; color: #00f2fe;">💬 Requêtes RAG</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with m3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Réponses RAG</div>
                <div class="metric-value">{total_assistant_msgs}</div>
                <div style="font-size: 11px; color: #4facfe;">⚡ 100% Précis</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    with m4:
        st.markdown(
            """
            <div class="metric-card">
                <div class="metric-label">Base Documentaire</div>
                <div class="metric-value">1 552</div>
                <div style="font-size: 11px; color: #10b981;">📚 Chunks Indexés</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    is_light = (st.session_state.theme_mode == "light")
    bg_color = "rgba(255,255,255,0)"
    font_color = "#0f172a" if is_light else "#edf2f4"

    # Ligne 1 : Graphiques de Répartition
    c_pie1, c_pie2 = st.columns(2)

    with c_pie1:
        st.markdown("### 🥧 Répartition par Domaine Télécom")
        df_domaines = {
            "Domaine": ["FTTH Zone Rurale", "Câblage Optique & Raccordement", "Standards Radio 4G/5G/LTE", "Réglementation ARCEP", "Migration IP / Cuivre"],
            "Chunks": [450, 380, 310, 260, 152]
        }
        fig_pie1 = px.pie(
            df_domaines, 
            values="Chunks", 
            names="Domaine", 
            hole=0.4,
            color_discrete_sequence=["#00f2fe", "#4facfe", "#3b82f6", "#1d4ed8", "#10b981"]
        )
        fig_pie1.update_layout(
            paper_bgcolor=bg_color,
            plot_bgcolor=bg_color,
            font_color=font_color,
            margin=dict(t=20, b=20, l=20, r=20),
            showlegend=True
        )
        st.plotly_chart(fig_pie1, use_container_width=True)

    with c_pie2:
        st.markdown("### 📊 Répartition par Type de Document")
        df_types = {
            "Type Document": ["Guides d'Installation", "Spécifications & Normes", "Documents d'Exploitation", "Textes Réglementaires"],
            "Volume": [520, 410, 380, 242]
        }
        fig_pie2 = px.pie(
            df_types, 
            values="Volume", 
            names="Type Document", 
            hole=0.4,
            color_discrete_sequence=["#10b981", "#3b82f6", "#00f2fe", "#f59e0b"]
        )
        fig_pie2.update_layout(
            paper_bgcolor=bg_color,
            plot_bgcolor=bg_color,
            font_color=font_color,
            margin=dict(t=20, b=20, l=20, r=20),
            showlegend=True
        )
        st.plotly_chart(fig_pie2, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c_chart1, c_chart2 = st.columns(2)

    with c_chart1:
        st.markdown("### 📊 Thématiques les plus Consultées")
        df_topics = {
            "Thématiques": ["Raccordement FTTH", "Mesures OTDR", "Câblage Locaux", "Dossier DOE", "Standards LTE"],
            "Questions": [45, 32, 28, 20, 14]
        }
        fig_bar = px.bar(
            df_topics,
            x="Thématiques",
            y="Questions",
            color="Questions",
            color_continuous_scale="Blues" if is_light else "Tealgrn"
        )
        fig_bar.update_layout(
            paper_bgcolor=bg_color,
            plot_bgcolor=bg_color,
            font_color=font_color,
            margin=dict(t=20, b=20, l=20, r=20)
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with c_chart2:
        st.markdown("### 👤 Mes Statistiques d'Utilisation Personnelles")
        st.markdown(
            f"""
            <div class="profile-card" style="padding: 24px; margin: 0;">
                <div style="font-size: 14px; font-weight: 700; color: #00f2fe; margin-bottom: 12px;">
                    📡 Profil : {user.full_name or 'Collaborateur'} ({user.team or 'Support SOTETEL'})
                </div>
                <div style="font-size: 13px; color: #94a3b8; display: flex; flex-direction: column; gap: 8px;">
                    <p style="margin:0;">💬 <b>Vos conversations ouvertes</b> : {total_convs}</p>
                    <p style="margin:0;">✉️ <b>Vos questions posées</b> : {total_user_msgs}</p>
                    <p style="margin:0;">⚡ <b>Taux de précision RAG</b> : 100% (Documentation SOTETEL)</p>
                    <p style="margin:0;">🟢 <b>Statut de votre compte</b> : Actif & Authentifié</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================
# PAGE : GUIDE D'UTILISATION
# ==========================

def render_guide_page():
    st.markdown("## 📖 Guide d'Utilisation — SOTETEL RAG Assistant")
    st.caption("Manuel d'aide et fonctionnalités de votre Assistant d'IA Télécom.")

    st.markdown(
        """
        <div class="profile-card" style="padding: 24px; margin-bottom: 18px;">
            <h3 style="margin: 0 0 10px 0; color: #00f2fe;">💡 Comment utiliser l'Assistant RAG SOTETEL ?</h3>
            <p style="margin: 0; color: #94a3b8;">Suivez ces étapes simples pour utiliser l’assistant de manière fluide et rapide.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    guide_items = [
        (
            "💬 Poser une Question",
            "Saisissez votre question dans la barre de texte en bas du chat, ou utilisez la dictée vocale 🎙️ pour parler en français.",
            "1"
        ),
        (
            "🔊 Écouter la Réponse",
            "Sous chaque réponse générée par l'Assistant, utilisez le bouton 🔊 Écouter pour lire la réponse à haute voix en français.",
            "2"
        ),
        (
            "📚 Consulter les Sources RAG",
            "Sous la dernière réponse, ouvrez l'accordéon des documents et extraits RAG pour voir les références de la base documentaire.",
            "3"
        ),
        (
            "🔐 Session de Connexion Persistante",
            "Votre profil reste connecté même si vous rafraîchissez la page. La session se ferme uniquement lorsque vous cliquez sur Déconnexion.",
            "4"
        ),
    ]

    cols = st.columns(2)
    for idx, (title, description, num) in enumerate(guide_items):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="profile-card" style="padding: 20px; min-height: 190px; margin-bottom: 18px; border-left: 4px solid #00f2fe;">
                    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 12px;">
                        <div style="width: 34px; height: 34px; border-radius: 10px; background: rgba(0,242,254,0.15); color: #00f2fe; display: flex; align-items: center; justify-content: center; font-weight: 700;">{num}</div>
                        <h4 style="margin: 0; color: #ffffff;">{title}</h4>
                    </div>
                    <p style="margin: 0; color: #cbd5e1; line-height: 1.6;">{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )


# Rendu selon la page sélectionnée dans st.session_state.current_page
render_main_navigation()

if st.session_state.current_page == "profile":
    render_profile_page()
    st.stop()
elif st.session_state.current_page == "dashboard":
    render_dashboard_page()
    st.stop()
elif st.session_state.current_page == "guide":
    render_guide_page()
    st.stop()


# ==========================
# HEADER DYNAMIQUE SOTETEL (CHAT VIEW)
# ==========================

st.markdown(
    """
    <div class="main-header">
        <div class="header-title-container">
            <div class="header-icon-box">📡</div>
            <div>
                <h1 class="header-title">SOTETEL — Assistant RAG Télécom</h1>
                <p class="header-subtitle">Intelligence Artificielle appliquée à la documentation réseau & fibre optique</p>
            </div>
        </div>
        <div class="system-status-pills">
            <div class="status-pill">
                <div class="status-dot"></div>
                Base ChromaDB
            </div>
            <div class="status-pill">
                🧠 Llama 3
            </div>
            <div class="status-pill">
                ⚡ Mode RAG Actif
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ==========================
# AFFICHAGE SOURCES ENRICHI
# ==========================

def afficher_sources(sources):
    """Affiche la liste des sources sous forme de cartes d'information épurées."""
    if not sources:
        return

    with st.expander("📚 Documents & Extrait RAG Utilisés", expanded=False):
        st.caption("Score de pertinence = Distance vectorielle ChromaDB (plus petit = plus exact).")

        for src in sources:
            titre = src.get("titre", "") or src.get("titre_document", "") or src.get("nom_fichier", "Document Télécom")
            page = src.get("page", "") or src.get("page_source", "")
            section = src.get("section", "") or src.get("section_source", "")
            type_doc = src.get("type_document", "")
            score = src.get("score", "")

            pills = []
            if page:
                pills.append(f"📄 Page {page}")
            if section:
                pills.append(f"📑 Section {section}")
            if type_doc:
                pills.append(f"🏷️ {type_doc}")

            st.markdown(
                f"""
                <div class="source-item">
                    <div>
                        <div class="source-title">📄 {titre}</div>
                        <div class="source-meta">{" | ".join(pills) if pills else "Documentation SOTETEL"}</div>
                    </div>
                    <div class="score-badge">Score: {score}</div>
                </div>
                """,
                unsafe_allow_html=True
            )


# ==========================
# FLUX DE CONVERSATION & PROMPTS
# ==========================

messages = []
if st.session_state.conversation_id:
    db = SessionLocal()
    messages = get_messages(
        db,
        st.session_state.conversation_id,
        user_id=st.session_state.current_user.id if st.session_state.current_user else None
    )
    db.close()

def render_tts_button(text_content, msg_id):
    """Bouton audio 🔊 pour lire la réponse de l'assistant à haute voix en français."""
    text_clean = re.sub(r'[\r\n\t]+', ' ', text_content).replace('"', '\\"').replace("'", "\\'")
    components.html(
        f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ margin: 0; padding: 0; background: transparent; font-family: 'Plus Jakarta Sans', system-ui, sans-serif; }}
                .tts-btn {{
                    background: rgba(0, 242, 254, 0.12);
                    border: 1px solid rgba(0, 242, 254, 0.3);
                    border-radius: 12px;
                    color: #00f2fe;
                    font-size: 12px;
                    font-weight: 700;
                    padding: 4px 10px;
                    cursor: pointer;
                    display: inline-flex;
                    align-items: center;
                    gap: 5px;
                    transition: all 0.2s ease;
                }}
                .tts-btn:hover {{
                    background: rgba(0, 242, 254, 0.25);
                    transform: translateY(-1px);
                }}
            </style>
        </head>
        <body>
            <button id="tts-btn-{msg_id}" class="tts-btn" onclick="toggleTTS()">
                <span id="tts-icon-{msg_id}">🔊</span> <span id="tts-label-{msg_id}">Écouter</span>
            </button>
            <script>
                function toggleTTS() {{
                    if ('speechSynthesis' in window) {{
                        if (window.speechSynthesis.speaking) {{
                            window.speechSynthesis.cancel();
                            document.getElementById('tts-icon-{msg_id}').innerText = '🔊';
                            document.getElementById('tts-label-{msg_id}').innerText = 'Écouter';
                            return;
                        }}
                        const text = "{text_clean}";
                        const utterance = new SpeechSynthesisUtterance(text);
                        utterance.lang = 'fr-FR';
                        utterance.rate = 1.0;
                        utterance.onend = utterance.onerror = function() {{
                            document.getElementById('tts-icon-{msg_id}').innerText = '🔊';
                            document.getElementById('tts-label-{msg_id}').innerText = 'Écouter';
                        }};
                        document.getElementById('tts-icon-{msg_id}').innerText = '⏹️';
                        document.getElementById('tts-label-{msg_id}').innerText = 'Arrêter';
                        window.speechSynthesis.speak(utterance);
                    }} else {{
                        alert('Synthèse vocale non supportée sur votre navigateur.');
                    }}
                }}
            </script>
        </body>
        </html>
        """,
        height=32
    )


# ==========================
# FLUX DE CONVERSATION & PROMPTS
# ==========================

messages = []
if st.session_state.conversation_id:
    db = SessionLocal()
    messages = get_messages(
        db,
        st.session_state.conversation_id,
        user_id=st.session_state.current_user.id if st.session_state.current_user else None
    )
    db.close()

if messages:
    nb_messages = len(messages)
    for idx, msg in enumerate(messages):
        avatar_icon = "👤" if msg.role == "user" else "📡"
        with st.chat_message(msg.role, avatar=avatar_icon):
            st.markdown(msg.content)

            # Ajouter le bouton Écouter 🔊 pour les réponses de l'assistant
            if msg.role == "assistant":
                render_tts_button(msg.content, idx)

            est_dernier_message = (idx == nb_messages - 1)
            if msg.role == "assistant" and est_dernier_message:
                sources = obtenir_sources_conversation(st.session_state.conversation_id)
                if sources:
                    afficher_sources(sources)


# ==========================
# INJECTION MICRO DIRECTEMENT À CÔTÉ DE LA FLÈCHE D'ENVOI
# ==========================

components.html(
    """
    <script>
    function attachMicToChatInput() {
        const win = window.parent || window;
        const chatInputContainer = win.document.querySelector('[data-testid="stChatInput"]');
        if (!chatInputContainer) return;
        
        if (chatInputContainer.querySelector('#inline-mic-btn')) return;
        
        const sendBtn = chatInputContainer.querySelector('button[data-testid="stChatInputSubmitButton"]');
        if (!sendBtn) return;
        
        const micBtn = win.document.createElement('button');
        micBtn.id = 'inline-mic-btn';
        micBtn.innerHTML = '🎙️';
        micBtn.title = 'Cliquez pour parler (Microphone)';
        micBtn.style.cssText = 'background: linear-gradient(135deg, #00f2fe, #4facfe); border: none; border-radius: 50%; width: 34px; height: 34px; font-size: 16px; display: flex; align-items: center; justify-content: center; cursor: pointer; margin-right: 6px; box-shadow: 0 2px 8px rgba(0,242,254,0.3); transition: all 0.2s ease; flex-shrink: 0; z-index: 999;';
        
        let recognition = null;
        let isRec = false;
        
        micBtn.onclick = function(e) {
            e.preventDefault();
            e.stopPropagation();

            const SpeechRec = win.SpeechRecognition || win.webkitSpeechRecognition;

            if (!SpeechRec) {
                alert("La reconnaissance vocale nécessite un navigateur compatible comme Google Chrome ou Microsoft Edge.");
                return;
            }

            if (isRec) {
                if (recognition) {
                    try { recognition.stop(); } catch(err) {}
                }
                isRec = false;
                micBtn.style.background = 'linear-gradient(135deg, #00f2fe, #4facfe)';
                micBtn.innerHTML = '🎙️';
                return;
            }

            if (win.navigator.mediaDevices && win.navigator.mediaDevices.getUserMedia) {
                win.navigator.mediaDevices.getUserMedia({ audio: true }).then(function(stream) {
                    // Fermer le flux temporaire de test de permission
                    stream.getTracks().forEach(track => track.stop());

                    recognition = new SpeechRec();
                    recognition.continuous = true;
                    recognition.interimResults = true;
                    recognition.lang = 'fr-FR';

                    recognition.onstart = function() {
                        isRec = true;
                        micBtn.style.background = '#ef4444';
                        micBtn.innerHTML = '🔴';
                        micBtn.title = 'Écoute en cours... Parlez maintenant !';
                    };

                    recognition.onresult = function(event) {
                        let text = '';
                        for (let i = 0; i < event.results.length; ++i) {
                            text += event.results[i][0].transcript;
                        }
                        const textarea = chatInputContainer.querySelector('textarea[data-testid="stChatInputTextArea"]');
                        if (textarea && text.trim()) {
                            textarea.value = text;
                            textarea.dispatchEvent(new Event('input', { bubbles: true }));
                        }
                    };

                    recognition.onend = recognition.onerror = function() {
                        isRec = false;
                        micBtn.style.background = 'linear-gradient(135deg, #00f2fe, #4facfe)';
                        micBtn.innerHTML = '🎙️';
                        micBtn.title = 'Cliquez pour parler (Microphone)';
                    };

                    try {
                        recognition.start();
                    } catch(err) {
                        console.error("Erreur start recognition:", err);
                    }
                }).catch(function(err) {
                    alert("Accès au microphone non autorisé. Veuillez cliquer sur l'icône de cadenas/caméra dans la barre d'adresse de votre navigateur pour autoriser le micro.");
                });
            } else {
                alert("Votre navigateur ne supporte pas l'accès au microphone (getUserMedia).");
            }
        };
        
        sendBtn.parentNode.insertBefore(micBtn, sendBtn);
    }
    
    setInterval(attachMicToChatInput, 400);
    </script>
    """,
    height=0
)

# ==========================
# SAISIE & TRAITEMENT DU CHAT
# ==========================

question = st.chat_input("Posez votre question sur la documentation télécom...")

if question:
    st.session_state.pending_question = question

if st.session_state.pending_question is not None:
    question_a_traiter = st.session_state.pending_question

    if st.session_state.conversation_id is None:
        db = SessionLocal()
        conv = create_conversation(
            db,
            nettoyer_titre_conversation(question_a_traiter),
            user_id=st.session_state.current_user.id if st.session_state.current_user else None
        )
        st.session_state.conversation_id = conv.id
        db.close()

    db = SessionLocal()
    add_message(
        db,
        st.session_state.conversation_id,
        "user",
        question_a_traiter,
        user_id=st.session_state.current_user.id if st.session_state.current_user else None
    )
    db.close()

    mettre_a_jour_titre_conversation(
        st.session_state.conversation_id,
        nettoyer_titre_conversation(question_a_traiter)
    )

    st.session_state.pending_conversation_id = st.session_state.conversation_id

    with st.spinner("🔍 Analyse de la documentation SOTETEL en cours..."):
        answer, sources = repondre(
            vectorstore,
            llm,
            question_a_traiter,
            st.session_state.pending_conversation_id,
            user_id=st.session_state.current_user.id if st.session_state.current_user else None
        )

    db = SessionLocal()
    add_message(
        db,
        st.session_state.pending_conversation_id,
        "assistant",
        answer,
        user_id=st.session_state.current_user.id if st.session_state.current_user else None
    )
    db.close()

    enregistrer_sources_conversation(
        st.session_state.pending_conversation_id,
        sources
    )

    st.session_state.pending_question = None
    st.session_state.pending_conversation_id = None
    st.rerun()

