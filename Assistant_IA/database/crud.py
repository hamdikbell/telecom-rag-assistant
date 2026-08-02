from sqlalchemy.orm import Session
from database.models import Conversation, Message


# ============================================================
# CONVERSATIONS
# ============================================================

def create_conversation(db: Session, title="Nouvelle conversation"):
    """
    Créer une nouvelle conversation
    """

    conversation = Conversation(
        title=title
    )

    db.add(conversation)
    db.commit()
    db.refresh(conversation)

    return conversation



def get_all_conversations(db: Session):
    """
    Récupérer toutes les conversations
    pour afficher dans la sidebar
    """

    return (
        db.query(Conversation)
        .order_by(Conversation.created_at.desc())
        .all()
    )



def get_conversation(db: Session, conversation_id: int):
    """
    Récupérer une conversation précise
    """

    return (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id
        )
        .first()
    )



def delete_conversation(db: Session, conversation_id: int):
    """
    Supprimer une conversation
    Les messages seront supprimés automatiquement
    si ON DELETE CASCADE est activé côté PostgreSQL
    """

    conversation = (
        db.query(Conversation)
        .filter(
            Conversation.id == conversation_id
        )
        .first()
    )

    if conversation:
        db.delete(conversation)
        db.commit()

        return True

    return False



# ============================================================
# MESSAGES
# ============================================================

def add_message(
        db: Session,
        conversation_id: int,
        role: str,
        content: str,
        sources: str | None = None
):
    """
    Ajouter un message utilisateur ou assistant
    """

    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        sources=sources
    )

    db.add(message)
    db.commit()
    db.refresh(message)

    return message



def get_messages(
        db: Session,
        conversation_id: int
):
    """
    Récupérer tous les messages
    d'une conversation
    """

    return (
        db.query(Message)
        .filter(
            Message.conversation_id == conversation_id
        )
        .order_by(Message.created_at.asc())
        .all()
    )



def update_message_sources(db: Session, message_id: int, sources: str | None):
    """Met à jour la colonne sources d'un message existant."""

    message = (
        db.query(Message)
        .filter(Message.id == message_id)
        .first()
    )

    if message:
        message.sources = sources
        db.commit()
        db.refresh(message)
        return message

    return None


def delete_messages(
        db: Session,
        conversation_id: int
):
    """
    Supprimer uniquement les messages
    d'une conversation
    """

    (
        db.query(Message)
        .filter(
            Message.conversation_id == conversation_id
        )
        .delete()
    )

    db.commit()