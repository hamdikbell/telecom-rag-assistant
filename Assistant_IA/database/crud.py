from sqlalchemy.orm import Session
from database.models import Conversation, Message, UserProfile


# ============================================================
# USER PROFILES
# ============================================================

def create_user_profile(
        db: Session,
        email: str,
        username: str,
        password_hash: str,
        role: str = "guest",
        full_name: str = "SOTETEL User",
        team: str = "Support"
):
    """
    Créer un compte utilisateur dans la table user_profiles.
    """

    user = UserProfile(
        email=email,
        username=username,
        password_hash=password_hash,
        role=role,
        full_name=full_name,
        team=team
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return user


def get_user_profile_by_email(db: Session, email: str):
   

    return (
        db.query(UserProfile)
        .filter(UserProfile.email == email)
        .first()
    )


def authenticate_user(db: Session, email: str, password_hash: str):
   

    user = get_user_profile_by_email(db, email)

    if user and user.password_hash == password_hash:
        return user

    return None


# ============================================================
# CONVERSATIONS
# ============================================================

def create_conversation(
        db: Session,
        title="Nouvelle conversation",
        user_id: int | None = None,
        **_: object
):
    

    conversation = Conversation(
        title=title,
        user_id=user_id
    )

    db.add(conversation)
    db.commit()
    db.refresh(conversation)

    return conversation



def get_all_conversations(db: Session, user_id: int | None = None, **_: object):
   

    query = db.query(Conversation)

    if user_id is not None:
        query = query.filter(Conversation.user_id == user_id)

    return (
        query.order_by(Conversation.created_at.desc())
        .all()
    )



def get_conversation(db: Session, conversation_id: int, user_id: int | None = None, **_: object):
   

    query = db.query(Conversation).filter(Conversation.id == conversation_id)

    if user_id is not None:
        query = query.filter(Conversation.user_id == user_id)

    return query.first()



def delete_conversation(
        db: Session,
        conversation_id: int,
        user_id: int | None = None,
        **_: object
):
    

    query = db.query(Conversation).filter(Conversation.id == conversation_id)

    if user_id is not None:
        query = query.filter(Conversation.user_id == user_id)

    conversation = query.first()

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
        sources: str | None = None,
        user_id: int | None = None,
        **_: object
):
   

    message = Message(
        conversation_id=conversation_id,
        role=role,
        content=content,
        sources=sources,
        user_id=user_id
    )

    db.add(message)
    db.commit()
    db.refresh(message)

    return message



def get_messages(
        db: Session,
        conversation_id: int,
        user_id: int | None = None,
        **_: object
):
    

    query = db.query(Message).filter(Message.conversation_id == conversation_id)

    if user_id is not None:
        query = query.filter(Message.user_id == user_id)

    return (
        query.order_by(Message.created_at.asc())
        .all()
    )



def update_message_sources(db: Session, message_id: int, sources: str | None):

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
   

    (
        db.query(Message)
        .filter(
            Message.conversation_id == conversation_id
        )
        .delete()
    )

    db.commit()