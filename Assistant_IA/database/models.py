from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey
from sqlalchemy.sql import func

from database.postgres import Base


class UserProfile(Base):

    __tablename__ = "user_profiles"

    id = Column(
        Integer,
        primary_key=True
    )

    email = Column(
        String(255),
        unique=True,
        nullable=False
    )

    username = Column(
        String(255),
        nullable=False
    )

    password_hash = Column(
        String(255),
        nullable=False
    )

    role = Column(
        String(50),
        default="guest"
    )

    full_name = Column(
        String(255),
        default="SOTETEL User"
    )

    team = Column(
        String(255),
        default="Support"
    )

    created_at = Column(
        DateTime,
        server_default=func.now()
    )


class Conversation(Base):

    __tablename__ = "conversations"

    id = Column(
        Integer,
        primary_key=True
    )

    user_id = Column(
        Integer,
        ForeignKey(
            "user_profiles.id",
            ondelete="CASCADE"
        ),
        nullable=True
    )

    title = Column(
        String(255)
    )

    created_at = Column(
        DateTime,
        server_default=func.now()
    )



class Message(Base):

    __tablename__ = "messages"

    id = Column(
        Integer,
        primary_key=True
    )

    user_id = Column(
        Integer,
        ForeignKey(
            "user_profiles.id",
            ondelete="CASCADE"
        ),
        nullable=True
    )

    conversation_id = Column(
        Integer,
        ForeignKey(
            "conversations.id",
            ondelete="CASCADE"
        )
    )

    role = Column(
        String(20)
    )

    content = Column(
        Text
    )

    sources = Column(
        Text,
        nullable=True
    )

    created_at = Column(
        DateTime,
        server_default=func.now()
    )