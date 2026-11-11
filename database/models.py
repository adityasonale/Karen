from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, JSON, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime
from .database import Base

class Reminder(Base):
    __tablename__ = "reminders"

    id = Column(Integer, primary_key=True, index=True)
    # user_id = Column(String, index=True)
    title = Column(String, nullable=False)
    description = Column(Text, nullable=True)
    due_at = Column(DateTime(timezone=True), nullable=False)
    is_done = Column(Boolean, default=False)
    is_deleted = Column(Boolean, default=False)  # soft delete
    celery_task_id = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), default=datetime.utcnow)
    updated_at = Column(DateTime(timezone=True), default=datetime.utcnow, onupdate=datetime.utcnow)

class Episode(Base):
    """One action step Karen ran (memory/episodic.py). Times are local, like the prompts show them."""
    __tablename__ = "episodes"

    id = Column(Integer, primary_key=True, index=True)
    ts = Column(DateTime, nullable=False, index=True)
    thread_id = Column(String, nullable=True)
    speaker_id = Column(String, nullable=True, index=True)
    agent = Column(String, nullable=False, index=True)      # the route that ran, e.g. "email"
    request = Column(Text, nullable=True)                   # the resolved task from the supervisor plan
    response = Column(Text, nullable=True)                  # the agent's reply
    outcome = Column(String, nullable=False)                # success | failed | cancelled

    tool_calls = relationship("EpisodeToolCall", back_populates="episode",
                              order_by="EpisodeToolCall.id", cascade="all, delete-orphan")


class EpisodeToolCall(Base):
    """One tool call made during an episode, recorded the same way for every tool."""
    __tablename__ = "episode_tool_calls"

    id = Column(Integer, primary_key=True, index=True)
    episode_id = Column(Integer, ForeignKey("episodes.id", ondelete="CASCADE"), nullable=False, index=True)
    tool_name = Column(String, nullable=False, index=True)
    args = Column(JSON, nullable=False, default=dict)
    result = Column(Text, nullable=True)                    # truncated
    status = Column(String, nullable=False)                 # ok | error | refused | declined

    episode = relationship("Episode", back_populates="tool_calls")
