from sqlalchemy import Column, Integer, String, Text, DateTime, Boolean, JSON, ForeignKey, Float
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

class Turn(Base):
    """
    One exchange, as it happened (memory/turns.py): the raw conversation log.
    Episodes are built from these later (memory/episodic.py). Times are local,
    like the prompts show them.
    """
    __tablename__ = "turns"

    id = Column(Integer, primary_key=True, index=True)
    ts = Column(DateTime, nullable=False, index=True)
    thread_id = Column(String, nullable=True)
    speaker_id = Column(String, nullable=True, index=True)
    route = Column(String, nullable=False)                  # conversation | complete (action) | reminder_scheduler
    query = Column(Text, nullable=True)                     # None when Karen acted on her own
    response = Column(Text, nullable=True)
    processed = Column(Boolean, nullable=False, default=False, index=True)   # read by the episode builder
    episode_id = Column(Integer, ForeignKey("episodes.id"), nullable=True, index=True)
    facts_processed = Column(Boolean, nullable=False, default=False, index=True)   # read by the fact extractor

    steps = relationship("TurnStep", back_populates="turn",
                         order_by="TurnStep.id", cascade="all, delete-orphan")


class TurnStep(Base):
    """One action step run during a turn (the loop records one per action turn)."""
    __tablename__ = "turn_steps"

    id = Column(Integer, primary_key=True, index=True)
    turn_id = Column(Integer, ForeignKey("turns.id", ondelete="CASCADE"), nullable=False, index=True)
    agent = Column(String, nullable=False, index=True)      # who ran it: "loop" (older rows: the agent, e.g. "email")
    task = Column(Text, nullable=True)                      # the request (older rows: the supervisor's planned task)
    response = Column(Text, nullable=True)                  # the agent's reply
    outcome = Column(String, nullable=False)                # success | failed | cancelled | no_action

    turn = relationship("Turn", back_populates="steps")
    tool_calls = relationship("StepToolCall", back_populates="step",
                              order_by="StepToolCall.id", cascade="all, delete-orphan")


class StepToolCall(Base):
    """One tool call made during a step, recorded the same way for every tool."""
    __tablename__ = "step_tool_calls"

    id = Column(Integer, primary_key=True, index=True)
    step_id = Column(Integer, ForeignKey("turn_steps.id", ondelete="CASCADE"), nullable=False, index=True)
    tool_name = Column(String, nullable=False, index=True)
    args = Column(JSON, nullable=False, default=dict)
    result = Column(Text, nullable=True)                    # truncated
    status = Column(String, nullable=False)                 # ok | error | refused | declined

    step = relationship("TurnStep", back_populates="tool_calls")


class Episode(Base):
    """
    One event, built from one or more turns by the episode builder
    (memory/episodic.py), in Observation -> Action -> Outcome form.
    """
    __tablename__ = "episodes"

    id = Column(Integer, primary_key=True, index=True)
    started_at = Column(DateTime, nullable=False, index=True)   # first turn's time
    ended_at = Column(DateTime, nullable=False)                 # last turn's time
    speaker_id = Column(String, nullable=True, index=True)
    observation = Column(Text, nullable=False)                  # what the user wanted, the situation
    action = Column(Text, nullable=False)                       # what Karen did, problems and retries included
    outcome = Column(Text, nullable=False)                      # how it ended
    status = Column(String, nullable=False)                     # success | failed | cancelled | partial | no_action
    context = Column(JSON, nullable=False, default=dict)        # {"agents", "tools", "people"}
    tags = Column(JSON, nullable=False, default=list)
    importance_score = Column(Float, nullable=False, default=0.5)
    parent_episode_id = Column(Integer, ForeignKey("episodes.id"), nullable=True)   # an earlier episode this continues
    embedding = Column(JSON, nullable=True)     # of observation + action + outcome, set by recall (memory/episodic.py: EpisodeLog)
    created_at = Column(DateTime, nullable=False, default=datetime.now)

    turns = relationship("Turn", order_by="Turn.id")


class Fact(Base):
    """
    Something true about the user or their world, said in conversation, kept
    by the fact extractor (memory/semantic.py). A fact that changes is never
    edited: the old row gets superseded_at and the new one points back to it.
    This table is the record; current facts' vectors are in Qdrant (karen_facts).
    """
    __tablename__ = "facts"

    id = Column(Integer, primary_key=True, index=True)
    text = Column(Text, nullable=False)                         # one self-contained sentence
    speaker_id = Column(String, nullable=True, index=True)      # who said it
    said_at = Column(DateTime, nullable=False)                  # time of the latest turn it came from
    source_turn_ids = Column(JSON, nullable=False, default=list)
    replaces_id = Column(Integer, ForeignKey("facts.id"), nullable=True)   # the fact this one updated
    superseded_at = Column(DateTime, nullable=True, index=True)  # set when updated or retracted; null = current
    created_at = Column(DateTime, nullable=False, default=datetime.now)
