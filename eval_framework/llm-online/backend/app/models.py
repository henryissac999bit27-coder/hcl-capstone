from sqlalchemy.sql import func

from .database import Base
from sqlalchemy import Boolean, Column, Integer, String, Text, Float, DateTime, func

class RequestLog(Base):
    __tablename__ = "request_logs"

    id = Column(Integer, primary_key=True, index=True)

    # Chatbot identification
    chatbot_name = Column(String, nullable=False)

    # Request and response
    question = Column(Text, nullable=False)
    history = Column(Text, nullable=True)
    answer = Column(Text, nullable=True)

    # Retrieved information and execution details
    contexts = Column(Text, nullable=True)
    route = Column(String, nullable=True)
    trace = Column(Text, nullable=True)

    # Performance
    latency_s = Column(Float, nullable=True)
    model_latency_s = Column(Float, nullable=True)
    end_to_end_latency_s = Column(Float, nullable=True)

    # Token usage
    input_tokens = Column(Integer, nullable=True)
    output_tokens = Column(Integer, nullable=True)

    # User feedback
    feedback_rating = Column(String, nullable=True)
    feedback_comment = Column(Text, nullable=True)

    # LLM judge scores (nullable until evaluated)
    groundedness = Column(Float, nullable=True)
    relevance = Column(Float, nullable=True)
    context_relevance = Column(Float, nullable=True)
    hallucination_risk = Column(Float, nullable=True)

    # Request status
    status = Column(String, default="success")
    error_message = Column(Text, nullable=True)

    # Timestamp
    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )
        # Safety and retrieval tracking
    suspicious_input = Column(Boolean, default=False, nullable=False)
    refused = Column(Boolean, default=False, nullable=False)
    empty_retrieval = Column(Boolean, default=False, nullable=False)
    not_found = Column(Boolean, default=False, nullable=False)
    personal_data_detected = Column(Boolean, default=False, nullable=False)

    # Set for rows imported from a chatbot team's own feedback export (e.g. "henry:123")
    external_id = Column(String, nullable=True, index=True)

    # Human review (persisted from the Review requests page)
    review_status = Column(String, nullable=True)
    review_note = Column(Text, nullable=True)
