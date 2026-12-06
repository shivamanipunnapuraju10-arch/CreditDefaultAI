from sqlalchemy import (
    Column,
    Integer,
    String,
    Numeric,
    SmallInteger,
    DateTime,
    ForeignKey,
    func
)
from sqlalchemy.orm import relationship

from backend.database import Base


# Customer table
class Customer(Base):

    __tablename__ = "customers"

    customer_id = Column(
        Integer,
        primary_key=True,
        index=True,
        autoincrement=True
    )

    customer_name = Column(String(100), nullable=False)

    email = Column(String(100), nullable=True)

    created_at = Column(
        DateTime,
        server_default=func.current_timestamp()
    )

    predictions = relationship(
        "PredictionResult",
        back_populates="customer"
    )


# Prediction Results table
class PredictionResult(Base):

    __tablename__ = "prediction_results"

    prediction_id = Column(
        Integer,
        primary_key=True,
        index=True,
        autoincrement=True
    )

    customer_id = Column(
        Integer,
        ForeignKey("customers.customer_id"),
        nullable=False
    )

    default_probability = Column(Numeric(5, 2), nullable=False)

    prediction = Column(SmallInteger, nullable=False)

    result = Column(String(50), nullable=False)

    threshold = Column(Numeric(4, 2), nullable=False)

    model_name = Column(String(100), nullable=True)

    predicted_at = Column(
        DateTime,
        server_default=func.current_timestamp()
    )

    customer = relationship(
        "Customer",
        back_populates="predictions"
    )