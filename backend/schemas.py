from pydantic import BaseModel, Field


class PredictionInput(BaseModel):

    # Customer details
    customer_name: str = "Guest"
    email: str | None = None

    # Selected 10 credit risk features
    PAY_0: float = Field(..., description="Repayment status in September")
    PAY_2: float
    LIMIT_BAL: float
    PAY_4: float
    PAY_AMT1: float
    BILL_AMT1: float
    PAY_AMT2: float
    PAY_3: float
    BILL_AMT2: float
    PAY_AMT3: float