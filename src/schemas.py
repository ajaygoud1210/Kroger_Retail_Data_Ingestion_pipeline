from datetime import date
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator


def _parse_number(value):
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.replace("$", "").replace(",", "").strip()
        if not cleaned:
            return None
        return float(cleaned)
    return value


class LineItem(BaseModel):
    """One purchased item row on a receipt or invoice."""

    description: str = Field(description="Name of the item or service")
    quantity: float = Field(default=1.0, description="Number of units purchased")
    unit_price: float = Field(description="Price per single unit")
    line_total: float = Field(description="Total price for this line")

    @field_validator("quantity", "unit_price", "line_total", mode="before")
    @classmethod
    def clean_and_check_numbers(cls, value, info):
        parsed = _parse_number(value)
        if parsed is None:
            raise ValueError(f"{info.field_name} cannot be null")
        num = float(parsed)
        if info.field_name == "quantity" and num <= 0:
            raise ValueError("quantity must be greater than 0")
        if num < 0:
            raise ValueError(f"{info.field_name} cannot be negative")
        return num


class ExtractedInvoice(BaseModel):
    """Structured output contract for an invoice or receipt."""

    vendor_name: str = Field(description="Store or company name")
    invoice_number: Optional[str] = Field(default=None, description="Receipt or invoice ID")
    invoice_date: Optional[date] = Field(default=None, description="Date in YYYY-MM-DD format")
    currency: str = Field(default="USD", description="3-letter currency code like USD")

    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: Optional[float] = Field(default=None)
    tax_amount: float = Field(default=0.0)
    total_amount: float = Field()

    @field_validator("subtotal", "tax_amount", "total_amount", mode="before")
    @classmethod
    def clean_money_fields(cls, value, info):
        parsed = _parse_number(value)
        if parsed is None:
            if info.field_name == "tax_amount":
                return 0.0
            if info.field_name == "total_amount":
                raise ValueError("total_amount cannot be null")
            return None
        num = float(parsed)
        if num < 0:
            raise ValueError(f"{info.field_name} cannot be negative")
        return num

    @model_validator(mode="after")
    def verify_totals_match(self) -> "ExtractedInvoice":
        """Deterministic math check: subtotal + tax must match total within 2 cents."""
        if self.subtotal is not None:
            expected_total = round(self.subtotal + self.tax_amount, 2)
            if abs(expected_total - self.total_amount) > 0.02:
                raise ValueError(
                    f"Math mismatch: subtotal ({self.subtotal}) + tax ({self.tax_amount}) "
                    f"= {expected_total}, but total_amount is {self.total_amount}"
                )
        return self