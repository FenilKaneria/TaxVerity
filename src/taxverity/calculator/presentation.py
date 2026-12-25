"""One public view of a calculation, shared by chat, history and the audit panel."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

from taxverity.calculator.materiality import OTHER_INCOME_FIELDS
from taxverity.calculator.scope import Computation
from taxverity.calculator.slabs import LineItem
from taxverity.facts import FactField


class ComputationSummary(TypedDict):
    tax_year: str
    tax_before_payments: str
    tax_paid: str | None
    balance_due: str | None
    refund: str | None
    limitations: str
    trace: str


def _line(line: LineItem, label: str | None = None) -> str:
    rate = (
        f" ({line.rate_percent}% of {line.basis})"
        if line.rate_percent is not None
        else ""
    )
    return f"- {label or line.label}: {line.amount}{rate} [{line.provenance.citation}]"


def summarize(
    computation: Computation, assumed_nil: Sequence[FactField] = ()
) -> ComputationSummary:
    """Amounts are decimal strings. A missing payment is different from zero."""
    under = computation.comparison.under_202_1
    settlement = computation.settlement
    limits = []
    if computation.not_computed:
        limits.append("This estimate excludes surcharge and health and education cess.")
    if settlement is None:
        limits.append("I don’t have all your tax payments.")
    assumptions = []
    if any(field in OTHER_INCOME_FIELDS for field in assumed_nil):
        assumptions.append("your salary is your only income")
    if FactField.DEDUCTION_OTHER in assumed_nil:
        assumptions.append("you claim no other deduction")
    if assumptions:
        limits.append("This estimate assumes " + " and ".join(assumptions) + ".")
    if limits:
        limits.append("I can’t confirm a final balance or refund.")

    rows = ["New regime"]
    for line in under.lines():
        rows.append(
            _line(line, "Tax before payments" if line is under.payable else None)
        )
    rows.extend(_line(line) for line in under.not_allowed)
    due = refund = paid = None
    if settlement is not None:
        paid = str(settlement.prepaid)
        for payment in (settlement.tax_deducted_at_source, settlement.advance_tax):
            if payment is not None:
                rows.append(_line(payment))
        # Never put a provisional settlement in the trace, even below the fold.
        if not limits:
            if settlement.balance_payable is not None:
                due = str(settlement.balance_payable.amount)
            elif settlement.refund_due is not None:
                refund = str(settlement.refund_due.amount)
    return ComputationSummary(
        tax_year=computation.comparison.tax_year,
        tax_before_payments=str(under.payable.amount),
        tax_paid=paid,
        balance_due=due,
        refund=refund,
        limitations=" ".join(limits),
        trace="\n".join(rows),
    )


def calculation_lines(summary: ComputationSummary) -> list[str]:
    """Only these calculator-written lines may carry a computation badge."""
    kind = "estimate" if summary["limitations"] else "calculation"
    lines = [
        f"New regime {kind} for {summary['tax_year']}. "
        f"Tax before payments is ₹{summary['tax_before_payments']}."
    ]
    for key, label in (
        ("tax_paid", "Tax already paid"),
        ("balance_due", "Balance due"),
        ("refund", "Refund"),
    ):
        if summary[key] is not None:
            lines.append(f"{label} is ₹{summary[key]}.")
    if summary["limitations"]:
        lines.append(summary["limitations"])
    return [f"{line} [calc]" for line in lines]


def render_computation(computation: Computation) -> str:
    summary = summarize(computation)
    return "\n".join([*calculation_lines(summary), summary["trace"]])
