"""Run-local evidence about repeated executions. Never a substitute for L0 evaluation."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from alphaevo.models.execution import BacktestResult, TradeSignal

if TYPE_CHECKING:
    from alphaevo.truth.kernel import KernelEvaluationOutcome


class TradeSequenceSummary(BaseModel):
    """Search-window evaluations, including the seed. Empty sequences are counted separately."""

    distinct_nonempty: int = Field(default=0, ge=0)
    repeated_nonempty: int = Field(default=0, ge=0)
    empty: int = Field(default=0, ge=0)
    unavailable: int = Field(default=0, ge=0)


class ProposalFeedback(BaseModel):
    """Evidence from a single parent on the current search slice only."""

    min_signals: int = Field(ge=1)
    unchanged_targets: tuple[str, ...] = ()


def _execution_key(signal: TradeSignal) -> bytes:
    # Entry indicators, DSL identity and trial-specific statistics are not fills.
    # Include exact intraday clocks when available, even if dates coincide.
    return json.dumps(
        (
            signal.symbol,
            signal.direction.value,
            signal.signal_date.isoformat(),
            getattr(signal, "_entry_exec_utc_ns", None),
            getattr(signal, "_entry_bar_timestamp", None),
            signal.entry_price,
            signal.exit_date.isoformat() if signal.exit_date else None,
            getattr(signal, "_exit_exec_utc_ns", None),
            getattr(signal, "_exit_bar_timestamp", None),
            signal.exit_price,
            signal.exit_reason.value if signal.exit_reason else None,
            signal.return_pct,
            signal.holding_days,
        ),
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


class _TradeHistory:
    """Keep per-run digests scoped to the current basket and search window."""

    def __init__(self) -> None:
        self.summary = TradeSequenceSummary()
        self._first: dict[bytes, str] = {}
        self._by_strategy: dict[str, bytes] = {}
        self._unchanged: dict[str, set[str]] = {}

    def feedback(self, parent_id: str, min_signals: int) -> ProposalFeedback:
        return ProposalFeedback(
            min_signals=min_signals,
            unchanged_targets=tuple(sorted(self._unchanged.get(parent_id, ()))),
        )

    def observe(
        self,
        strategy_id: str,
        outcome: KernelEvaluationOutcome,
        *,
        parent_id: str | None = None,
        single_target: str | None = None,
    ) -> str | None:
        """Return the earliest matching strategy, never infer equivalence from counts."""
        result = getattr(outcome, "backtest_result", None)
        if not isinstance(result, BacktestResult):
            self.summary.unavailable += 1
            return None
        closed = [s for s in result.signals if s.exit_price is not None]
        if len(closed) != outcome.evaluation.overall.signal_count:
            self.summary.unavailable += 1
            return None
        if not closed:
            self.summary.empty += 1
            return None
        try:
            # A permutation of symbols is not a new execution. Retain multiplicity.
            digest = hashlib.sha256()
            for key in sorted(_execution_key(s) for s in closed):
                digest.update(key)
                digest.update(b"\n")
        except (ValueError, TypeError, OverflowError):
            self.summary.unavailable += 1
            return None
        signature = digest.digest()
        first_id = self._first.get(signature)
        if first_id is None:
            self._first[signature] = strategy_id
            self.summary.distinct_nonempty += 1
        else:
            self.summary.repeated_nonempty += 1
        if parent_id and single_target and self._by_strategy.get(parent_id) == signature:
            self._unchanged.setdefault(parent_id, set()).add(single_target)
        self._by_strategy[strategy_id] = signature
        return first_id
