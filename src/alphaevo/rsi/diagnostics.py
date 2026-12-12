"""Pure structural condition pass-rate diagnostics for failure-driven Stock RSI evolution."""

from __future__ import annotations

import math
from collections import Counter
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from alphaevo.backtest.condition import ConditionEvaluator
from alphaevo.backtest.indicators import IndicatorRegistry
from alphaevo.models.strategy import Strategy, StrategyCondition, TunableParam

if TYPE_CHECKING:
    import pandas as pd  # type: ignore[import-untyped]

ConditionGroupName = Literal["triggers", "conditions", "guards", "filters"]


class ThresholdRelaxation(BaseModel):
    """Smallest in-range step from the current threshold that admits another bar."""

    target: str
    to_value: float = Field(allow_inf_nan=False)
    additional_bars: int = Field(ge=1)


class ConditionPassRate(BaseModel):
    """Per-condition structural bar pass rate across sampled market data (zero return peeking)."""

    group: ConditionGroupName
    indicator: str
    op: str
    value: Any
    passed_bars: int = 0
    total_bars: int = 0
    pass_rate: float = 0.0
    sole_blocker_bars: int = Field(
        default=0, ge=0, description="Bars rejected by this required condition alone."
    )
    matching_tunable_targets: list[str] = Field(default_factory=list)
    relaxation: ThresholdRelaxation | None = None


class StrategyBottleneckReport(BaseModel):
    """Structural signal-flow X-Ray identifying which conditions block strategy entry."""

    strategy_id: str
    entry_logic: str
    total_evaluated_bars: int = 0
    trigger_group_pass_rate: float = 0.0
    guard_group_pass_rate: float = 0.0
    combined_pass_rate: float = 0.0
    combined_pass_bars: int = Field(default=0, ge=0)
    conditions: list[ConditionPassRate] = Field(default_factory=list)
    tightest_bottleneck: ConditionPassRate | None = None
    diagnosis_summary: str = ""


def _matching_tunables(strategy: Strategy, group: ConditionGroupName, indicator: str) -> list[str]:
    prefix = f"entry.{group}[indicator={indicator}]"
    fallback_tok = f"indicator={indicator}]"
    exact = [p.target for p in strategy.params.tunable if p.target.startswith(prefix)]
    if exact:
        return exact
    return [p.target for p in strategy.params.tunable if fallback_tok in p.target]


def _relaxed_value(cond: StrategyCondition, param: TunableParam, actual: Any) -> float | None:
    """Solve one failed inequality on the DSL step grid without scanning the whole range."""
    if cond.op not in {"<", "<=", ">", ">="} or type(cond.value) not in (float, int):
        return None
    try:
        value = float(actual)
        current = float(cond.value)
    except (TypeError, ValueError, OverflowError):
        return None
    lo, hi = param.range
    if not all(math.isfinite(v) for v in (value, current, param.step, lo, hi)):
        return None
    if not lo <= current <= hi or param.step <= 0:
        return None
    # Strict comparisons require one more step when the observation lies on the grid.
    start = Decimal(str(current))
    step = Decimal(str(param.step))
    distance = abs(Decimal(str(value)) - start) / step
    count = (
        distance.to_integral_value(rounding=ROUND_CEILING)
        if "=" in cond.op
        else distance.to_integral_value(rounding=ROUND_FLOOR) + 1
    )
    delta = count * step
    candidate = float(start + delta if cond.op.startswith("<") else start - delta)
    if candidate == current or not lo <= candidate <= hi:
        return None
    if candidate == value and "=" not in cond.op:
        return None
    return candidate


def analyze_entry_bottlenecks(
    strategy: Strategy,
    market_data: dict[str, pd.DataFrame],
) -> StrategyBottleneckReport:
    """Measure per-condition boolean pass rates without peeking at future returns or TrialLedger."""
    entry = strategy.entry
    grouped_conds: list[tuple[ConditionGroupName, StrategyCondition]] = [
        ("triggers", c) for c in entry.triggers
    ]
    if not entry.triggers:
        grouped_conds.extend(("conditions", c) for c in entry.conditions)
    grouped_conds.extend(("guards", c) for c in entry.guards)
    grouped_conds.extend(("filters", c) for c in entry.filters)

    if not grouped_conds or not market_data:
        return StrategyBottleneckReport(
            strategy_id=strategy.meta.id,
            entry_logic=entry.logic,
            diagnosis_summary="No entry conditions or market bars to diagnose.",
        )

    all_inds = list(dict.fromkeys(c.indicator for _, c in grouped_conds))
    registered_inds = [name for name in all_inds if IndicatorRegistry.is_registered(name)]

    cond_evaluator = ConditionEvaluator()
    pass_counts = [0] * len(grouped_conds)
    sole_blocks = [0] * len(grouped_conds)
    # Repeated names in one group cannot be addressed unambiguously by indicator.
    occurrences = Counter((group, c.indicator) for group, c in grouped_conds)
    params = {p.target: p for p in strategy.params.tunable}
    knobs = {
        i: params[target]
        for i, (group, c) in enumerate(grouped_conds)
        if occurrences[group, c.indicator] == 1
        and (target := f"entry.{group}[indicator={c.indicator}].value") in params
    }
    nearest: dict[int, ThresholdRelaxation] = {}
    total_bars = 0
    trigger_pass_bars = 0
    guard_pass_bars = 0
    combined_pass_bars = 0

    trigger_count = len(entry.triggers or entry.conditions)
    # Multiple OR triggers can only fail as a group. Attribute an individual
    # failure only to a required condition, with every other requirement met.
    any_trigger = entry.logic == "or" and trigger_count > 1
    required_from = trigger_count if any_trigger else 0

    for df in market_data.values():
        if df is None or df.empty:
            continue
        n_bars = len(df)
        try:
            precomp = IndicatorRegistry.precompute(registered_inds, df) if registered_inds else {}
        except Exception:
            precomp = {}

        # If a provider only supports scalar evaluation, do not recompute it or
        # publish partial estimates across a subset of symbols.
        for pos in list(knobs):
            if grouped_conds[pos][1].indicator not in precomp:
                knobs.pop(pos)
                nearest.pop(pos, None)

        total_bars += n_bars
        for idx in range(n_bars):
            # Reuse each boolean for both grouped and per-condition diagnostics.
            passed = [
                cond_evaluator.evaluate_condition(cond, df, idx, precomputed=precomp)
                for _, cond in grouped_conds
            ]
            for c_pos, ok in enumerate(passed):
                if ok:
                    pass_counts[c_pos] += 1
            triggers = passed[:trigger_count]
            guards = passed[trigger_count:]
            trig_ok = any(triggers) if any_trigger else all(triggers)
            guard_ok = all(guards)
            required = guards if any_trigger else passed
            if trig_ok:
                trigger_pass_bars += 1
            if guard_ok:
                guard_pass_bars += 1
            if trig_ok and guard_ok:
                combined_pass_bars += 1
                continue
            elif (not any_trigger or trig_ok) and required.count(False) == 1:
                blocked = passed.index(False, required_from)
                sole_blocks[blocked] += 1
                eligible: tuple[int, ...] | range = (blocked,)
            elif any_trigger and guard_ok and not trig_ok:
                # Each failing OR trigger can independently admit this bar.
                eligible = range(trigger_count)
            else:
                continue
            for pos in eligible:
                param = knobs.get(pos)
                if param is None:
                    continue
                cond = grouped_conds[pos][1]
                relaxed = _relaxed_value(cond, param, precomp[cond.indicator][idx])
                if relaxed is None:
                    continue
                best = nearest.get(pos)
                if best is None or (
                    relaxed < best.to_value if cond.op.startswith("<") else relaxed > best.to_value
                ):
                    nearest[pos] = ThresholdRelaxation(
                        target=param.target, to_value=relaxed, additional_bars=1
                    )
                elif relaxed == best.to_value:
                    best.additional_bars += 1

    cond_reports: list[ConditionPassRate] = []
    for c_pos, (grp, cond) in enumerate(grouped_conds):
        passed_bars = pass_counts[c_pos]
        rate = round(passed_bars / total_bars, 6) if total_bars > 0 else 0.0
        cond_reports.append(
            ConditionPassRate(
                group=grp,
                indicator=cond.indicator,
                op=cond.op,
                value=cond.value,
                passed_bars=passed_bars,
                total_bars=total_bars,
                pass_rate=rate,
                sole_blocker_bars=sole_blocks[c_pos],
                relaxation=nearest.get(c_pos),
                matching_tunable_targets=_matching_tunables(strategy, grp, cond.indicator),
            )
        )

    tightest: ConditionPassRate | None = None
    if cond_reports:
        restrictive_guards = [
            c for c in cond_reports if c.group in {"guards", "filters"} and c.pass_rate < 0.25
        ]
        if entry.logic == "or" and restrictive_guards and not any(sole_blocks):
            tightest = min(restrictive_guards, key=lambda c: (c.pass_rate, c.indicator))
        else:
            tightest = min(
                cond_reports,
                key=lambda c: (
                    -c.sole_blocker_bars,
                    c.pass_rate,
                    0 if c.group in {"guards", "filters"} else 1,
                    c.indicator,
                ),
            )

    trig_rate = round(trigger_pass_bars / total_bars, 6) if total_bars > 0 else 0.0
    guard_rate = round(guard_pass_bars / total_bars, 6) if total_bars > 0 else 0.0
    comb_rate = round(combined_pass_bars / total_bars, 6) if total_bars > 0 else 0.0

    if tightest is not None:
        summary = (
            f"Combined entry pass rate={comb_rate:.2%} across {total_bars} bars "
            f"(triggers={trig_rate:.2%}, guards/filters={guard_rate:.2%}). "
            f"Tightest bottleneck: {tightest.group}.{tightest.indicator} "
            f"{tightest.op} {tightest.value} ({tightest.pass_rate:.2%} pass, "
            f"{tightest.sole_blocker_bars} bars blocked by this condition alone)."
        )
    else:
        summary = f"Combined entry pass rate={comb_rate:.2%} across {total_bars} bars."

    return StrategyBottleneckReport(
        strategy_id=strategy.meta.id,
        entry_logic=entry.logic,
        total_evaluated_bars=total_bars,
        trigger_group_pass_rate=trig_rate,
        guard_group_pass_rate=guard_rate,
        combined_pass_rate=comb_rate,
        combined_pass_bars=combined_pass_bars,
        conditions=cond_reports,
        tightest_bottleneck=tightest,
        diagnosis_summary=summary,
    )


__all__ = [
    "ConditionGroupName",
    "ConditionPassRate",
    "StrategyBottleneckReport",
    "ThresholdRelaxation",
    "analyze_entry_bottlenecks",
]
