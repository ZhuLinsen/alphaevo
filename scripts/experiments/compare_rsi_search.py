"""Paired local search-coverage experiment on the bundled daily snapshot.

Run from the project root. JSON goes to stdout. This measures closed-trade
diversity under a fixed search budget. For research only. No investment advice.
"""

from __future__ import annotations

import argparse
import hashlib
import json

from alphaevo.cli.commands.arena import _load_arena_strategies
from alphaevo.cli.demo import load_showcase_snapshot
from alphaevo.core.config import AppConfig
from alphaevo.models.enums import RSILevel
from alphaevo.rsi import RSICharter, StockRSIEngine
from alphaevo.truth.ledger import compute_strategy_hash


def _compare(window: str) -> None:
    market, _ = load_showcase_snapshot()
    locked = window == "locked"
    sessions = sorted({d for df in market.values() for d in df.date})
    # Match the Arena search prefix on the aligned snapshot. The second
    # experiment changes both the search interval and the proposal sources.
    start = sessions[38] if locked else sessions[0]
    end = sessions[-1] if locked else sessions[int(0.7 * len(sessions)) - 1]
    frames = {
        symbol: df.loc[df.date.between(start, end)].reset_index(drop=True)
        for symbol, df in market.items()
    }
    fingerprints = {
        symbol: hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        for symbol, df in frames.items()
    }
    cfg = AppConfig()
    rounds = 2 if locked else 3
    results = []
    for index, strategy in enumerate(_load_arena_strategies(None, cfg)):
        seed = (71 if locked else 42) + index
        for enabled in (False, True):
            charter = RSICharter(
                name=f"compare_{window}",
                seed_strategy_id=strategy.meta.id,
                allowed_levels=[RSILevel.L1_STRATEGY]
                if locked
                else [RSILevel.L1_STRATEGY, RSILevel.L2_FACTOR],
                max_rounds=rounds,
                max_candidates_per_round=2,
                max_trials_budget=1 + 2 * rounds,
                locked_holdout_pct=0.2 if locked else 0,
                min_signals=20 if locked else 15,
                null_permutations=30,
                diversify_candidates=enabled,
            )
            # Keep the family ledger, scars and trial budget independent per arm.
            engine = StockRSIEngine(
                db_path=":memory:",
                backtest_config=cfg.backtest,
                enable_crossover=not locked,
            )
            run = engine.run(
                strategy.model_copy(deep=True),
                frames,
                charter=charter,
                seed=seed,
                persist_champion=False,
            )
            coverage = run.trade_sequences
            if (
                not run.kernel_intact
                or (run.holdout_evaluation is not None) != locked
                or coverage is None
                or coverage.unavailable
                or sum(coverage.model_dump().values()) != run.total_trials_recorded
                or run.total_trials_recorded != charter.max_trials_budget
            ):
                raise RuntimeError(f"Incomplete paired evidence for {strategy.meta.id}, {enabled=}")
            results.append(
                {
                    "strategy": strategy.meta.id,
                    "strategy_hash": compute_strategy_hash(strategy),
                    "seed": seed,
                    "charter": charter.model_dump(mode="json"),
                    "kernel_hash": run.kernel_hash_after,
                    "coverage": coverage.model_dump(),
                    "trials": run.total_trials_recorded,
                    "promotions": run.promotions,
                    "holdout_measured": run.holdout_evaluation is not None,
                    "candidates": [
                        d.model_dump(
                            mode="json",
                            include={
                                "candidate_strategy_id",
                                "round_num",
                                "signals",
                                "proposed_changes",
                                "same_trades_as",
                                "l0_outcome",
                            },
                        )
                        for d in run.deliberations
                        if d.candidate_strategy_id
                    ],
                }
            )
    print(
        json.dumps(
            {
                "window": window,
                "input_dates": [str(start), str(end)],
                "snapshot_sha256": fingerprints,
                "results": results,
                "disclaimer": "Local search diagnostics only. No investment advice.",
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", choices=("early", "locked"), default="locked")
    _compare(parser.parse_args().window)
