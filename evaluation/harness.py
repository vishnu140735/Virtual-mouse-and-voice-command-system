"""M15: Evaluation Harness — Accuracy and Latency Logging.

Records per-intent latency (ms) and optional accuracy labels (for
ground-truth comparison during demo evaluation). Outputs structured
JSONL logs that can be loaded into pandas or Excel for the final report.

Log format (one JSON object per line):
  {
    "ts":          1234567890.123,   // Unix timestamp
    "intent_type": "left_click",
    "source":      "vision",
    "latency_ms":  18.4,
    "correct":     true,             // only present when labelled
    "notes":       ""
  }

Usage:
    harness = EvaluationHarness("logs/eval.jsonl")
    harness.record_latency("left_click", latency_ms=20.1, source="vision")
    harness.record_accuracy("left_click", correct=True)
    report = harness.summary()
    harness.close()
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Log entry
# ---------------------------------------------------------------------------

@dataclass
class LogEntry:
    ts: float
    intent_type: str
    source: str
    latency_ms: Optional[float] = None
    correct: Optional[bool] = None
    notes: str = ""


# ---------------------------------------------------------------------------
# Per-intent stats accumulator
# ---------------------------------------------------------------------------

@dataclass
class IntentStats:
    intent_type: str
    latency_samples: List[float] = field(default_factory=list)
    correct_count: int = 0
    total_labelled: int = 0
    total_events: int = 0

    # ---- latency ----
    @property
    def mean_latency_ms(self) -> Optional[float]:
        return statistics.mean(self.latency_samples) if self.latency_samples else None

    @property
    def p95_latency_ms(self) -> Optional[float]:
        if len(self.latency_samples) < 2:
            return self.latency_samples[0] if self.latency_samples else None
        s = sorted(self.latency_samples)
        idx = int(0.95 * len(s))
        return s[min(idx, len(s) - 1)]

    @property
    def max_latency_ms(self) -> Optional[float]:
        return max(self.latency_samples) if self.latency_samples else None

    # ---- accuracy ----
    @property
    def accuracy_pct(self) -> Optional[float]:
        if self.total_labelled == 0:
            return None
        return 100.0 * self.correct_count / self.total_labelled

    def to_dict(self) -> dict:
        return {
            "intent_type":    self.intent_type,
            "total_events":   self.total_events,
            "mean_latency_ms": round(self.mean_latency_ms, 2) if self.mean_latency_ms else None,
            "p95_latency_ms":  round(self.p95_latency_ms, 2) if self.p95_latency_ms else None,
            "max_latency_ms":  round(self.max_latency_ms, 2) if self.max_latency_ms else None,
            "accuracy_pct":    round(self.accuracy_pct, 1) if self.accuracy_pct is not None else None,
            "labelled_count":  self.total_labelled,
        }


# ---------------------------------------------------------------------------
# Evaluation Harness
# ---------------------------------------------------------------------------

class EvaluationHarness:
    """Thread-safe evaluation logger with real-time stats accumulation."""

    def __init__(self, log_path: str = "logs/eval.jsonl") -> None:
        self._log_path = Path(log_path)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self._log_path, "a", encoding="utf-8")
        self._stats: Dict[str, IntentStats] = defaultdict(
            lambda: IntentStats(intent_type="")
        )
        self._session_start = time.time()

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_latency(
        self,
        intent_type: str,
        latency_ms: float,
        source: str = "unknown",
        notes: str = "",
    ) -> None:
        """Log an observed end-to-end latency for a recognised intent."""
        entry = LogEntry(
            ts=time.time(),
            intent_type=intent_type,
            source=source,
            latency_ms=round(latency_ms, 3),
            notes=notes,
        )
        self._write(entry)
        stats = self._get_stats(intent_type)
        stats.latency_samples.append(latency_ms)
        stats.total_events += 1

    def record_accuracy(
        self,
        intent_type: str,
        correct: bool,
        source: str = "unknown",
        notes: str = "",
    ) -> None:
        """Log a ground-truth accuracy label for a recognised intent."""
        entry = LogEntry(
            ts=time.time(),
            intent_type=intent_type,
            source=source,
            correct=correct,
            notes=notes,
        )
        self._write(entry)
        stats = self._get_stats(intent_type)
        stats.total_labelled += 1
        if correct:
            stats.correct_count += 1

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """Return a structured summary dict for all recorded intents."""
        per_intent = {k: v.to_dict() for k, v in self._stats.items()}

        all_latencies = [
            lat
            for s in self._stats.values()
            for lat in s.latency_samples
        ]
        total_correct = sum(s.correct_count for s in self._stats.values())
        total_labelled = sum(s.total_labelled for s in self._stats.values())

        return {
            "session_duration_sec": round(time.time() - self._session_start, 1),
            "total_events": sum(s.total_events for s in self._stats.values()),
            "overall_mean_latency_ms": (
                round(statistics.mean(all_latencies), 2) if all_latencies else None
            ),
            "overall_p95_latency_ms": (
                round(sorted(all_latencies)[int(0.95 * len(all_latencies))], 2)
                if len(all_latencies) >= 2 else None
            ),
            "overall_accuracy_pct": (
                round(100.0 * total_correct / total_labelled, 1) if total_labelled > 0 else None
            ),
            "per_intent": per_intent,
        }

    def print_report(self) -> None:
        """Log a human-readable evaluation report."""
        s = self.summary()
        lines = [
            "",
            "=" * 60,
            "  EVALUATION REPORT",
            "=" * 60,
            f"  Session duration : {s['session_duration_sec']} s",
            f"  Total events     : {s['total_events']}",
            f"  Mean latency     : {s['overall_mean_latency_ms']} ms",
            f"  P95 latency      : {s['overall_p95_latency_ms']} ms",
            f"  Overall accuracy : {s['overall_accuracy_pct']} %",
            "-" * 60,
            f"  {'Intent':<22} {'Events':>6} {'Mean ms':>8} {'P95 ms':>8} {'Acc%':>7}",
            "-" * 60,
        ]
        for itype, d in sorted(s["per_intent"].items()):
            lines.append(
                f"  {itype:<22} {d['total_events']:>6} "
                f"{(str(d['mean_latency_ms']) if d['mean_latency_ms'] else '-'):>8} "
                f"{(str(d['p95_latency_ms'])  if d['p95_latency_ms']  else '-'):>8} "
                f"{(str(d['accuracy_pct']) + '%' if d['accuracy_pct'] is not None else '-'):>7}"
            )
        lines.append("=" * 60)
        logger.info("\n".join(lines))

    def export_csv(self, csv_path: Optional[str] = None) -> Path:
        """Export the per-intent summary as a CSV file."""
        import csv
        out_path = Path(csv_path) if csv_path else self._log_path.with_suffix(".csv")
        s = self.summary()
        rows = list(s["per_intent"].values())
        if not rows:
            return out_path
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return out_path

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _get_stats(self, intent_type: str) -> IntentStats:
        if intent_type not in self._stats:
            self._stats[intent_type] = IntentStats(intent_type=intent_type)
        return self._stats[intent_type]

    def _write(self, entry: LogEntry) -> None:
        line = json.dumps({k: v for k, v in asdict(entry).items() if v is not None or k in ("correct",)})
        self._file.write(line + "\n")
        self._file.flush()

    def close(self) -> None:
        """Flush and close the log file."""
        if self._file and not self._file.closed:
            self._file.flush()
            self._file.close()

    def __enter__(self) -> "EvaluationHarness":
        return self

    def __exit__(self, *_) -> None:
        self.close()
