"""Structured logging and local JSONL (+ optional W&B) experiment tracking."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from rich.logging import RichHandler


def get_logger(name: str = "vicaption", level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a Rich-formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = RichHandler(rich_tracebacks=True, show_path=False)
        handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


class ExperimentTracker:
    """Unified metric tracker writing UTF-8 JSONL locally and optionally to W&B."""

    def __init__(
        self,
        output_dir: str | Path,
        run_name: str = "vicaption_run",
        wandb_mode: str = "disabled",
        config: dict[str, Any] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics_history.jsonl"
        self._wandb_run = None

        if wandb_mode in {"online", "offline"}:
            try:
                import wandb  # type: ignore[import-not-found]

                self._wandb_run = wandb.init(
                    project="vicaption-pro",
                    name=run_name,
                    mode=wandb_mode,
                    config=config or {},
                )
            except Exception:
                self._wandb_run = None

    def log(self, metrics: dict[str, Any], step: int) -> None:
        record = {"step": step, **metrics}
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self._wandb_run is not None:
            try:
                self._wandb_run.log(metrics, step=step)
            except Exception:
                pass

    def close(self) -> None:
        if self._wandb_run is not None:
            try:
                self._wandb_run.finish()
            except Exception:
                pass
            self._wandb_run = None
