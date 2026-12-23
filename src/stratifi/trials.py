"""A permanent record of every strategy variant that was tried.

Trying many variants and reporting only the best makes luck look like skill. To
correct for that we must know how many were tried, including the failures.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_LOG = Path("trials") / "trials.jsonl"


class TrialLog:
    """One JSON object per line, only ever added to."""

    def __init__(self, path: Path = DEFAULT_LOG):
        self.path = Path(path)

    def add(self, *, config: dict, status: str, **result) -> None:
        """Append one run. ``config`` says exactly which variant it was."""
        record = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": status,
            "config": config,
            **result,
        }
        line = json.dumps(record, sort_keys=True, allow_nan=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(line + "\n")

    def records(self) -> list[dict]:
        """Return all runs, oldest first."""
        if not self.path.exists():
            return []
        records = []
        for number, line in enumerate(self.path.read_text("utf-8").splitlines(), 1):
            try:
                records.append(json.loads(line))
            except ValueError:
                # Skipping it would silently undercount the trials.
                raise ValueError(f"{self.path}, line {number} is damaged.") from None
        return records

    def variants(self, source: str) -> list[dict]:
        """Return the latest completed run of each different variant.

        Running the same variant twice is one attempt, not two. Synthetic and
        real data are counted separately through ``source``.
        """
        latest = {}
        for record in self.records():
            if record["status"] == "completed" and record["config"]["source"] == source:
                latest[json.dumps(record["config"], sort_keys=True)] = record
        return list(latest.values())
