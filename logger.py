# TrajectoryLogger (Завдання 3)
import json
import time
from datetime import datetime, timezone


class TrajectoryLogger:
    """Зберігає кожен крок виконання вузлів графа у JSON-файл."""

    def __init__(self):
        self.steps = []
        self.start_time = time.monotonic()

    def log_step(
        self,
        step_number: int,
        node_name: str,
        input_data: str,
        output_data: str,
        tool_calls: list | None = None,
        duration_ms: int = 0,
    ):
        self.steps.append({
            "step_number": step_number,
            "node_name": node_name,
            "input": str(input_data)[:500],
            "output": str(output_data)[:500],
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "duration_ms": duration_ms,
        })

    def save(self, filepath: str = "trajectory.json"):
        data = {
            "total_steps": len(self.steps),
            "total_time_ms": int((time.monotonic() - self.start_time) * 1000),
            "trajectory": self.steps,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Траєкторію збережено у '{filepath}' (кроків: {len(self.steps)})")