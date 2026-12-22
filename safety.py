# max_steps, timeout, LoopDetector 
import hashlib
import time


class LoopDetector:
    """Детекція зациклення: зупиняє агента, якщо однаковий виклик повторюється 3+ рази поспіль."""

    def __init__(self, max_repeats: int = 3):
        self.max_repeats = max_repeats
        self.recent_calls: list[str] = []

    def check(self, tool_name: str, args: dict) -> bool:
        """Повертає True, якщо виявлено зациклення."""
        call_signature = f"{tool_name}:{sorted(args.items())}"
        call_hash = hashlib.md5(call_signature.encode("utf-8")).hexdigest()
        self.recent_calls.append(call_hash)

        if len(self.recent_calls) >= self.max_repeats:
            last_n = self.recent_calls[-self.max_repeats:]
            if len(set(last_n)) == 1:
                return True
        return False


def check_execution_limits(
    current_step: int,
    max_steps: int,
    start_time: float,
    timeout_seconds: float,
) -> str | None:
    """Перевіряє max_steps та timeout. Повертає текст помилки або None, якщо все добре."""
    if current_step >= max_steps:
        return (
            f"Досягнуто ліміт кроків ({max_steps}). "
            f"Часткова відповідь: виконано {current_step} кроків, зупинено захистом."
        )

    elapsed = time.monotonic() - start_time
    if elapsed >= timeout_seconds:
        return (
            f"Перевищено тайм-аут виконання ({timeout_seconds} сек). "
            f"Часткова відповідь: витрачено {elapsed:.2f} сек."
        )

    return None