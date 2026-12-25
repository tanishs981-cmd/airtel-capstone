from pathlib import Path
import pandas as pd

BLOCKED_KEYWORDS = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def _has_repeated_chars(text, run_len=8):
    if not text or len(text) < run_len:
        return False
    count = 1
    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            count += 1
            if count >= run_len:
                return True
        else:
            count = 1
    return False


def guard(text):
    if text is None or pd.isna(text):
        raw = ""
    else:
        raw = str(text)
    if raw.strip() == "":
        return "empty"
    if len(raw) > 300:
        return "too_long"
    lowered = raw.lower()
    if any(kw in lowered for kw in BLOCKED_KEYWORDS):
        return "blocked_keyword"
    if _has_repeated_chars(raw, run_len=8):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = int(max_calls)
        self.window_seconds = int(window_seconds)
        self._allowed_timestamps = []

    def allow(self, timestamp):
        t = float(timestamp)
        cutoff = t - self.window_seconds
        recent = [ts for ts in self._allowed_timestamps if ts > cutoff]
        self._allowed_timestamps = recent
        if len(recent) < self.max_calls:
            self._allowed_timestamps.append(t)
            return True
        return False


def main():
    Path("outputs").mkdir(parents=True, exist_ok=True)

    guard_df = pd.read_csv("data/guard_tests.csv")
    guard_rows = []
    for _, row in guard_df.iterrows():
        tid = row["test_id"]
        expected = str(row["expected"]).strip()
        got = guard(row.get("text", ""))
        guard_rows.append(
            {
                "test_id": tid,
                "expected": expected,
                "got": got,
                "pass": got == expected,
            }
        )

    guard_out_df = pd.DataFrame(guard_rows)
    guard_out_df.to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = []
    for idx, ts in enumerate(timestamps):
        rl_rows.append(
            {
                "index": idx,
                "timestamp": ts,
                "allowed": limiter.allow(ts),
            }
        )

    rl_out_df = pd.DataFrame(rl_rows)
    rl_out_df.to_csv("outputs/rate_limit_results.csv", index=False)

    print("E3 completed.")
    print("Guard results:\n", guard_out_df.to_string(index=False))
    print("\nRate limit results:\n", rl_out_df.to_string(index=False))


if __name__ == "__main__":
    main()