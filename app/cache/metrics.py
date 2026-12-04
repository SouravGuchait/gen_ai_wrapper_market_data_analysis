class CacheMetrics:
    """In-process counters. Values stored in Redis are not copied here."""

    def __init__(self) -> None:
        self.hits = 0
        self.misses = 0
        self.failures = 0
        self.stale = 0
        self.blocked = 0
        self.latency_ms = 0
        self.time_saved_ms = 0
        self.routes: dict[str, int] = {}

    def record(self, elapsed_seconds: float, hit: bool) -> None:
        self.latency_ms += int(elapsed_seconds * 1000)
        if hit:
            self.hits += 1
            return
        self.misses += 1

    def failure(self, elapsed_seconds: float) -> None:
        self.failures += 1
        self.record(elapsed_seconds, False)

    def route(self, name: str) -> None:
        self.routes[name] = self.routes.get(name, 0) + 1

    def hit_ratio(self) -> float:
        total = self.hits + self.misses
        if total == 0:
            return 0.0
        return self.hits / total
