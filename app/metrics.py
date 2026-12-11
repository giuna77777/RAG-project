class EndpointMetrics:
    def __init__(self):
        self.count = 0
        self.total_ms = 0.0

    def record(self, duration_ms: float) -> None:
        self.count += 1
        self.total_ms += duration_ms

    @property
    def average_ms(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total_ms / self.count

ask_metrics = EndpointMetrics()
upload_metrics = EndpointMetrics()