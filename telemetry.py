"""Prometheus metrics and background HTTP exporter for AlphaTile."""

from __future__ import annotations

import logging
import threading

from prometheus_client import Counter, Gauge, Histogram, start_http_server

logger = logging.getLogger(__name__)

# Application-wide metrics. Names are exported with Prometheus' standard
# counter ``_total`` suffix where applicable.
games_played_total = Counter(
    "games_played_total", "Number of games completed by the bot"
)
moves_executed_total = Counter(
    "moves_executed_total", "Number of board swipes executed by the bot"
)
game_score_last = Gauge(
    "game_score_last", "Estimated final score for the most recently completed game"
)
dead_board_total = Counter(
    "dead_board_total", "Number of dead-board observations during gameplay"
)
ocr_scan_latency_seconds = Histogram(
    "ocr_scan_latency_seconds", "Time spent scanning a frame with OCR"
)

_server_lock = threading.Lock()
_server_started = False
_server_thread: threading.Thread | None = None
_server_port: int | None = None


def start_telemetry_server(port: int = 8000) -> None:
    """Start the Prometheus exporter once on a daemon background thread.

    Repeated calls with the same port are harmless. A different port after
    startup raises ``RuntimeError`` to avoid silently keeping metrics on the
    wrong endpoint. Bind failures are logged by the background thread.
    """
    global _server_started, _server_thread, _server_port
    port = int(port)
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")

    with _server_lock:
        if _server_started:
            if _server_port != port:
                raise RuntimeError(
                    f"Telemetry server already started on port {_server_port}, not {port}"
                )
            return

        _server_started = True
        _server_port = port

        def _serve() -> None:
            try:
                # start_http_server itself runs the WSGI server on its own
                # daemon thread; this wrapper keeps startup off the bot thread.
                start_http_server(port)
                logger.info("Prometheus metrics available on port %d", port)
            except OSError:
                logger.exception("Could not start Prometheus metrics server on port %d", port)

        _server_thread = threading.Thread(
            target=_serve, name="alphatile-prometheus-exporter", daemon=True
        )
        _server_thread.start()


__all__ = [
    "games_played_total",
    "moves_executed_total",
    "game_score_last",
    "dead_board_total",
    "ocr_scan_latency_seconds",
    "start_telemetry_server",
]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    start_telemetry_server()
    threading.Event().wait()
