"""Structured logging configuration for SatQuery."""
import logging
import sys


def setup_logging(log_level: str = "INFO") -> None:
    """Configure standard logging format."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
