"""Preflight y herramientas de preparación reproducible de entrenamiento ORION-Core."""

from .preflight import PreflightError, run_preflight, write_report_exclusive

__all__ = ["PreflightError", "run_preflight", "write_report_exclusive"]
__version__ = "0.1.0"
