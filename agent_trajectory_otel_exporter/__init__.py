"""Agent Trajectory OTel Exporter: OTLP GenAI semantic-convention trace exporter."""
from .core import (
    AgentTrajectory,
    OtelExportResult,
    TrajectoryExportError,
    TrajectoryStep,
    derive_span_id,
    derive_trace_id,
    export_otlp_trace,
    redact_sensitive_text,
)

__version__ = "0.1.0"
__all__ = [
    "AgentTrajectory",
    "OtelExportResult",
    "TrajectoryExportError",
    "TrajectoryStep",
    "derive_span_id",
    "derive_trace_id",
    "export_otlp_trace",
    "redact_sensitive_text",
]
