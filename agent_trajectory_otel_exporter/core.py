"""Core OTel GenAI semantic-convention mapper for multi-agent trajectories."""
import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


VALID_OPERATIONS = {
    "invoke_agent",
    "chat",
    "execute_tool",
    "reasoning",
    "create_agent",
    "embeddings",
}

SECRET_PATTERNS: Tuple[re.Pattern, ...] = (
    re.compile(r"(sk-[A-Za-z0-9]{12,})"),
    re.compile(r"(ghp_[A-Za-z0-9]{16,})"),
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(?i)(bearer\s+[A-Za-z0-9\-._~+/]+=*)"),
    re.compile(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?([A-Za-z0-9\-._]{8,})['\"]?"),
)

# Approximate USD per 1M tokens for deterministic telemetry cost estimation
MODEL_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-5": (2.50, 10.00),
    "gpt-4o": (2.50, 10.00),
    "claude-sonnet": (3.00, 15.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "default": (1.50, 6.00),
}


class TrajectoryExportError(ValueError):
    """Raised when an agent trajectory contains invalid or cyclic span definitions."""


@dataclass(frozen=True)
class TrajectoryStep:
    """Single step in an autonomous agent trajectory."""

    step_id: str
    parent_step_id: Optional[str]
    operation: str
    name: str
    start_ms: int
    end_ms: int
    agent_name: str = ""
    system: str = "openai"
    model: str = ""
    tool_name: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    status: str = "ok"
    error_message: str = ""
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentTrajectory:
    """Collection of agent steps belonging to one trace execution."""

    run_id: str
    service_name: str
    steps: Sequence[TrajectoryStep]
    environment: str = "production"


@dataclass(frozen=True)
class OtelExportResult:
    """Exported OTLP JSON payload and summary telemetry metrics."""

    trace_id: str
    otlp_payload: Dict[str, Any]
    spans: Tuple[Dict[str, Any], ...]
    total_input_tokens: int
    total_output_tokens: int
    estimated_cost_usd: float
    repaired_clock_skew_count: int
    redacted_field_count: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_count": len(self.spans),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "repaired_clock_skew_count": self.repaired_clock_skew_count,
            "redacted_field_count": self.redacted_field_count,
            "otlp_payload": self.otlp_payload,
        }


def derive_trace_id(run_id: str) -> str:
    """Derive a deterministic 32-hex-char OpenTelemetry trace_id from run_id."""
    if not run_id:
        raise TrajectoryExportError("run_id must be non-empty")
    return hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:32]


def derive_span_id(run_id: str, step_id: str) -> str:
    """Derive a deterministic 16-hex-char OpenTelemetry span_id."""
    if not step_id:
        raise TrajectoryExportError("step_id must be non-empty")
    raw = f"{run_id}:{step_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def redact_sensitive_text(text: str) -> Tuple[str, int]:
    """Redact API keys, bearer tokens, and secret assignments from text."""
    redactions = 0
    cleaned = text
    for pat in SECRET_PATTERNS:
        cleaned, count = pat.subn("[REDACTED]", cleaned)
        redactions += count
    return cleaned, redactions


def _otel_attr(key: str, value: Any) -> Dict[str, Any]:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    return {"key": key, "value": {"stringValue": str(value)}}


def _estimate_cost(model: str, in_tok: int, out_tok: int) -> float:
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, MODEL_PRICING_PER_1M["default"])
    return (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0


def _detect_cycles(steps_by_id: Dict[str, TrajectoryStep]) -> None:
    for sid in steps_by_id:
        seen = set()
        cur: Optional[str] = sid
        while cur is not None:
            if cur in seen:
                raise TrajectoryExportError(f"Cycle detected at step '{cur}'")
            seen.add(cur)
            step = steps_by_id.get(cur)
            cur = step.parent_step_id if step else None


def export_otlp_trace(
    trajectory: AgentTrajectory,
    redact: bool = True,
) -> OtelExportResult:
    """Validate trajectory steps and export OTLP ExportTraceServiceRequest JSON."""
    if not trajectory.steps:
        raise TrajectoryExportError("Trajectory must contain at least one step")

    steps_by_id: Dict[str, TrajectoryStep] = {}
    for st in trajectory.steps:
        if st.step_id in steps_by_id:
            raise TrajectoryExportError(f"Duplicate step_id: {st.step_id}")
        if st.operation not in VALID_OPERATIONS:
            raise TrajectoryExportError(f"Unsupported operation '{st.operation}'")
        if st.input_tokens < 0 or st.output_tokens < 0:
            raise TrajectoryExportError("Token counts cannot be negative")
        steps_by_id[st.step_id] = st

    _detect_cycles(steps_by_id)
    trace_id = derive_trace_id(trajectory.run_id)

    spans: List[Dict[str, Any]] = []
    total_in = 0
    total_out = 0
    total_cost = 0.0
    skew_repairs = 0
    redacted_count = 0

    for step in trajectory.steps:
        start_ms = step.start_ms
        end_ms = step.end_ms
        if end_ms < start_ms:
            end_ms = start_ms
            skew_repairs += 1

        parent_span_id = ""
        if step.parent_step_id and step.parent_step_id in steps_by_id:
            parent_step = steps_by_id[step.parent_step_id]
            parent_span_id = derive_span_id(trajectory.run_id, parent_step.step_id)
            if start_ms < parent_step.start_ms:
                start_ms = parent_step.start_ms
                end_ms = max(end_ms, start_ms)
                skew_repairs += 1

        attrs: List[Dict[str, Any]] = [
            _otel_attr("gen_ai.operation.name", step.operation),
            _otel_attr("gen_ai.system", step.system),
        ]
        if step.model:
            attrs.append(_otel_attr("gen_ai.request.model", step.model))
        if step.agent_name:
            attrs.append(_otel_attr("gen_ai.agent.name", step.agent_name))
        if step.tool_name:
            attrs.append(_otel_attr("gen_ai.tool.name", step.tool_name))
        if step.input_tokens or step.output_tokens:
            attrs.append(_otel_attr("gen_ai.usage.input_tokens", step.input_tokens))
            attrs.append(_otel_attr("gen_ai.usage.output_tokens", step.output_tokens))

        for k, v in sorted(step.attributes.items()):
            val = v
            if redact and isinstance(v, str):
                val, cnt = redact_sensitive_text(v)
                redacted_count += cnt
            attrs.append(_otel_attr(f"agent.custom.{k}", val))

        err_msg = step.error_message
        if redact and err_msg:
            err_msg, cnt = redact_sensitive_text(err_msg)
            redacted_count += cnt

        span_obj: Dict[str, Any] = {
            "traceId": trace_id,
            "spanId": derive_span_id(trajectory.run_id, step.step_id),
            "name": f"{step.operation} {step.name}".strip(),
            "kind": 3 if step.operation in ("chat", "execute_tool") else 1,
            "startTimeUnixNano": str(start_ms * 1_000_000),
            "endTimeUnixNano": str(end_ms * 1_000_000),
            "attributes": attrs,
            "status": {
                "code": 2 if step.status == "error" else 1,
                "message": err_msg if step.status == "error" else "",
            },
        }
        if parent_span_id:
            span_obj["parentSpanId"] = parent_span_id

        spans.append(span_obj)
        total_in += step.input_tokens
        total_out += step.output_tokens
        total_cost += _estimate_cost(step.model, step.input_tokens, step.output_tokens)

    otlp = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        _otel_attr("service.name", trajectory.service_name),
                        _otel_attr("deployment.environment", trajectory.environment),
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "agent-trajectory-otel-exporter", "version": "0.1.0"},
                        "spans": spans,
                    }
                ],
            }
        ]
    }
    return OtelExportResult(
        trace_id=trace_id,
        otlp_payload=otlp,
        spans=tuple(spans),
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        estimated_cost_usd=round(total_cost, 6),
        repaired_clock_skew_count=skew_repairs,
        redacted_field_count=redacted_count,
    )
