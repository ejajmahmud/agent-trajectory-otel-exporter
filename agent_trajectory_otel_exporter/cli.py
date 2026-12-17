"""CLI entrypoint for agent-trajectory-otel-exporter."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import AgentTrajectory, TrajectoryExportError, TrajectoryStep, export_otlp_trace


def _load_trajectory(data: Dict[str, Any], default_service: str) -> AgentTrajectory:
    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list):
        raise TrajectoryExportError("Trajectory JSON must include a 'steps' list")
    steps = [
        TrajectoryStep(
            step_id=str(s["step_id"]),
            parent_step_id=s.get("parent_step_id"),
            operation=str(s["operation"]),
            name=str(s.get("name", s["operation"])),
            start_ms=int(s["start_ms"]),
            end_ms=int(s["end_ms"]),
            agent_name=str(s.get("agent_name", "")),
            system=str(s.get("system", "openai")),
            model=str(s.get("model", "")),
            tool_name=str(s.get("tool_name", "")),
            input_tokens=int(s.get("input_tokens", 0)),
            output_tokens=int(s.get("output_tokens", 0)),
            status=str(s.get("status", "ok")),
            error_message=str(s.get("error_message", "")),
            attributes=dict(s.get("attributes", {})),
        )
        for s in raw_steps
    ]
    return AgentTrajectory(
        run_id=str(data["run_id"]),
        service_name=str(data.get("service_name", default_service)),
        steps=steps,
        environment=str(data.get("environment", "production")),
    )


def _demo_payload() -> Dict[str, Any]:
    return {
        "run_id": "demo-swe-agent-77",
        "service_name": "swe-orchestrator",
        "steps": [
            {
                "step_id": "root",
                "parent_step_id": None,
                "operation": "invoke_agent",
                "name": "repo-fixer",
                "agent_name": "repo-fixer",
                "start_ms": 1700000000000,
                "end_ms": 1700000004500,
                "model": "gpt-5",
                "input_tokens": 1200,
                "output_tokens": 350,
            },
            {
                "step_id": "tool-1",
                "parent_step_id": "root",
                "operation": "execute_tool",
                "name": "run_pytest",
                "tool_name": "run_pytest",
                "start_ms": 1700000001000,
                "end_ms": 1700000002800,
                "attributes": {"auth_header": "Bearer sk-1234567890abcdef"},
            },
        ],
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-trajectory-otel-exporter",
        description="Export multi-agent trajectory logs as OTel GenAI semantic-convention JSON.",
    )
    parser.add_argument("--demo", action="store_true", help="Export built-in sample agent trajectory")
    parser.add_argument("--input", type=str, help="Path to trajectory JSON file")
    parser.add_argument("--service-name", type=str, default="agent-runner", help="Default service.name")
    parser.add_argument("--no-redact", action="store_true", help="Disable secret redaction in span attrs")
    args = parser.parse_args(argv)

    try:
        if args.demo:
            raw = _demo_payload()
        elif args.input:
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        else:
            parser.error("Provide --input <trajectory.json> or --demo")
            return 2
        traj = _load_trajectory(raw, args.service_name)
        result = export_otlp_trace(traj, redact=not args.no_redact)
    except (OSError, KeyError, TypeError, ValueError, TrajectoryExportError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps(result.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
