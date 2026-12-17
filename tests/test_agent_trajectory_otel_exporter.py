"""Unit tests for agent-trajectory-otel-exporter."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agent_trajectory_otel_exporter import (
    AgentTrajectory,
    TrajectoryExportError,
    TrajectoryStep,
    derive_span_id,
    derive_trace_id,
    export_otlp_trace,
)
from agent_trajectory_otel_exporter.cli import main as cli_main


class TestAgentTrajectoryOtelExporter(unittest.TestCase):
    def test_deterministic_ids_and_genai_attributes(self) -> None:
        traj = AgentTrajectory(
            run_id="run-101",
            service_name="planner-svc",
            steps=[
                TrajectoryStep("s1", None, "invoke_agent", "planner", 1000, 2000, model="gpt-5", input_tokens=500, output_tokens=200),
                TrajectoryStep("s2", "s1", "execute_tool", "git_diff", 1200, 1500, tool_name="git_diff"),
            ],
        )
        res = export_otlp_trace(traj)
        self.assertEqual(res.trace_id, derive_trace_id("run-101"))
        self.assertEqual(len(res.spans), 2)
        self.assertEqual(res.spans[1]["parentSpanId"], derive_span_id("run-101", "s1"))
        self.assertEqual(res.total_input_tokens, 500)
        self.assertEqual(res.total_output_tokens, 200)
        self.assertGreater(res.estimated_cost_usd, 0.0)

    def test_clock_skew_repair(self) -> None:
        traj = AgentTrajectory(
            run_id="run-skew",
            service_name="svc",
            steps=[
                TrajectoryStep("root", None, "invoke_agent", "a", 5000, 6000),
                TrajectoryStep("child", "root", "execute_tool", "t", 4500, 4400),
            ],
        )
        res = export_otlp_trace(traj)
        self.assertEqual(res.repaired_clock_skew_count, 2)
        child_span = res.spans[1]
        self.assertGreaterEqual(int(child_span["startTimeUnixNano"]), 5000 * 1_000_000)
        self.assertGreaterEqual(int(child_span["endTimeUnixNano"]), int(child_span["startTimeUnixNano"]))

    def test_secret_redaction_in_custom_attributes_and_errors(self) -> None:
        traj = AgentTrajectory(
            run_id="run-sec",
            service_name="svc",
            steps=[
                TrajectoryStep(
                    "s1",
                    None,
                    "execute_tool",
                    "curl",
                    100,
                    200,
                    status="error",
                    error_message="401 failed with sk-abcdefghijkl1234",
                    attributes={"cmd": "curl -H 'Authorization: Bearer mysecrettoken12345'"},
                )
            ],
        )
        res = export_otlp_trace(traj, redact=True)
        self.assertGreaterEqual(res.redacted_field_count, 2)
        self.assertNotIn("sk-abcdefghijkl1234", json.dumps(res.otlp_payload))
        self.assertNotIn("mysecrettoken12345", json.dumps(res.otlp_payload))

    def test_cycle_and_invalid_operation_rejected(self) -> None:
        cyclic = AgentTrajectory(
            run_id="r-cyc",
            service_name="svc",
            steps=[
                TrajectoryStep("a", "b", "chat", "m", 10, 20),
                TrajectoryStep("b", "a", "chat", "m", 15, 25),
            ],
        )
        with self.assertRaises(TrajectoryExportError):
            export_otlp_trace(cyclic)

        bad_op = AgentTrajectory(
            run_id="r-op",
            service_name="svc",
            steps=[TrajectoryStep("a", None, "unknown_op", "m", 10, 20)],
        )
        with self.assertRaises(TrajectoryExportError):
            export_otlp_trace(bad_op)

    def test_negative_tokens_rejected(self) -> None:
        traj = AgentTrajectory(
            run_id="r-neg",
            service_name="svc",
            steps=[TrajectoryStep("a", None, "chat", "m", 10, 20, input_tokens=-1)],
        )
        with self.assertRaises(TrajectoryExportError):
            export_otlp_trace(traj)

    def test_cli_demo_and_input(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--demo"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["span_count"], 2)
        self.assertGreaterEqual(parsed["redacted_field_count"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "traj.json"
            p.write_text(
                json.dumps(
                    {
                        "run_id": "file-run-1",
                        "steps": [
                            {"step_id": "1", "operation": "chat", "name": "llm", "start_ms": 100, "end_ms": 300, "input_tokens": 50, "output_tokens": 25}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = cli_main(["--input", str(p)])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["total_input_tokens"], 50)
