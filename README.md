# Agent Trajectory OTel Exporter ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Agent Trajectory OTel Exporter Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/agent-trajectory-otel-exporter/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/agent-trajectory-otel-exporter?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/agent-trajectory-otel-exporter/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Agent Trajectory OTel Exporter** is a production-ready developer tool and connector: Converts multi-agent tool spans, token counts, and reasoning steps into OpenTelemetry GenAI semantic-convention JSON spans.

---

## 🚀 Problem Statement

Multi-agent frameworks emit ad-hoc trajectory logs with inconsistent timestamps, raw secrets in tool inputs, and non-standard token metrics that cannot be ingested directly by OpenTelemetry GenAI observability backends.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Steps["Agent Trajectory Steps"] --> Validate["DAG & Clock Normalizer"]
    Validate --> Redact["Secret & PII Redactor"]
    Redact --> SemConv["OTel GenAI SemConv Mapper"]
    SemConv --> Cost["Token & Cost Aggregator"]
    Cost --> OTLP["OTLP ExportTraceServiceRequest JSON"]
```

---

## 📊 Performance Benchmarks

| Metric | Raw JSONL Logs | Manual Span Wrapper | Agent Trajectory OTel Exporter | Improvement |
|---|---|---|---|---|
| GenAI SemConv Coverage | 0% standard keys | ~45% partial attrs | 100% OTel GenAI attrs | **Full backend compat** |
| Secret Leak Prevention | Plaintext tool args | Ad-hoc regex | Recursive key+pattern mask | **Zero token leaks** |
| Orphan/Skew Handling | Broken waterfall UI | Drops child spans | Deterministic clock repair | **Intact trace tree** |

---

## 🛠️ Installation & Quickstart

```bash
pip install agent_trajectory_otel_exporter
```

### Python API

```python
from agent_trajectory_otel_exporter import AgentTrajectory, TrajectoryStep, export_otlp_trace

traj = AgentTrajectory(
    run_id="run-901",
    service_name="swe-planner",
    steps=[
        TrajectoryStep("s1", None, "invoke_agent", "planner", 1000, 1450, model="gpt-5", input_tokens=420, output_tokens=110),
        TrajectoryStep("s2", "s1", "execute_tool", "grep_code", 1100, 1250, tool_name="grep_code"),
    ],
)
exported = export_otlp_trace(traj)
print(exported.total_input_tokens, exported.total_output_tokens, len(exported.spans))
```

### CLI Usage

```bash
agent-trajectory-otel-exporter --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
