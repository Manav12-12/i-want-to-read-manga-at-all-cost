---
version: 1
project: manga-translator-agent
default_provider: agy
protected_paths:
  - WORKFLOW.md
  - acceptance.json
  - plan.json
  - AGENTS.md
  - docs/implementation-plan.md
knowledge:
  roots:
    - AGENTS.md
    - docs
  max_files: 6
  max_chars: 28000
task_checks:
  - id: unit-tests
    command: ["/home/sugoi/Projects/manga-translator-agent/.venv/bin/python", "-m", "pytest", "-q", "--ignore=tests/e2e"]
    timeout_seconds: 120
    category: unit
integration_checks:
  - id: full-pytest-suite
    command: ["/home/sugoi/Projects/manga-translator-agent/.venv/bin/python", "-m", "pytest", "-q"]
    timeout_seconds: 240
    category: unit
  - id: extension-node-tests
    command: ["node", "--test", "extension/tests/overlay_math.test.mjs"]
    timeout_seconds: 60
    category: unit
limits:
  session_max_age_seconds: 1800
  checkpoint_grace_seconds: 60
  task_deadline_seconds: 3600
  max_rotations: 3
  max_repair_attempts: 2
  input_context_max_chars: 32000
prerequisite_authority:
  auto_approve_within_budget: false
  max_auto_added_tasks: 0
  affected_worker_policy: checkpoint_or_stop
acceptance_path: acceptance.json
---

# Manga Translator Agent Workflow Policy

Implement every task according to `docs/implementation-plan.md` using TDD inside your isolated Git checkout.
Do not modify protected policy, acceptance, or plan files.
Ensure all Python tests, Node extension tests, and real Firefox E2E tests pass cleanly.
