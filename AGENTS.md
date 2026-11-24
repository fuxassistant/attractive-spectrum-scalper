# Gold research execution costs

For new GC and gold studies that execute against native MBO best bid and ask, use the observed executable sides and zero additional commission by default. The spread is already in the two fills. Apply the same convention to training targets, position marks, account replay, and reports. When adapting an older experiment, explicitly override any historical fee in the script or configuration. Preserve historical runs with the cost assumptions in their manifests.

## Project-enabled Codex skills

For matching tasks, read and apply the corresponding ECC workflow relative to this repository root:

- Before defining agent acceptance criteria or regression evaluations, use `docs/ecc-skills/eval-harness/SKILL.md`.
- When designing or updating pytest tests, use `docs/ecc-skills/python-testing/SKILL.md`.
- When verifying a feature or refactor, use `docs/ecc-skills/verification-loop/SKILL.md`.

Adapt sample commands to this project's Python environment and configured tools. Use the existing project requirements for coverage and deliverables. For GC execution changes, apply the cost convention above to the affected targets, marks, replay and reports.
