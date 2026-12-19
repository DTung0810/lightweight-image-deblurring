# Execution environment

See [setup](../docs/setup.md) for the pinned interpreter, uv and package lock. `doctor` captures the environment in G0 reports. Operator, training, evaluation, storage and resume checks each have their own evidence. Approval indicates that the required checks passed on the corresponding execution fingerprint.

A changed code tree, lock, numeric settings, driver or GPU identity can change the fingerprint and requires target-specific evidence. Strict resume uses the same server and execution fingerprint.
