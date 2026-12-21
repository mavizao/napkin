# Contributing to NAPKIN

NAPKIN is open source under the [Apache-2.0](LICENSE) license: you are free to use it, fork it, modify it and ship your own builds. Suggestions, bug reports and pull requests are welcome. Changes reach `main` only through review and merge by the maintainer.

## Reporting bugs

Open an issue with the **Bug report** form and fill in the OS (Windows 11 or Linux / WSL2), APU and memory split, graphics and NPU driver versions (if applicable), ROCm SDK version, model and mode, NAPKIN commit and the steps to reproduce. The output of `napkin doctor` answers most of these at once. Reports without a way to reproduce are hard to act on.

Security issues go through **Security → Report a vulnerability**, never through a public issue.

## Suggesting changes

For anything larger than a small fix, open an issue first describing the problem and the idea, so the approach can be agreed on before you spend time on it. Ports to other RDNA 3.5 or XDNA 2 parts are welcome as proposals.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Keep each pull request focused on one change.
3. Run the CPU-only tests:

   ```bash
   PYTHONPATH=. pytest -q tests/
   ```

4. Kernel changes must build with `napkin build` for all affected catalog models (`qwen3.8-flash-next`, `qwen4-35b-a3b`, and `mistral-5-nano`), verify `0 B/lane` register spill, and keep generated tokens unchanged at the same settings unless the change is explicitly justified.
5. Performance changes need before/after numbers measured on the same machine, power limit and starting temperature, in the format of [BENCHMARKS.md](BENCHMARKS.md).
6. Fill in the pull request template.

By submitting a contribution you agree that it is licensed under Apache-2.0, the same license as the project.
