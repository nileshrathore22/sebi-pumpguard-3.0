"""Cross-platform task runner script for PumpGuard (fallback for make on Windows).

Usage:
    python -m scripts.tasks test
    python -m scripts.tasks lint
    python -m scripts.tasks backtest [--dry-run]
    python -m scripts.tasks up
    python -m scripts.tasks down
    python -m scripts.tasks ci
"""

import subprocess
import sys


def run_command(cmd: list[str]) -> int:
    """Executes a command and returns the exit code."""
    print(f"==> Running: {' '.join(cmd)}")
    result = subprocess.run(cmd)
    return result.returncode


def task_test() -> int:
    """Run pytest with coverage."""
    return run_command([sys.executable, "-m", "pytest", "tests/", "-v", "--cov=app", "--cov-report=term-missing"])


def task_lint() -> int:
    """Run ruff linter and type checker."""
    code = run_command([sys.executable, "-m", "ruff", "check", "app", "tests", "dashboard", "scripts"])
    if code != 0:
        return code
    return run_command([sys.executable, "-m", "mypy", "app"])


def task_backtest(dry_run: bool = False) -> int:
    """Run backtest runner."""
    cmd = [sys.executable, "-m", "app.evaluation.runner"]
    if dry_run:
        cmd.append("--dry-run")
    return run_command(cmd)


def task_up() -> int:
    """Start docker-compose services."""
    return run_command(["docker", "compose", "up", "-d"])


def task_down() -> int:
    """Stop docker-compose services."""
    return run_command(["docker", "compose", "down"])


def task_ci() -> int:
    """Run full CI validation (lint + test)."""
    lint_code = task_lint()
    if lint_code != 0:
        return lint_code
    return task_test()


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    command = sys.argv[1].lower()
    args = sys.argv[2:]

    if command == "test":
        sys.exit(task_test())
    elif command == "lint":
        sys.exit(task_lint())
    elif command == "backtest":
        dry_run = "--dry-run" in args
        sys.exit(task_backtest(dry_run=dry_run))
    elif command == "up":
        sys.exit(task_up())
    elif command == "down":
        sys.exit(task_down())
    elif command == "ci":
        sys.exit(task_ci())
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
