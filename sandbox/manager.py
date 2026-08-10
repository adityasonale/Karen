from __future__ import annotations

import subprocess
from pathlib import Path

class SandboxManager:
    def __init__(self, name: str, workspace: str | Path):
        self.name = name
        self.workspace = Path(workspace)

    def create(self) -> None:
        """Create a shell-based Docker sandbox for the workspace."""

        if not self.workspace.exists():
            raise FileNotFoundError(f"Workspace '{self.workspace}' does not exist.")

        command = [
            "sbx", "create", "--name", self.name, "--workspace", str(self.workspace)
        ]

        subprocess.run(command, check=True)

    def exists(self) -> bool:
        """Check if the sandbox exists."""

        result = subprocess.run(
            ["sbx", "ls", "--quiet"],
            capture_output=True,
            text=True,
            check=True,
        )

        sandboxes = result.stdout.splitlines()
        return self.name in sandboxes

    def exec(self, command: str) -> list[str]:
        """Execute a command in the sandbox."""

        if not command:
            raise ValueError("Command cannot be empty.")

        result = subprocess.run(
            ["sbx", "exec", "--name", self.name, *command],
            capture_output=True,
            text=True,
            check=False,
        )

        return result

    def stop(self) -> None:
        """Stop the sandbox without removing it."""

        subprocess.run(["sbx", "stop", self.name], check=True)

    def remove(self, *, force:bool = True) -> None:
        """Remove the sandbox and its associated resources."""

        command = ["sbx", "rm"]

        if force:
            command.append("--force")
        command.append(self.name)
        subprocess.run(command, check=True)