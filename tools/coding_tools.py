import os
import subprocess
from sandbox.manager import SandboxManager
from pathlib import Path
import difflib
from settings import WORKSPACE_PATH

class CodingTools:
    def __init__(self, sandbox_manager: SandboxManager, workspace: str):
        self.sandbox = sandbox_manager
        self.workspace = Path(workspace).resolve()
        self.file_snapshots: dict[str, list[str]] = {}

    def _safe_path(self, path: str) -> Path:
            """Resolve a path and ensure it stays inside the workspace."""
            target = (self.workspace / path).resolve()
    
            if target != self.workspace and self.workspace not in target.parents:
                raise PermissionError("Access outside workspace is not allowed")
    
            return target

    def write_file(self, path: str, content: str) -> str:
            """Write content to a file inside the workspace."""
            target = self._safe_path(path)

            # 1. Snapshot before overwrite
            try:
                old_content = target.read_text(encoding="utf-8")
            except FileNotFoundError:
                old_content = ""

            # 2. Store snapshot in state
            if path not in self.file_snapshots:
                self.file_snapshots[path] = []
            self.file_snapshots[path].append(old_content)

            # 3. Write new content
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

            # 4. Return diff instead of success message
            diff = self._compute_diff(old_content, content, path)
            return diff if diff else f"No changes detected in {path}."

    def _compute_diff(self, old: str, new: str, path: str) -> str:
        lines = difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
        return "".join(lines)

    def apply_patch(self, path: str, patch: str) -> str:
        """
        Apply a unified diff patch to a file.
        
        Args:
            path: Path to the file to patch (relative to workspace)
            patch: Unified diff patch string
        
        Returns:
            Success or error message
        """
        file_path = Path(self.workspace) / path

        # content = file_path.read_text()
        # search = search.replace("\\n", "\n")
        # replace = replace.replace("\\n", "\n")
        
        if not file_path.exists():
            return f"Error: File {path} does not exist"
        
        # Dry run first to validate the patch
        dry_run = subprocess.run(
            ["patch", "--dry-run", str(file_path)],
            input=patch.encode(),
            capture_output=True
        )
        
        if dry_run.returncode != 0:
            return f"Patch validation failed: {dry_run.stderr.decode()}"
        
        # Apply the patch
        result = subprocess.run(
            ["patch", str(file_path)],
            input=patch.encode(),
            capture_output=True
        )
        
        if result.returncode != 0:
            return f"Patch failed: {result.stderr.decode()}"
        
        # Clean up .orig file that patch creates
        orig_file = file_path.with_suffix(file_path.suffix + ".orig")
        if orig_file.exists():
            orig_file.unlink()
        
        return f"Patch applied successfully to {path}"

    def run_tests(self) -> dict:
        """
        Run the project's test suite using pytest.

        Returns:
            A dictionary containing the test result, return code,
            standard output, and standard error.

        """
        # result = subprocess.run(
        #     ["pytest"],
        #     cwd=self.workspace,
        #     capture_output=True,
        #     text=True,
        #     timeout=120,
        # )
        result = self.sandbox.exec(["pytest"], timeout=120)

        return {
            "success": result.returncode == 0,
            "return_code": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }

    def write_plan(self, plan_content: str, workspace_root: str = WORKSPACE_PATH) -> str:
        """
        Writes the agent's plan to plan.md in the workspace root.
        LLM calls this before executing any changes.
        """

        plan_path = os.path.join(workspace_root, "plan.md")
        with open(plan_path, "w", encoding="utf-8") as f:
            f.write(plan_content)
        return f"plan.md written at {plan_path}"

    def delete_plan(self, workspace_root: str = WORKSPACE_PATH) -> str:
        """
        Deletes plan.md after successful execution.
        """
        plan_path = os.path.join(workspace_root, "plan.md")
        if os.path.exists(plan_path):
            os.remove(plan_path)
            return "plan.md deleted successfully"
        return "plan.md not found, nothing to delete"


    def crawl_workspace(self, workspace_root: str="") -> str:
        """
        Creates AGENT.md in the workspace root and returns a file directory tree
        string (excluding __pycache__ and .pyc files).
        """

        if workspace_root == "":
            workspace_root = self.workspace

        def build_tree(root: str, prefix: str = "") -> list[str]:
            lines = []
            try:
                entries = sorted(os.listdir(root))
            except PermissionError:
                return lines

            EXCLUDED = {"__pycache__", ".pytest_cache", ".git", ".mypy_cache"}

            entries = [
                e for e in entries
                if e not in EXCLUDED and not e.endswith(".pyc")
            ]

            entries_len = len(entries)
            for i, entry in enumerate(entries):
                is_last = i == entries_len - 1
                connector = "└── " if is_last else "├── "
                full_path = os.path.join(root, entry)
                lines.append(f"{prefix}{connector}{entry}")

                if os.path.isdir(full_path):
                    extension = "  " if is_last else "|  "
                    lines.extend(build_tree(full_path, prefix + extension))

            return lines

        # Write AGENT.md
        agent_md_path = os.path.join(workspace_root, "AGENT.md")
        with open(agent_md_path, "w", encoding="utf-8") as f:
            f.write("# Workspace Structure\n\n*Generating...*\n")

        # Now build the tree (AGENT.md will be included)
        tree_lines = [os.path.basename(workspace_root) + "/"]
        tree_lines.extend(build_tree(workspace_root))
        tree = "\n".join(tree_lines)

        # Overwrite with actual tree
        with open(agent_md_path, "w", encoding="utf-8") as f:
            f.write(f"# Workspace Structure\n\n```\n{tree}\n```\n")

        return tree

if __name__ == "__main__":
    coding_tools = CodingTools(sandbox_manager=None, workspace=WORKSPACE_PATH)

    tree = coding_tools.crawl_workspace()
    print(tree)
