import argparse
import configparser
import shutil
import subprocess
import tempfile
from pathlib import Path

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient


DEFAULT_GEMINI_MODEL = "gemini-3.0-flash"
DEFAULT_TASK = "绘制“AssistantAgent 和 Model backend 的工作流图”，输出 Mermaid flowchart，并用中文简要说明每一层职责。"


def find_repo_root(start: Path) -> Path:
    for candidate in [start, *start.parents]:
        if (candidate / ".git").exists():
            return candidate
    return start


def load_gemini_key(account_ini: Path) -> str:
    parser = configparser.ConfigParser()
    parser.read(account_ini, encoding="utf-8")
    if not parser.has_section("GLOBAL") or not parser.has_option("GLOBAL", "gemini"):
        raise RuntimeError(f"Missing [GLOBAL].gemini in {account_ini}")
    api_key = parser.get("GLOBAL", "gemini").strip()
    if not api_key:
        raise RuntimeError(f"Empty [GLOBAL].gemini in {account_ini}")
    return api_key


def mask_key(api_key: str) -> str:
    return "*" * len(api_key) if len(api_key) <= 8 else f"{api_key[:4]}...{api_key[-4:]}"


def fallback_model_info_for_gemini(model_name: str) -> dict:
    lower = model_name.lower()
    family = "gemini-2.5-pro" if "pro" in lower else "gemini-2.5-flash"
    return {
        "vision": True,
        "function_calling": True,
        "json_output": True,
        "structured_output": True,
        "multiple_system_messages": False,
        "family": family,
    }


def make_codex_tool(codex_workdir: Path, codex_executable: str):
    def run_codex_worker(task: str) -> str:
        """Use Codex CLI as an external coding worker and return its final message."""
        with tempfile.TemporaryDirectory(prefix="codex_worker_") as tmpdir:
            output_file = Path(tmpdir) / "last_message.txt"
            prompt = (
                "你是代码执行型 worker。请完成下面任务，并直接输出最终结果（不要解释你自己会如何调用工具）。\n\n"
                f"任务：{task}"
            )
            cmd = [
                codex_executable,
                "exec",
                "-C",
                str(codex_workdir),
                "--ephemeral",
                "--skip-git-repo-check",
                "-s",
                "read-only",
                "-o",
                str(output_file),
                "-",
            ]
            try:
                completed = subprocess.run(
                    cmd,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    encoding="utf-8",
                    errors="replace",
                )
            except FileNotFoundError as exc:
                return f"[CODEX_WORKER_FAIL] {exc}"
            stdout_tail = completed.stdout[-1000:] if completed.stdout else ""
            stderr_tail = completed.stderr[-1000:] if completed.stderr else ""
            final_message = output_file.read_text(encoding="utf-8") if output_file.exists() else ""
            if completed.returncode != 0:
                return (
                    f"[CODEX_WORKER_FAIL] returncode={completed.returncode}\n"
                    f"[stdout_tail]\n{stdout_tail}\n"
                    f"[stderr_tail]\n{stderr_tail}\n"
                    f"[final_message]\n{final_message}"
                )
            if not final_message.strip():
                return f"[CODEX_WORKER_EMPTY]\n[stdout_tail]\n{stdout_tail}\n[stderr_tail]\n{stderr_tail}"
            return final_message

    return run_codex_worker


async def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal prototype: Gemini AssistantAgent orchestrates Codex worker tool.")
    parser.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--account-ini", type=Path, default=None)
    parser.add_argument("--codex-cd", type=Path, default=None, help="Working directory passed to codex exec")
    parser.add_argument("--task", default=DEFAULT_TASK)
    args = parser.parse_args()

    repo_root = find_repo_root(Path(__file__).resolve())
    account_ini = args.account_ini or (repo_root / "account.ini")
    codex_cd = (args.codex_cd or repo_root).resolve()
    api_key = load_gemini_key(account_ini)

    print(f"[INFO] account.ini: {account_ini}")
    print(f"[INFO] gemini key: {mask_key(api_key)}")
    print(f"[INFO] gemini model: {args.gemini_model}")
    codex_exe = shutil.which("codex") or shutil.which("codex.cmd")
    if not codex_exe:
        raise RuntimeError("codex executable not found on PATH")
    print(f"[INFO] codex workdir: {codex_cd}")
    print(f"[INFO] codex executable: {codex_exe}")

    run_codex_worker = make_codex_tool(codex_cd, codex_exe)

    client_kwargs = {
        "model": args.gemini_model,
        "api_key": api_key,
        "timeout": 60.0,
    }
    if args.gemini_model.startswith("gemini-3."):
        client_kwargs["model_info"] = fallback_model_info_for_gemini(args.gemini_model)
    model_client = OpenAIChatCompletionClient(**client_kwargs)

    system_message = (
        "你是一个技术负责人，负责将任务委派给外部 Codex worker 执行。"
        "当任务需要绘图、代码、文档产出时，优先调用工具 `run_codex_worker`。"
        "拿到工具结果后，直接整理输出给用户。"
    )

    task = (
        "请先调用 `run_codex_worker` 工具完成任务，再给出最终答案。\n"
        "目标任务如下：\n"
        f"{args.task}\n\n"
        "要求：结果里必须包含 Mermaid flowchart 代码块。"
    )

    agent = AssistantAgent(
        name="gemini_orchestrator",
        model_client=model_client,
        system_message=system_message,
        tools=[run_codex_worker],
        reflect_on_tool_use=True,
        max_tool_iterations=2,
        model_client_stream=True,
    )
    try:
        await Console(agent.run_stream(task=task), output_stats=True)
    finally:
        await model_client.close()


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
