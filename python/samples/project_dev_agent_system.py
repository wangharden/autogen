import argparse
import configparser
import dataclasses
import datetime as _dt
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml


# NOTE:
# This is an MVP runner that follows docs/mydesign/自动化开发设计.md:
# - WorkOrder YAML is the contract (Gemini <-> Codex).
# - Repo memory is per-repo under <repo>/docs/agent_memory/.
# - Execution uses Codex CLI login state via `codex exec`.
# - Validate is "static + compile" by default (runtime tests optional / skipped).


GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


@dataclasses.dataclass(frozen=True)
class WorkOrder:
    raw: Dict[str, Any]
    path: Path

    @property
    def id(self) -> str:
        return str(self.raw.get("id") or self.path.stem)

    @property
    def repo_root(self) -> Path:
        repo = self.raw.get("repo") or {}
        root = repo.get("root")
        if not root:
            raise ValueError("WorkOrder.repo.root is required")
        return Path(root).expanduser().resolve()

    @property
    def topics(self) -> List[str]:
        topic = self.raw.get("topic") or []
        if isinstance(topic, str):
            return [topic]
        if isinstance(topic, list):
            return [str(x) for x in topic]
        return []

    @property
    def status(self) -> str:
        return str(self.raw.get("status") or "draft")

    def is_approved(self) -> bool:
        return self.status in {"approved", "done"}

    @property
    def mode(self) -> str:
        return str(self.raw.get("mode") or "code_change")

    @property
    def goal(self) -> str:
        return str(self.raw.get("goal") or "")

    @property
    def constraints(self) -> List[str]:
        v = self.raw.get("constraints") or []
        if isinstance(v, str):
            return [v]
        if isinstance(v, list):
            return [str(x) for x in v]
        return []

    @property
    def deliverables(self) -> List[str]:
        v = self.raw.get("deliverables") or []
        if isinstance(v, str):
            return [v]
        if isinstance(v, list):
            return [str(x) for x in v]
        return []

    @property
    def acceptance(self) -> List[str]:
        v = self.raw.get("acceptance") or []
        if isinstance(v, str):
            return [v]
        if isinstance(v, list):
            return [str(x) for x in v]
        return []

    @property
    def spec_docs(self) -> List[str]:
        """
        Optional list of spec/design document paths used for static validation (doc vs diff).
        Paths may be absolute or relative to repo_root.
        """
        v = self.raw.get("spec_docs") or []
        if isinstance(v, str):
            return [v]
        if isinstance(v, list):
            return [str(x) for x in v]
        return []

    @property
    def open_questions(self) -> List[str]:
        v = self.raw.get("open_questions") or []
        if isinstance(v, str):
            return [v]
        if isinstance(v, list):
            return [str(x) for x in v]
        return []

    @property
    def context_max_tokens(self) -> int:
        budget = self.raw.get("context_budget") or {}
        try:
            return int(budget.get("max_tokens") or 2500)
        except Exception:
            return 2500

    def validation_static_greps(self) -> List[str]:
        validation = self.raw.get("validation") or {}
        static = validation.get("static") or {}
        # allow both:
        # validation.static: { grep: ["..."] }
        # validation.static: [ { grep: [...] }, ... ]
        patterns: List[str] = []
        if isinstance(static, dict):
            greps = static.get("grep") or []
            if isinstance(greps, list):
                patterns.extend([str(x) for x in greps])
        elif isinstance(static, list):
            for item in static:
                if isinstance(item, dict) and "grep" in item and isinstance(item["grep"], list):
                    patterns.extend([str(x) for x in item["grep"]])
        return patterns

    def validation_compile_commands(self) -> List[str]:
        validation = self.raw.get("validation") or {}
        comp = validation.get("compile") or {}
        cmds = comp.get("commands") or []
        if isinstance(cmds, str):
            return [cmds]
        if isinstance(cmds, list):
            return [str(x) for x in cmds]
        return []

    def subtasks_raw(self) -> List[Dict[str, Any]]:
        v = self.raw.get("subtasks") or []
        if isinstance(v, list):
            return [x for x in v if isinstance(x, dict)]
        return []


@dataclasses.dataclass(frozen=True)
class Subtask:
    raw: Dict[str, Any]
    index: int

    @property
    def id(self) -> str:
        return str(self.raw.get("id") or f"subtask-{self.index}")

    @property
    def topics(self) -> List[str]:
        topic = self.raw.get("topic") or self.raw.get("topics") or []
        if isinstance(topic, str):
            return [topic]
        if isinstance(topic, list):
            return [str(x) for x in topic]
        return []

    @property
    def goal(self) -> str:
        return str(self.raw.get("goal") or "")

    @property
    def deliverables(self) -> List[str]:
        v = self.raw.get("deliverables") or []
        if isinstance(v, str):
            return [v]
        if isinstance(v, list):
            return [str(x) for x in v]
        return []

    @property
    def acceptance(self) -> List[str]:
        v = self.raw.get("acceptance") or []
        if isinstance(v, str):
            return [v]
        if isinstance(v, list):
            return [str(x) for x in v]
        return []


def _now_ts() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _mask_key(api_key: str) -> str:
    api_key = api_key.strip()
    if not api_key:
        return ""
    if len(api_key) <= 8:
        return "*" * len(api_key)
    return f"{api_key[:4]}...{api_key[-4:]}"


def load_gemini_key(account_ini: Path) -> str:
    parser = configparser.ConfigParser()
    parser.read(account_ini, encoding="utf-8")
    if not parser.has_section("GLOBAL") or not parser.has_option("GLOBAL", "gemini"):
        raise RuntimeError(f"Missing [GLOBAL].gemini in {account_ini}")
    api_key = parser.get("GLOBAL", "gemini").strip()
    if not api_key:
        raise RuntimeError(f"Empty [GLOBAL].gemini in {account_ini}")
    return api_key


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


def extract_yaml_block(text: str) -> str:
    """
    Extract the first fenced YAML block; fallback to raw text.

    Expected patterns:
      ```yaml
      ...
      ```
    """
    m = re.search(r"```(?:yaml)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else text).strip()


async def gemini_chat_text(
    *,
    system_prompt: str,
    user_prompt: str,
    model: str,
    api_key: str,
    timeout_s: float = 120.0,
    temperature: float = 0.2,
) -> str:
    from autogen_core.models import SystemMessage, UserMessage
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    client_kwargs: Dict[str, Any] = {
        "model": model,
        "api_key": api_key,
        "base_url": GEMINI_OPENAI_BASE_URL,
        "timeout": timeout_s,
        "temperature": temperature,
        # Gemini model names are not in OpenAI's built-in registry; provide best-effort model_info.
        "model_info": fallback_model_info_for_gemini(model),
    }

    client = OpenAIChatCompletionClient(**client_kwargs)
    try:
        system = SystemMessage(content=system_prompt)
        user = UserMessage(content=user_prompt, source="user")
        result = await client.create([system, user])  # type: ignore[arg-type]
        return str(result.content or "")
    finally:
        await client.close()


async def gemini_generate_workorder(
    *,
    task_text: str,
    repo_root: Path,
    workorder_id: str,
    model: str,
    api_key: str,
) -> Dict[str, Any]:
    raw = await gemini_chat_text(
        system_prompt=(
            "你是需求对齐与任务编排助手。你的输出必须是一个 WorkOrder YAML（只输出 YAML，不要额外解释）。\n"
            "规则：\n"
            "- repo.root 必须是传入的路径\n"
            "- id 必须使用传入的 workorder_id\n"
            "- topic 只能选本系统的 topic 词表（market_data_trigger/trading_api/callback_pipeline/perf_hotpath/build_gcc48/ipc/shm/docs_only）\n"
            "- validation 只包含 static.grep 与 compile.commands（runtime 可选项用 runtime_optional 表示）\n"
            "- 如果有信息缺口，把问题写到 open_questions 列表，不要瞎猜\n"
        ),
        user_prompt=(
            f"workorder_id: {workorder_id}\n"
            f"repo_root: {repo_root}\n\n"
            "task:\n"
            f"{task_text.strip()}\n"
        ),
        model=model,
        api_key=api_key,
        timeout_s=120.0,
        temperature=0.2,
    )

    yaml_text = extract_yaml_block(raw)
    data = yaml.safe_load(yaml_text)
    if not isinstance(data, dict):
        raise RuntimeError("Gemini did not return a YAML mapping for WorkOrder")

    # Force critical fields to avoid drift.
    data["id"] = workorder_id
    data.setdefault("repo", {})
    if not isinstance(data["repo"], dict):
        data["repo"] = {}
    data["repo"]["root"] = str(repo_root)
    data["repo"].setdefault("name", repo_root.name)
    data.setdefault("status", "draft")
    return data


async def gemini_refine_workorder(
    *,
    current_workorder: Dict[str, Any],
    qa_pairs: List[Tuple[str, str]],
    model: str,
    api_key: str,
) -> Dict[str, Any]:
    qa_text = "\n".join(f"- Q: {q}\n  A: {a}" for q, a in qa_pairs if q.strip())
    raw = await gemini_chat_text(
        system_prompt=(
            "你是需求对齐与 WorkOrder 精炼助手。你的输出必须是一个 WorkOrder YAML（只输出 YAML，不要额外解释）。\n"
            "你会收到一个当前 WorkOrder 草稿 + 一组问题回答。请：\n"
            "- 根据回答补全/修正 WorkOrder 字段\n"
            "- 更新 open_questions（已回答的问题不要重复出现；未决问题保留/追加）\n"
            "- 不要修改 id、repo.root\n"
            "- status 保持 draft（不要自动设置 approved）\n"
        ),
        user_prompt=(
            "current_workorder_yaml:\n"
            "```yaml\n"
            f"{yaml.safe_dump(current_workorder, allow_unicode=True, sort_keys=False)}"
            "```\n\n"
            "qa_pairs:\n"
            f"{qa_text}\n"
        ),
        model=model,
        api_key=api_key,
        timeout_s=120.0,
        temperature=0.2,
    )
    yaml_text = extract_yaml_block(raw)
    data = yaml.safe_load(yaml_text)
    if not isinstance(data, dict):
        raise RuntimeError("Gemini did not return a YAML mapping for refined WorkOrder")

    # Preserve critical fields from the current draft (avoid drift).
    data["id"] = current_workorder.get("id")
    data.setdefault("repo", {})
    if not isinstance(data["repo"], dict):
        data["repo"] = {}
    cur_repo = current_workorder.get("repo") if isinstance(current_workorder.get("repo"), dict) else {}
    if isinstance(cur_repo, dict):
        if "root" in cur_repo:
            data["repo"]["root"] = cur_repo["root"]
        if "name" in cur_repo and "name" not in data["repo"]:
            data["repo"]["name"] = cur_repo["name"]
    data["status"] = "draft"
    return data


def _truncate(text: str, *, max_chars: int) -> Tuple[str, bool]:
    if max_chars <= 0:
        return "", True
    if len(text) <= max_chars:
        return text, False
    return text[: max_chars - 20] + "\n...[TRUNCATED]...\n", True


def resolve_spec_doc_paths(repo_root: Path, spec_docs: Sequence[str]) -> List[Path]:
    out: List[Path] = []
    for s in spec_docs:
        s = str(s).strip()
        if not s:
            continue
        p = Path(s)
        if not p.is_absolute():
            p = repo_root / p
        p = p.expanduser().resolve()
        if p.exists() and p.is_file():
            out.append(p)
    # de-dup
    seen = set()
    dedup: List[Path] = []
    for p in out:
        key = str(p).lower()
        if key not in seen:
            dedup.append(p)
            seen.add(key)
    return dedup


def read_docs_with_budget(paths: Sequence[Path], *, max_chars: int) -> Tuple[str, List[str]]:
    """
    Read multiple docs and concatenate as a single blob with headings.
    Returns (blob, used_paths).
    """
    used: List[str] = []
    parts: List[str] = []
    used_chars = 0
    for p in paths:
        try:
            text = p.read_text(encoding="utf-8", errors="replace").strip()
        except Exception:
            continue
        block = f"# Spec Doc: {p.name}\n\nPath: {p}\n\n{text}\n"
        if used_chars + len(block) > max_chars:
            break
        parts.append(block)
        used.append(str(p))
        used_chars += len(block)
    return "\n\n".join(parts).strip(), used


def summarize_compile_results(compile_results: List[Dict[str, Any]]) -> str:
    if not compile_results:
        return "(compile skipped)"
    lines: List[str] = []
    for i, r in enumerate(compile_results, 1):
        cmd = str(r.get("command") or "")
        rc = r.get("rc")
        lines.append(f"{i}. rc={rc} cmd={cmd}")
        err = str(r.get("stderr_tail") or "").strip()
        if err:
            tail, _ = _truncate(err, max_chars=1200)
            lines.append("stderr_tail:")
            lines.append(tail)
    return "\n".join(lines).strip()


async def gemini_static_validate_spec_vs_diff(
    *,
    spec_blob: str,
    workorder: Dict[str, Any],
    diff_stat: str,
    diff_patch: str,
    codex_last_messages: List[str],
    compile_results: List[Dict[str, Any]],
    model: str,
    api_key: str,
) -> str:
    workorder_yaml = yaml.safe_dump(workorder, allow_unicode=True, sort_keys=False)
    compile_summary = summarize_compile_results(compile_results)
    patch_trimmed, patch_truncated = _truncate(diff_patch, max_chars=120_000)
    codex_msgs_joined, _ = _truncate("\n\n---\n\n".join([m.strip() for m in codex_last_messages if m.strip()]), max_chars=20_000)

    return await gemini_chat_text(
        system_prompt=(
            "你是代码审查员。你要做 Static Validate：严格对照“文档/WorkOrder”审查 `git diff` 是否符合。\n"
            "输出必须是中文 Markdown，结构固定：\n"
            "1) 结论（GO/NO-GO + 一句话原因）\n"
            "2) 符合项（逐条引用 acceptance/constraints，说明哪些 diff 支持）\n"
            "3) 不符合/风险（逐条指出哪条文档/验收未满足，或存在性能/线程/兼容性风险）\n"
            "4) 待确认问题（如果仍有 open_questions 或从 diff 推断有歧义）\n"
            "5) 建议的下一步（最小修改集合）\n"
            "\n"
            "约束：\n"
            "- 不要臆测外部交易字段语义；不确定就写“待确认”。\n"
            "- 关注 C++14/gcc4.8 兼容性与热路径约束（阻塞/分配/锁/日志）。\n"
        ),
        user_prompt=(
            "=== SPEC_DOCS (may be empty) ===\n"
            f"{spec_blob.strip() if spec_blob.strip() else '(none)'}\n\n"
            "=== WORKORDER_YAML ===\n"
            f"```yaml\n{workorder_yaml}```\n\n"
            "=== GIT_DIFF_STAT ===\n"
            f"{diff_stat.strip()}\n\n"
            "=== GIT_DIFF_PATCH (may be truncated) ===\n"
            f"```diff\n{patch_trimmed}\n```\n"
            f"(patch_truncated={patch_truncated})\n\n"
            "=== CODEX_LAST_MESSAGES (may be empty) ===\n"
            f"{codex_msgs_joined if codex_msgs_joined.strip() else '(none)'}\n\n"
            "=== COMPILE_SUMMARY ===\n"
            f"{compile_summary}\n"
        ),
        model=model,
        api_key=api_key,
        timeout_s=180.0,
        temperature=0.1,
    )


async def gemini_generate_recap(
    *,
    workorder: Dict[str, Any],
    diff_stat: str,
    static_validate_md: str,
    model: str,
    api_key: str,
) -> str:
    workorder_yaml = yaml.safe_dump(workorder, allow_unicode=True, sort_keys=False)
    validate_trimmed, _ = _truncate(static_validate_md, max_chars=40_000)
    return await gemini_chat_text(
        system_prompt=(
            "你是项目复盘助手。基于 WorkOrder + Validate 结果，输出一份 recap，用于回写到 repo memory。\n"
            "输出必须是中文 Markdown，结构建议：\n"
            "- 本次变更摘要\n"
            "- 关键决策/假设\n"
            "- 新增 gotchas（排查清单/常见坑）\n"
            "- 建议更新的 memory cards（给出要追加到哪个文件的内容草稿，例如 docs/agent_memory/gotchas.md）\n"
        ),
        user_prompt=(
            "=== WORKORDER_YAML ===\n"
            f"```yaml\n{workorder_yaml}```\n\n"
            "=== GIT_DIFF_STAT ===\n"
            f"{diff_stat.strip()}\n\n"
            "=== STATIC_VALIDATE_MD ===\n"
            f"{validate_trimmed}\n"
        ),
        model=model,
        api_key=api_key,
        timeout_s=180.0,
        temperature=0.2,
    )

def load_workorder(path: Path) -> WorkOrder:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid WorkOrder YAML (expected mapping): {path}")
    return WorkOrder(raw=data, path=path)


def save_workorder_template(path: Path, *, repo_root: Path, workorder_id: str) -> None:
    template = {
        "id": workorder_id,
        "repo": {"name": repo_root.name, "root": str(repo_root)},
        "spec_docs": [],
        "topic": ["market_data_trigger", "trading_api", "perf_hotpath"],
        "mode": "code_change",  # docs_only | code_change
        "goal": "TODO: describe goal",
        "non_goals": ["TODO"],
        "constraints": ["gcc4.8 C++14", "hotpath no blocking IO"],
        "deliverables": ["TODO: files to produce/change"],
        "acceptance": ["TODO: acceptance criteria"],
        "open_questions": [],
        "subtasks": [],
        "validation": {
            "static": {"grep": ["TODO: key symbols to confirm"]},
            "compile": {
                "gcc": 4.8,
                "std": "c++14",
                "commands": ["cmake -S . -B build", "cmake --build build -j"],
            },
            "runtime_optional": {"market_test_api": False},
        },
        "context_budget": {"max_tokens": 2500},
        "status": "draft",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(template, allow_unicode=True, sort_keys=False), encoding="utf-8")


def is_git_repo(repo_root: Path) -> bool:
    return (repo_root / ".git").exists()


def which_or_raise(exe: str) -> str:
    p = shutil.which(exe) or shutil.which(f"{exe}.cmd")
    if not p:
        raise RuntimeError(f"Executable not found on PATH: {exe}")
    return p


def route_memory_cards(topics: Sequence[str]) -> List[str]:
    cards: List[str] = ["repo_map.md"]
    tset = set([t.strip() for t in topics if str(t).strip()])
    if any(t in tset for t in ["market_data_trigger", "callback_pipeline"]):
        cards.append("pipelines.md")
    if "trading_api" in tset:
        cards.append("contracts.md")
    if any(t in tset for t in ["perf_hotpath", "build_gcc48"]):
        cards.append("perf_guardrails.md")
    if any(t in tset for t in ["ipc", "ipc/shm", "shm"]):
        cards.extend(["contracts.md", "pipelines.md"])
    # de-dup while keeping order
    out: List[str] = []
    seen = set()
    for c in cards:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def read_repo_memory(repo_root: Path, card_names: Sequence[str], *, max_tokens: int) -> Tuple[str, List[Path]]:
    mem_dir = repo_root / "docs" / "agent_memory"
    # Rough heuristic: 1 token ~= 4 chars (English); for Chinese closer to ~1 char/token.
    # We cap by chars conservatively.
    max_chars = max(1000, int(max_tokens * 3.0))
    used = 0
    parts: List[str] = []
    used_paths: List[Path] = []
    for name in card_names:
        p = mem_dir / name
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        block = f"## Repo Memory Card: {name}\n\n{text.strip()}\n"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
        used_paths.append(p)
    return "\n\n".join(parts).strip(), used_paths


def render_codex_prompt(workorder: WorkOrder, memory_blob: str) -> str:
    constraints = "\n".join(f"- {c}" for c in workorder.constraints) if workorder.constraints else "- (none)"
    acceptance = "\n".join(f"- {a}" for a in workorder.acceptance) if workorder.acceptance else "- (none)"
    deliverables = "\n".join(f"- {d}" for d in workorder.deliverables) if workorder.deliverables else "- (none)"

    mode_instructions = ""
    if workorder.mode == "docs_only":
        mode_instructions = (
            "执行模式：docs_only。\n"
            "- 不要修改任何代码文件。\n"
            "- 只产出文档/设计/审查结果。\n"
        )
    else:
        mode_instructions = (
            "执行模式：code_change。\n"
            "- 允许修改仓库内文件以完成目标。\n"
            "- 修改后尽量保持编译通过（以 WorkOrder.validation.compile.commands 为准）。\n"
        )

    prompt = f"""\
你是执行型 coding worker。你在一个真实仓库里工作，请严格按 WorkOrder 完成任务。

{mode_instructions}
安全要求（必须遵守）：
- 禁止破坏性命令：rm -rf、del /s、format、git reset --hard、git clean -fdx 等。
- 不要引入新的外部依赖（除非 WorkOrder 明确允许）。

WorkOrder:
- id: {workorder.id}
- repo_root: {workorder.repo_root}
- topics: {", ".join(workorder.topics) if workorder.topics else "(none)"}
- goal: {workorder.goal.strip() if workorder.goal else "(empty)"}

约束（constraints）：
{constraints}

交付物（deliverables）：
{deliverables}

验收标准（acceptance）：
{acceptance}

Repo Memory（只是一小段索引/约束，细节请你在仓库里自行打开文件确认）：
{memory_blob if memory_blob else "(no repo memory cards found)"}

输出要求：
- 给出你做了什么（文件/命令/变更点）。
- 如果是 code_change：给出关键 diff 摘要，并说明为什么符合 acceptance/constraints。
- 如果遇到 spec 缺口：列出 open questions，不要瞎猜交易字段语义。
"""
    return textwrap.dedent(prompt).strip() + "\n"


def render_codex_prompt_for_subtask(workorder: WorkOrder, subtask: Subtask, memory_blob: str) -> str:
    goal = subtask.goal.strip() if subtask.goal.strip() else workorder.goal.strip()
    deliverables = subtask.deliverables if subtask.deliverables else workorder.deliverables
    acceptance = subtask.acceptance if subtask.acceptance else workorder.acceptance

    constraints = "\n".join(f"- {c}" for c in workorder.constraints) if workorder.constraints else "- (none)"
    acceptance_s = "\n".join(f"- {a}" for a in acceptance) if acceptance else "- (none)"
    deliverables_s = "\n".join(f"- {d}" for d in deliverables) if deliverables else "- (none)"

    mode_instructions = ""
    if workorder.mode == "docs_only":
        mode_instructions = (
            "执行模式：docs_only。\n"
            "- 不要修改任何代码文件。\n"
            "- 只产出文档/设计/审查结果。\n"
        )
    else:
        mode_instructions = (
            "执行模式：code_change。\n"
            "- 允许修改仓库内文件以完成目标。\n"
            "- 修改后尽量保持编译通过（以 WorkOrder.validation.compile.commands 为准）。\n"
        )

    prompt = f"""\
你是执行型 coding worker。你在一个真实仓库里工作，请严格按 WorkOrder 完成任务。

{mode_instructions}
安全要求（必须遵守）：
- 禁止破坏性命令：rm -rf、del /s、format、git reset --hard、git clean -fdx 等。
- 不要引入新的外部依赖（除非 WorkOrder 明确允许）。

WorkOrder:
- id: {workorder.id}
- repo_root: {workorder.repo_root}
- overall_topics: {", ".join(workorder.topics) if workorder.topics else "(none)"}

Subtask（按 topic 拆分执行，请聚焦完成本子任务，避免做无关重构）：
- subtask_id: {subtask.id}
- subtask_topics: {", ".join(subtask.topics) if subtask.topics else "(none)"}
- subtask_goal: {goal if goal else "(empty)"}

约束（constraints）：
{constraints}

交付物（deliverables）：
{deliverables_s}

验收标准（acceptance）：
{acceptance_s}

Repo Memory（只是一小段索引/约束，细节请你在仓库里自行打开文件确认）：
{memory_blob if memory_blob else "(no repo memory cards found)"}

输出要求：
- 给出你做了什么（文件/命令/变更点）。
- 如果是 code_change：给出关键 diff 摘要，并说明为什么符合 acceptance/constraints。
- 如果遇到 spec 缺口：列出 open questions，不要瞎猜交易字段语义。
"""
    return textwrap.dedent(prompt).strip() + "\n"


def run_cmd(
    cmd: Sequence[str],
    *,
    cwd: Optional[Path] = None,
    input_text: Optional[str] = None,
    timeout_s: Optional[float] = None,
) -> Tuple[int, str, str, float]:
    t0 = _dt.datetime.now()
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd else None,
            input=input_text,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            encoding="utf-8",
            errors="replace",
        )
        rc = proc.returncode
        out = proc.stdout or ""
        err = proc.stderr or ""
    except subprocess.TimeoutExpired as exc:
        rc = 124
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        err += f"\n[TIMEOUT] {timeout_s}s"
    dt = (_dt.datetime.now() - t0).total_seconds()
    return rc, out, err, dt


def run_codex_exec(
    *,
    repo_root: Path,
    prompt: str,
    out_dir: Path,
    sandbox: str,
    full_auto: bool,
    ephemeral: bool,
    model: Optional[str],
) -> Dict[str, Any]:
    codex = which_or_raise("codex")
    out_dir.mkdir(parents=True, exist_ok=True)
    last_msg_path = out_dir / "codex_last_message.md"
    events_path = out_dir / "codex_events.jsonl"

    cmd: List[str] = [codex, "exec"]
    if full_auto:
        cmd.append("--full-auto")
    cmd.extend(["--sandbox", sandbox])
    cmd.extend(["-C", str(repo_root)])
    if not is_git_repo(repo_root):
        cmd.append("--skip-git-repo-check")
    cmd.extend(["--add-dir", str(out_dir)])
    if ephemeral:
        cmd.append("--ephemeral")
    if model:
        cmd.extend(["--model", model])
    cmd.extend(["--json", "--output-last-message", str(last_msg_path), "-"])

    # We want JSON events preserved. `codex exec --json` writes JSONL to stdout.
    # We store stdout as-is for later inspection; stderr is captured and appended to result.
    with events_path.open("w", encoding="utf-8", errors="replace") as f_events:
        t0 = _dt.datetime.now()
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            input=prompt,
            text=True,
            stdout=f_events,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
        )
    dt = (_dt.datetime.now() - t0).total_seconds()
    last_msg = last_msg_path.read_text(encoding="utf-8", errors="replace") if last_msg_path.exists() else ""
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "duration_s": dt,
        "events_path": str(events_path),
        "last_message_path": str(last_msg_path),
        "last_message": last_msg,
        "stderr_tail": (proc.stderr or "")[-2000:],
    }


def git_diff(repo_root: Path) -> Dict[str, str]:
    if not is_git_repo(repo_root):
        return {"stat": "", "patch": ""}
    rc1, out1, err1, _ = run_cmd(["git", "-C", str(repo_root), "diff", "--stat"])
    rc2, out2, err2, _ = run_cmd(["git", "-C", str(repo_root), "diff"])
    stat = out1 if rc1 == 0 else (out1 + "\n" + err1)
    patch = out2 if rc2 == 0 else (out2 + "\n" + err2)
    return {"stat": stat.strip(), "patch": patch.strip()}


def _rg_available() -> Optional[str]:
    return shutil.which("rg") or shutil.which("rg.exe")


def run_static_greps(repo_root: Path, patterns: Sequence[str], *, limit_matches: int = 5) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    if not patterns:
        return results

    rg = _rg_available()
    for pat in patterns:
        pat = str(pat).strip()
        if not pat:
            continue
        if rg:
            # Use --no-heading to keep output small, -n for line numbers.
            rc, out, err, dt = run_cmd([rg, "-n", "--no-heading", "-S", pat, str(repo_root)], timeout_s=20.0)
            lines = [ln for ln in out.splitlines() if ln.strip()]
            results.append(
                {
                    "pattern": pat,
                    "rc": rc,
                    "duration_s": dt,
                    "match_count": len(lines),
                    "sample": lines[:limit_matches],
                    "stderr_tail": err[-500:] if err else "",
                }
            )
        else:
            # Slow fallback: scan text-ish files (best effort).
            matched: List[str] = []
            for p in repo_root.rglob("*"):
                if not p.is_file():
                    continue
                if p.suffix.lower() in {".o", ".a", ".so", ".dll", ".exe", ".lib", ".obj"}:
                    continue
                try:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                if pat in text:
                    matched.append(str(p))
                    if len(matched) >= limit_matches:
                        break
            results.append(
                {
                    "pattern": pat,
                    "rc": 0 if matched else 1,
                    "duration_s": None,
                    "match_count": len(matched),
                    "sample": matched,
                    "stderr_tail": "",
                }
            )
    return results


def run_compile_commands(repo_root: Path, commands: Sequence[str]) -> List[Dict[str, Any]]:
    res: List[Dict[str, Any]] = []
    for c in commands:
        c = str(c).strip()
        if not c:
            continue
        # Run through a shell so users can use cmake && etc.
        # On Windows: use PowerShell; on *nix: use bash/sh.
        if os.name == "nt":
            cmd = ["powershell", "-NoProfile", "-Command", c]
        else:
            cmd = ["bash", "-lc", c]
        rc, out, err, dt = run_cmd(cmd, cwd=repo_root, timeout_s=1800.0)
        res.append(
            {
                "command": c,
                "rc": rc,
                "duration_s": dt,
                "stdout_tail": out[-4000:] if out else "",
                "stderr_tail": err[-4000:] if err else "",
            }
        )
        if rc != 0:
            # Stop early; compilation failures usually cascade.
            break
    return res


def write_validate_md(
    *,
    out_path: Path,
    workorder: WorkOrder,
    codex_results: List[Dict[str, Any]],
    diff: Dict[str, str],
    static_grep_results: List[Dict[str, Any]],
    compile_results: List[Dict[str, Any]],
    static_validate_llm_md: str | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    compile_ok = all(x.get("rc") == 0 for x in compile_results) if compile_results else True
    codex_ok = all(r.get("returncode") == 0 for r in codex_results) if codex_results else True
    go = bool(codex_ok and compile_ok)

    lines: List[str] = []
    lines.append(f"# Validate: {workorder.id}")
    lines.append("")
    lines.append("## Decision")
    lines.append(f"- go: {'YES' if go else 'NO'}")
    if codex_results:
        rcs = [r.get("returncode") for r in codex_results]
        lines.append(f"- codex_returncodes: {rcs}")
    else:
        lines.append("- codex_returncodes: []")
    lines.append(f"- compile_ok: {compile_ok}")
    lines.append("")

    lines.append("## Evidence")
    lines.append("")
    lines.append("### Codex Exec")
    if codex_results:
        for i, r in enumerate(codex_results, 1):
            label = r.get("label") or str(i)
            lines.append(f"- [{label}] returncode={r.get('returncode')} duration_s={r.get('duration_s')}")
            lines.append(f"  - events: `{r.get('events_path')}`")
            lines.append(f"  - last_message: `{r.get('last_message_path')}`")
            cmd = " ".join(map(str, r.get("cmd") or []))
            if cmd:
                lines.append(f"  - cmd: `{_escape_backticks(cmd)}`")
            if r.get("stderr_tail"):
                lines.append("```")
                lines.append(str(r.get("stderr_tail")))
                lines.append("```")
    else:
        lines.append("- (skipped) no codex runs")

    lines.append("")
    lines.append("### Git Diff (stat)")
    lines.append("```")
    lines.append(diff.get("stat") or "(no diff / not a git repo)")
    lines.append("```")

    if static_grep_results:
        lines.append("")
        lines.append("### Static Grep Checks")
        for r in static_grep_results:
            lines.append(f"- pattern: `{r.get('pattern')}` match_count={r.get('match_count')} rc={r.get('rc')}")
            sample = r.get("sample") or []
            if sample:
                for ln in sample:
                    lines.append(f"  - {ln}")

    if compile_results:
        lines.append("")
        lines.append("### Compile")
        for r in compile_results:
            lines.append(f"- command: `{_escape_backticks(str(r.get('command')))}` rc={r.get('rc')} duration_s={r.get('duration_s')}")
            if r.get("stdout_tail"):
                lines.append("```")
                lines.append(r["stdout_tail"])
                lines.append("```")
            if r.get("stderr_tail"):
                lines.append("```")
                lines.append(r["stderr_tail"])
                lines.append("```")
    else:
        lines.append("")
        lines.append("### Compile")
        lines.append("- (skipped: no validation.compile.commands in WorkOrder)")

    lines.append("")
    lines.append("## Findings (Spec vs Diff)")
    lines.append("")
    if static_validate_llm_md and static_validate_llm_md.strip():
        lines.append(static_validate_llm_md.strip())
    else:
        lines.append("- (skipped) No LLM static validate report was generated.")

    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _escape_backticks(s: str) -> str:
    return s.replace("`", "\\`")


def memory_refresh(repo_root: Path) -> Path:
    mem_dir = repo_root / "docs" / "agent_memory"
    mem_dir.mkdir(parents=True, exist_ok=True)

    # Minimal repo_map.md:
    repo_map = []
    repo_map.append(f"# Repo Map: {repo_root.name}")
    repo_map.append("")
    repo_map.append(f"- repo_root: `{repo_root}`")
    if is_git_repo(repo_root):
        rc, out, err, _ = run_cmd(["git", "-C", str(repo_root), "status", "-sb"])
        repo_map.append("")
        repo_map.append("## Git Status")
        repo_map.append("```")
        repo_map.append((out if rc == 0 else (out + err)).strip())
        repo_map.append("```")

        rc2, out2, err2, _ = run_cmd(["git", "-C", str(repo_root), "ls-files"])
        files = (out2 if rc2 == 0 else out2 + err2).splitlines()
        repo_map.append("")
        repo_map.append("## Tracked Files (sample)")
        repo_map.append("")
        for f in files[:200]:
            repo_map.append(f"- `{f}`")
        if len(files) > 200:
            repo_map.append(f"- ... ({len(files)} total)")
    else:
        repo_map.append("")
        repo_map.append("## Note")
        repo_map.append("- Not a git repo; repo_map is limited.")

    (mem_dir / "repo_map.md").write_text("\n".join(repo_map).rstrip() + "\n", encoding="utf-8")

    # Minimal placeholders:
    for name, content in [
        ("pipelines.md", "# Pipelines\n\n- TODO: threads/queues/callback flow\n"),
        ("contracts.md", "# Contracts\n\n- TODO: IDs/fields/constants/ABI\n"),
        ("gotchas.md", "# Gotchas\n\n- TODO: known pitfalls\n"),
        (
            "perf_guardrails.md",
            "# Perf Guardrails\n\n"
            "- Hotpath: no blocking IO (network/disk/sleep)\n"
            "- Avoid frequent heap allocations/new/std::string concatenation in callbacks\n"
            "- Logging must be rate-limited in hot loops\n"
            "- Prefer SPSC queues or single-thread state machines over global mutex\n",
        ),
    ]:
        p = mem_dir / name
        if not p.exists():
            p.write_text(content, encoding="utf-8")

    return mem_dir


def safe_slug(s: str, *, max_len: int = 60) -> str:
    s = str(s)
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")
    if not s:
        s = "task"
    return s[:max_len]


def print_workorder_summary(data: Dict[str, Any]) -> None:
    repo = data.get("repo") if isinstance(data.get("repo"), dict) else {}
    root = repo.get("root") if isinstance(repo, dict) else None
    topics = data.get("topic")
    mode = data.get("mode")
    status = data.get("status")
    open_q = data.get("open_questions") or []
    if isinstance(open_q, str):
        open_q = [open_q]
    if not isinstance(open_q, list):
        open_q = []

    print("")
    print("=== WorkOrder Draft Summary ===")
    print(f"id: {data.get('id')}")
    print(f"repo.root: {root}")
    print(f"topic: {topics}")
    print(f"mode: {mode}")
    print(f"status: {status}")
    print(f"open_questions: {len(open_q)}")
    for i, q in enumerate(open_q, 1):
        print(f"  [{i}] {q}")
    print("===============================")
    print("")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Project Dev Agent System (MVP): WorkOrder + RepoMemory + Codex exec + Validate")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_spec = sub.add_parser("spec", help="Use Gemini to draft a WorkOrder YAML from free-form task text")
    p_spec.add_argument("--repo", type=Path, required=True)
    p_spec.add_argument("--id", dest="workorder_id", default=f"WO-{_now_ts()}")
    p_spec.add_argument("--task-file", type=Path, default=None)
    p_spec.add_argument("--task", default=None)
    p_spec.add_argument("--out", type=Path, required=True)
    p_spec.add_argument("--gemini-model", default="gemini-3.0-flash")
    p_spec.add_argument("--account-ini", type=Path, default=None, help="Defaults to <autogen_repo_root>/account.ini")
    p_spec.add_argument("--interactive", action="store_true", help="Interactive refine loop using open_questions")
    p_spec.add_argument("--max-rounds", type=int, default=4, help="Max refine rounds in interactive mode")

    p_init = sub.add_parser("init-workorder", help="Write a WorkOrder YAML template")
    p_init.add_argument("--repo", type=Path, required=True)
    p_init.add_argument("--id", dest="workorder_id", default=f"WO-{_now_ts()}")
    p_init.add_argument("--out", type=Path, required=True)

    p_mem = sub.add_parser("memory-refresh", help="Create/update <repo>/docs/agent_memory/* skeleton")
    p_mem.add_argument("--repo", type=Path, required=True)

    p_run = sub.add_parser("run", help="Run execute+validate pipeline from a WorkOrder YAML")
    p_run.add_argument("--workorder", type=Path, required=True)
    p_run.add_argument("--out-dir", type=Path, default=Path("./out/devagent"))
    p_run.add_argument("--codex-model", default=None, help="Optional codex model override (passed to `codex exec --model`)")
    p_run.add_argument("--no-full-auto", action="store_true", help="Do not pass `--full-auto` to codex exec")
    p_run.add_argument("--no-ephemeral", action="store_true", help="Persist codex session files (do not pass --ephemeral)")
    p_run.add_argument("--allow-draft", action="store_true", help="Allow running when WorkOrder.status is not approved")
    p_run.add_argument("--split-by-topic", action="store_true", help="Run codex once per topic (rough topic dispatch)")
    p_run.add_argument(
        "--use-subtasks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If WorkOrder.subtasks is non-empty, execute subtasks (default: true)",
    )
    p_run.add_argument(
        "--llm-static-validate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Gemini static validate (doc/spec vs diff) (default: true)",
    )
    p_run.add_argument(
        "--recap",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Generate recap.md via Gemini based on validate result (default: false)",
    )
    p_run.add_argument("--gemini-model", default="gemini-3.0-flash")
    p_run.add_argument("--account-ini", type=Path, default=None, help="Defaults to <autogen_repo_root>/account.ini")
    p_run.add_argument("--spec-doc", action="append", default=[], help="Extra spec/design doc path for static validate")

    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.cmd == "spec":
        repo = args.repo.expanduser().resolve()
        if args.task_file:
            task_text = args.task_file.read_text(encoding="utf-8", errors="replace")
        elif args.task:
            task_text = str(args.task)
        else:
            print("[FAIL] spec requires --task or --task-file", file=sys.stderr)
            return 2

        # Default account.ini resolves relative to the autogen repo root (this file is under python/samples).
        autogen_repo_root = repo_root = Path(__file__).resolve()
        for candidate in [repo_root, *repo_root.parents]:
            if (candidate / ".git").exists():
                autogen_repo_root = candidate
                break
        account_ini = (args.account_ini or (autogen_repo_root / "account.ini")).resolve()
        api_key = load_gemini_key(account_ini)
        print(f"[INFO] account.ini: {account_ini}")
        print(f"[INFO] gemini key: {_mask_key(api_key)}")
        print(f"[INFO] gemini model: {args.gemini_model}")

        import asyncio

        try:
            data: Dict[str, Any] = asyncio.run(
                gemini_generate_workorder(
                    task_text=task_text,
                    repo_root=repo,
                    workorder_id=args.workorder_id,
                    model=args.gemini_model,
                    api_key=api_key,
                )
            )

            if args.interactive:
                for _round in range(max(1, int(args.max_rounds))):
                    print_workorder_summary(data)
                    open_q = data.get("open_questions") or []
                    if isinstance(open_q, str):
                        open_q = [open_q]
                    if not isinstance(open_q, list) or not open_q:
                        break
                    qa_pairs: List[Tuple[str, str]] = []
                    print("[INPUT] Please answer open questions (empty line to skip a question).")
                    for q in open_q:
                        q = str(q).strip()
                        if not q:
                            continue
                        try:
                            a = input(f"Q: {q}\nA: ").strip()
                        except KeyboardInterrupt:
                            print("\n[ABORT] interactive spec cancelled by user", file=sys.stderr)
                            return 130
                        qa_pairs.append((q, a))
                    data = asyncio.run(
                        gemini_refine_workorder(
                            current_workorder=data,
                            qa_pairs=qa_pairs,
                            model=args.gemini_model,
                            api_key=api_key,
                        )
                    )

                print_workorder_summary(data)
                try:
                    ans = input("Approve this WorkOrder? type 'yes' to approve: ").strip().lower()
                except KeyboardInterrupt:
                    print("\n[ABORT] interactive spec cancelled by user", file=sys.stderr)
                    return 130
                if ans == "yes":
                    data["status"] = "approved"
        except Exception as exc:
            print(f"[FAIL] gemini spec generation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 3

        out_path = args.out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"[OK] wrote WorkOrder: {out_path}")
        return 0

    if args.cmd == "init-workorder":
        repo = args.repo.expanduser().resolve()
        save_workorder_template(args.out.expanduser().resolve(), repo_root=repo, workorder_id=args.workorder_id)
        print(f"[OK] wrote template: {args.out}")
        return 0

    if args.cmd == "memory-refresh":
        repo = args.repo.expanduser().resolve()
        mem_dir = memory_refresh(repo)
        print(f"[OK] memory refreshed: {mem_dir}")
        return 0

    if args.cmd == "run":
        wo = load_workorder(args.workorder.expanduser().resolve())
        repo_root = wo.repo_root

        if not wo.is_approved() and not args.allow_draft:
            print(
                f"[FAIL] WorkOrder.status must be approved (got: {wo.status}). "
                "Re-run `spec --interactive` and approve, or pass --allow-draft.",
                file=sys.stderr,
            )
            return 2

        run_dir = (args.out_dir.expanduser().resolve() / f"{wo.id}_{_now_ts()}").resolve()
        run_dir.mkdir(parents=True, exist_ok=True)

        sandbox = "read-only" if wo.mode == "docs_only" else "workspace-write"

        # Default account.ini resolves relative to the autogen repo root (this file is under python/samples).
        autogen_repo_root = repo_root_probe = Path(__file__).resolve()
        for candidate in [repo_root_probe, *repo_root_probe.parents]:
            if (candidate / ".git").exists():
                autogen_repo_root = candidate
                break
        account_ini = (args.account_ini or (autogen_repo_root / "account.ini")).resolve()
        api_key: str | None = None
        if args.llm_static_validate or args.recap:
            try:
                api_key = load_gemini_key(account_ini)
            except Exception as exc:
                print(f"[WARN] Gemini key not available; LLM steps will be skipped: {type(exc).__name__}: {exc}")
                api_key = None

        codex_results: List[Dict[str, Any]] = []
        codex_last_messages: List[str] = []

        # Phase: Execute (Codex) - optionally split by subtasks/topics.
        subtasks: List[Subtask] = []
        if args.use_subtasks and wo.subtasks_raw():
            subtasks = [Subtask(raw=r, index=i + 1) for i, r in enumerate(wo.subtasks_raw())]
        elif args.split_by_topic and wo.topics:
            for i, t in enumerate(wo.topics, 1):
                subtasks.append(
                    Subtask(
                        raw={
                            "id": f"topic-{t}",
                            "topic": [t],
                            "goal": f"[{t}] {wo.goal}".strip(),
                            "deliverables": wo.deliverables,
                            "acceptance": wo.acceptance,
                        },
                        index=i,
                    )
                )

        if subtasks:
            tasks_dir = run_dir / "subtasks"
            tasks_dir.mkdir(parents=True, exist_ok=True)
            for i, st in enumerate(subtasks, 1):
                st_dir = tasks_dir / f"{i:02}_{safe_slug(st.id)}"
                st_dir.mkdir(parents=True, exist_ok=True)

                card_names = route_memory_cards(st.topics or wo.topics)
                memory_blob, used_paths = read_repo_memory(repo_root, card_names, max_tokens=wo.context_max_tokens)
                (st_dir / "memory_cards_used.json").write_text(
                    json.dumps([str(p) for p in used_paths], ensure_ascii=False, indent=2), encoding="utf-8"
                )

                prompt = render_codex_prompt_for_subtask(wo, st, memory_blob)
                (st_dir / "codex_prompt.txt").write_text(prompt, encoding="utf-8")
                r = run_codex_exec(
                    repo_root=repo_root,
                    prompt=prompt,
                    out_dir=st_dir,
                    sandbox=sandbox,
                    full_auto=not args.no_full_auto,
                    ephemeral=not args.no_ephemeral,
                    model=args.codex_model,
                )
                r["label"] = st.id
                codex_results.append(r)
                if r.get("last_message"):
                    codex_last_messages.append(str(r.get("last_message")))
        else:
            card_names = route_memory_cards(wo.topics)
            memory_blob, used_paths = read_repo_memory(repo_root, card_names, max_tokens=wo.context_max_tokens)
            (run_dir / "memory_cards_used.json").write_text(
                json.dumps([str(p) for p in used_paths], ensure_ascii=False, indent=2), encoding="utf-8"
            )
            prompt = render_codex_prompt(wo, memory_blob)
            (run_dir / "codex_prompt.txt").write_text(prompt, encoding="utf-8")
            r = run_codex_exec(
                repo_root=repo_root,
                prompt=prompt,
                out_dir=run_dir,
                sandbox=sandbox,
                full_auto=not args.no_full_auto,
                ephemeral=not args.no_ephemeral,
                model=args.codex_model,
            )
            r["label"] = "main"
            codex_results.append(r)
            if r.get("last_message"):
                codex_last_messages.append(str(r.get("last_message")))

        (run_dir / "codex_results.json").write_text(
            json.dumps(codex_results, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Phase: Validate (static + compile)
        diff = git_diff(repo_root)
        (run_dir / "git_diff_stat.txt").write_text(diff.get("stat", "") + "\n", encoding="utf-8")
        (run_dir / "git_diff.patch").write_text(diff.get("patch", "") + "\n", encoding="utf-8")

        static_greps = wo.validation_static_greps()
        static_results = run_static_greps(repo_root, static_greps)
        (run_dir / "validate_static_grep.json").write_text(
            json.dumps(static_results, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        compile_cmds = wo.validation_compile_commands()
        compile_results = run_compile_commands(repo_root, compile_cmds)
        (run_dir / "validate_compile.json").write_text(
            json.dumps(compile_results, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        static_validate_llm_md: str | None = None
        if args.llm_static_validate and api_key:
            spec_doc_paths = resolve_spec_doc_paths(repo_root, list(wo.spec_docs) + list(args.spec_doc or []))
            spec_blob, used_spec_docs = read_docs_with_budget(spec_doc_paths, max_chars=80_000)
            (run_dir / "spec_docs_used.json").write_text(
                json.dumps(used_spec_docs, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            import asyncio

            try:
                static_validate_llm_md = asyncio.run(
                    gemini_static_validate_spec_vs_diff(
                        spec_blob=spec_blob,
                        workorder=wo.raw,
                        diff_stat=diff.get("stat") or "",
                        diff_patch=diff.get("patch") or "",
                        codex_last_messages=codex_last_messages,
                        compile_results=compile_results,
                        model=args.gemini_model,
                        api_key=api_key,
                    )
                )
            except Exception as exc:
                static_validate_llm_md = f"(LLM static validate failed: {type(exc).__name__}: {exc})"

            (run_dir / "validate_llm.md").write_text((static_validate_llm_md or "").rstrip() + "\n", encoding="utf-8")
        else:
            (run_dir / "validate_llm.md").write_text("(skipped)\n", encoding="utf-8")

        recap_md: str | None = None
        if args.recap and api_key and static_validate_llm_md:
            import asyncio

            try:
                recap_md = asyncio.run(
                    gemini_generate_recap(
                        workorder=wo.raw,
                        diff_stat=diff.get("stat") or "",
                        static_validate_md=static_validate_llm_md,
                        model=args.gemini_model,
                        api_key=api_key,
                    )
                )
            except Exception as exc:
                recap_md = f"(recap generation failed: {type(exc).__name__}: {exc})"
            (run_dir / "recap.md").write_text((recap_md or "").rstrip() + "\n", encoding="utf-8")
        else:
            (run_dir / "recap.md").write_text("(skipped)\n", encoding="utf-8")

        validate_md = run_dir / "validate.md"
        write_validate_md(
            out_path=validate_md,
            workorder=wo,
            codex_results=codex_results,
            diff=diff,
            static_grep_results=static_results,
            compile_results=compile_results,
            static_validate_llm_md=static_validate_llm_md,
        )

        print(f"[OK] run_dir: {run_dir}")
        print(f"[OK] validate: {validate_md}")
        return 0

    raise AssertionError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
