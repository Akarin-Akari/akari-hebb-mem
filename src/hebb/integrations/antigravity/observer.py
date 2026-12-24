"""Lightweight local-LLM observer layer for Antigravity PreInvocation recall."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from hebb.config.workspace import resolve_workspace

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_MAX_CONTEXT_CHARS = 450
_MAX_PROMPT_CHARS = 300
_MAX_CANDIDATES = 4
_CANDIDATE_PREVIEW_CHARS = 130

VALID_DOMAINS = frozenset(
    {"tech_eng", "work_ant", "legal_leyishou", "career_job", "user_profile", "any"}
)

_DOMAIN_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("legal_leyishou", ("乐宜收", "leyishou", "何一星", "冯泓楷", "冯狗", "lysp", "lys_project", "四箐园")),
    ("work_ant", ("蚂蚁数科", "ant-outsourcing", "中金财富", "中软国际", "青镇", "weekly-report", "周报")),
    ("career_job", ("求职", "面试", "job-", "赋驾", "career-memoirs", "个人回忆", "职业经历", "meijiatuan", "背景调查", "嘟嘟巴士", "高阳通联", "泛翼")),
    ("tech_eng", ("claude-code", "antigravity", "hebb", "codex", "claude-mem", "akari-mem", "nanobot", "goproject", "miao_ai", "hook", "mcp")),
    ("user_profile", ("user-profile", "个人档案")),
)

_COMPATIBLE_DOMAINS: dict[str, frozenset[str]] = {
    "tech_eng": frozenset({"tech_eng", "user_profile", "general"}),
    "legal_leyishou": frozenset({"legal_leyishou", "career_job", "user_profile", "general"}),
    "work_ant": frozenset({"work_ant", "legal_leyishou", "user_profile", "general"}),
    "career_job": frozenset({"career_job", "work_ant", "legal_leyishou", "user_profile", "general"}),
    "user_profile": frozenset({"user_profile", "tech_eng", "work_ant", "career_job", "general"}),
}

_REWRITE_SYSTEM_PROMPT = (
    "你是跨会话记忆检索路由器与改写器。根据近期对话和当前用户输入，严格输出一行JSON：\n"
    "{\"need\":true/false,\"domain\":\"枚举值\",\"query\":\"检索词\"}\n\n"
    "domain 只能选以下之一：\n"
    "- tech_eng: AI Agent、Hebb、Hooks、Claude Code、Antigravity、MCP、编程工具与代码工程\n"
    "- work_ant: 蚂蚁数科外包、中软国际、中金项目、日报周报、考勤加班\n"
    "- legal_leyishou: 前司乐宜收、冯泓楷、仲裁执行与历史案情\n"
    "- career_job: 面试复盘、背调尽调、求职决策、赋驾/过往公司履历\n"
    "- user_profile: 个人档案、邮箱账号、通用偏好\n"
    "- any: 跨多个领域或无法确定\n\n"
    "规则：\n"
    "1) 纯寒暄、确认继续（如“好的”“继续”“先这样”）、或完全自包含无需历史背景时输出 {\"need\":false,\"domain\":\"any\",\"query\":\"\"}；切勿把寒暄误判为 user_profile。\n"
    "2) 只要涉及排查问题/报错定位，或提到“以前/之前/上次/当时”等历史线索，必须输出 need=true，并结合近期对话消解代词后给出具体检索词。\n"
    "3) 严禁保留会跨领域撞车的裸多义词（如“裁决”“同步”“周报”“合同”），必须结合近期对话补全具体系统/项目/实体名（<=45字）。\n"
    "4) 裁决原则：拿不准就 true，检索便宜，由下游把关员终裁。\n"
    "示例：\n"
    "近期聊Hebb记忆过滤 -> 问\"如何提高裁决准确度\" => {\"need\":true,\"domain\":\"tech_eng\",\"query\":\"Hebb-Mind LLM记忆过滤决策层 误召回优化\"}\n"
    "近期聊Hebb定时任务 -> 问\"每天18点同步太慢了\" => {\"need\":true,\"domain\":\"tech_eng\",\"query\":\"Hebb consolidation 18:00定时整理频率\"}\n"
    "近期聊MCP服务 -> 问\"这个报错怎么排查，刚才又超时了\" => {\"need\":true,\"domain\":\"tech_eng\",\"query\":\"Hebb MCP 服务超时报错 排查记录\"}\n"
    "近期无特定上下文 -> 问\"上次提到的那个配置当时是怎么改的\" => {\"need\":true,\"domain\":\"any\",\"query\":\"上次配置修改方案 历史记录\"}\n"
    "近期聊任何话题 -> 问\"好的，继续，先这样\" => {\"need\":false,\"domain\":\"any\",\"query\":\"\"}"
)

_JUDGE_SYSTEM_PROMPT = (
    "你是跨会话记忆注入裁判。请先对齐“当前对话主题”和每条候选的“[domain | proj | tags] 与正文”，再判断是否有直接帮助。\n"
    "绝对禁止仅因字面词汇/时间/动词跨领域撞车而放行！\n"
    "反例（必须拒绝 keep=[]）：\n"
    "- 问“每日18点同步记忆时效” vs “[work_ant] 周报要求18:00后下班” -> 仅“18点”撞词，主题无关 -> []\n"
    "- 问“AI记忆裁决层准确度” vs “[legal_leyishou] 乐宜收仲裁裁决书” -> 仅“裁决”撞词，领域不同 -> []\n\n"
    "只输出严格JSON（最多选2个编号，从1开始）：\n"
    "{\"topic\":\"当前核心主题(<=15字)\",\"checks\":[{\"i\":1,\"same_topic\":true/false,\"helpful\":true/false}],\"keep\":[编号...],\"reason\":\"<=20字理由\"}"
)


@dataclass(frozen=True, slots=True)
class RewriteDecision:
    need_memory: bool
    domain: str
    query: str
    status: str
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class JudgeDecision:
    kept_indices: list[int]
    topic: str
    reason: str
    status: str
    elapsed_ms: float


def _match_domain(text: str) -> str | None:
    low = text.lower()
    for domain, keywords in _DOMAIN_RULES:
        if any(kw in low for kw in keywords):
            return domain
    return None


def infer_memory_domain(mem: dict[str, Any]) -> tuple[str, str]:
    """Derive canonical domain and project label from hebb or ``akari-mem`` fields."""
    meta = mem.get("metadata") or {}
    raw_extra = meta.get("extra")
    extra: dict[str, Any] = raw_extra if isinstance(raw_extra, dict) else {}
    orig_proj = str(
        extra.get("original_project") or mem.get("project") or meta.get("project") or ""
    ).strip()
    raw_tags = mem.get("tags") or []
    if isinstance(raw_tags, str):
        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
    else:
        tags = [str(t).strip() for t in raw_tags if str(t).strip()]
    title = str(mem.get("title") or "").strip()[:100]
    if not title and mem.get("content"):
        title = str(mem.get("content") or "").splitlines()[0][:100]

    if orig_proj:
        hit = _match_domain(orig_proj)
        if hit:
            return hit, orig_proj
    if tags:
        hit = _match_domain(" ".join(tags))
        if hit:
            return hit, orig_proj
    if mem.get("partition_id") == "mem_preference":
        return "user_profile", orig_proj
    if title:
        hit = _match_domain(title)
        if hit:
            return hit, orig_proj
    return "general", orig_proj


def is_domain_compatible(dialog_domain: str, mem: dict[str, Any]) -> bool:
    """Return True unless the memory explicitly belongs to an incompatible domain."""
    if not dialog_domain or dialog_domain == "any":
        return True
    allowed = _COMPATIBLE_DOMAINS.get(dialog_domain)
    if allowed is None:
        return True
    mem_domain, _ = infer_memory_domain(mem)
    return mem_domain in allowed


def _load_llm_endpoint() -> tuple[str, str, str] | None:
    """Read observer LLM settings from ``hebb.json`` (prefers ``observer_llm_*`` over ``llm_*``)."""
    cfg_path = resolve_workspace() / "hebb.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    raw_model = str(cfg.get("observer_llm_model") or cfg.get("llm_model") or "").strip()
    base_url = str(cfg.get("observer_llm_base_url") or cfg.get("llm_base_url") or "").strip().rstrip("/")
    api_key = str(cfg.get("observer_llm_api_key") or cfg.get("llm_api_key") or "mlx").strip()
    if not raw_model or not base_url:
        return None
    model = raw_model[len("openai/") :] if raw_model.startswith("openai/") else raw_model
    return base_url, model, api_key


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    match = _JSON_OBJ_RE.search(cleaned)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _call_observer_llm(
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int,
    timeout: float,
) -> tuple[dict[str, Any] | None, str, float]:
    endpoint = _load_llm_endpoint()
    if endpoint is None:
        return None, "unconfigured", 0.0
    base_url, model, api_key = endpoint
    started = time.monotonic()
    try:
        with httpx.Client(trust_env=False) as client:
            resp = client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                },
                timeout=timeout,
            )
        resp.raise_for_status()
        data = resp.json()
        content = str(data["choices"][0]["message"]["content"] or "")
    except httpx.TimeoutException:
        return None, "timeout", round((time.monotonic() - started) * 1000, 1)
    except Exception:
        return None, "error", round((time.monotonic() - started) * 1000, 1)

    elapsed_ms = round((time.monotonic() - started) * 1000, 1)
    parsed = _extract_json_obj(content)
    if parsed is None:
        return None, "bad_json", elapsed_ms
    return parsed, "ok", elapsed_ms


def rewrite_query(context: str, prompt: str, *, timeout: float = 20.0) -> RewriteDecision:
    """Resolve coreferences, classify dialog domain, and rewrite into a sharp memory query."""
    parts: list[str] = []
    if context.strip():
        parts.append(f"近期对话：\n{context.strip()[:_MAX_CONTEXT_CHARS]}")
    parts.append(f"当前用户输入：{prompt.strip()[:_MAX_PROMPT_CHARS]}")

    parsed, status, elapsed_ms = _call_observer_llm(
        _REWRITE_SYSTEM_PROMPT,
        "\n".join(parts),
        max_tokens=110,
        timeout=timeout,
    )
    if parsed is None:
        return RewriteDecision(need_memory=False, domain="any", query="", status=status, elapsed_ms=elapsed_ms)

    need = bool(parsed.get("need", True))
    domain = str(parsed.get("domain") or "any").strip()
    if domain not in VALID_DOMAINS:
        domain = "any"
    rewritten = str(parsed.get("query") or "").strip()
    if need and not rewritten:
        rewritten = prompt.strip()[:_MAX_PROMPT_CHARS]
    return RewriteDecision(need_memory=need, domain=domain, query=rewritten, status="ok", elapsed_ms=elapsed_ms)


def judge_memories(
    context: str,
    prompt: str,
    candidates: list[dict[str, Any]],
    *,
    max_keep: int = 2,
    timeout: float = 20.0,
) -> JudgeDecision:
    """Filter candidates via domain alignment + utility self-check; returns 0-based kept indices."""
    subset = candidates[:_MAX_CANDIDATES]
    if not subset:
        return JudgeDecision(kept_indices=[], topic="", reason="无候选", status="empty", elapsed_ms=0.0)

    cand_lines: list[str] = []
    for idx, item in enumerate(subset, start=1):
        mem = item.get("memory") or {}
        mem_domain, orig_proj = infer_memory_domain(mem)
        tags = [str(t) for t in (mem.get("tags") or [])[:3] if str(t).strip()]
        meta_parts = [mem_domain]
        if orig_proj:
            meta_parts.append(f"proj={orig_proj}")
        if tags:
            meta_parts.append("tags=" + ",".join(tags))
        try:
            score = float(item.get("score", 0) or 0)
        except (TypeError, ValueError):
            score = 0.0
        preview = re.sub(r"\s+", " ", str(mem.get("content") or "")).strip()[:_CANDIDATE_PREVIEW_CHARS]
        cand_lines.append(f"{idx}. [{' | '.join(meta_parts)}] (score={score:.2f}) {preview}")

    user_parts: list[str] = []
    if context.strip():
        user_parts.append(f"近期对话：\n{context.strip()[:_MAX_CONTEXT_CHARS]}")
    user_parts.append(f"当前问题：{prompt.strip()[:_MAX_PROMPT_CHARS]}")
    user_parts.append("候选记忆：\n" + "\n".join(cand_lines))

    parsed, status, elapsed_ms = _call_observer_llm(
        _JUDGE_SYSTEM_PROMPT,
        "\n".join(user_parts),
        max_tokens=140,
        timeout=timeout,
    )
    if parsed is None:
        return JudgeDecision(kept_indices=[], topic="", reason="", status=status, elapsed_ms=elapsed_ms)

    check_map: dict[int, tuple[bool | None, bool | None]] = {}
    if isinstance(parsed.get("checks"), list):
        for chk in parsed["checks"]:
            if not isinstance(chk, dict):
                continue
            raw_i = chk.get("i")
            if raw_i is None:
                continue
            try:
                cid = int(raw_i)
            except (TypeError, ValueError):
                continue
            same_t = chk.get("same_topic") if isinstance(chk.get("same_topic"), bool) else None
            helpful = chk.get("helpful") if isinstance(chk.get("helpful"), bool) else None
            check_map[cid] = (same_t, helpful)

    kept: list[int] = []
    raw_keep = parsed.get("keep")
    if isinstance(raw_keep, list):
        for entry in raw_keep:
            try:
                one_based = int(entry)
            except (TypeError, ValueError):
                continue
            zero_based = one_based - 1
            if not (0 <= zero_based < len(subset)) or zero_based in kept:
                continue
            same_t, helpful = check_map.get(one_based, (None, None))
            if same_t is False or helpful is False:
                continue
            kept.append(zero_based)
            if len(kept) >= max_keep:
                break

    topic = str(parsed.get("topic") or "").strip()[:40]
    reason = str(parsed.get("reason") or "").strip()[:60]
    return JudgeDecision(kept_indices=kept, topic=topic, reason=reason, status="ok", elapsed_ms=elapsed_ms)
