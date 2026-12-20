"""Local recall policy. A working directory alone is never an intent signal."""

from __future__ import annotations

import re

from hebb.constants import ENGINEERING_PARTITIONS, PartitionType
from hebb.models.memory import Memory, MemorySearchResult

_PERSONAL = re.compile(
    r"日记|心情|情绪|难过|压力(?!测试)|焦虑|倾诉|安慰|偏好|性格|人格|人生经历|工作经历|我的习惯|我喜欢|求职|简历|面试|陪我|心烦|情感|家庭|感情|伤心"
    r"|\b(?:diary|feelings?|personal|preferences?|mood|anxious|interview|resume)\b",
    re.I,
)
_HISTORY = re.compile(
    r"(?:项目|仓库|文件|代码|修复|提交|变更|工程|工具调用).{0,8}(?:历史|记录|改了什么|改过哪些)"
    r"|(?:之前|上次|以前).{0,16}(?:修改|修复|改过|排查)|\b(?:git log|file history|project history|changelog)\b",
    re.I,
)
_TASK = re.compile(
    r"排错|排查|报错|调试|修复|重构|编译|构建|部署|回归测试|单元测试|测试失败|依赖冲突|故障|压力测试|运行测试|工具调用|写代码|改代码"
    r"|(?:实现|修改|开发|优化|重跑).{0,12}(?:代码|功能|接口|测试|模块|脚本|服务|项目)"
    r"|\b(?:pytest|debug|bugfix|traceback|refactor|build failed|test failure|fix the|\w+Error)\b"
    r"|[\w-]+\.(?:py|tsx?|jsx?|rs|go|java|toml|sql|cpp|vue)\b",
    re.I,
)
_TECH = re.compile(
    r"软件架构|系统架构|代码|编程|数据库|依赖包|依赖管理|项目依赖|接口|向量检索|技术方案|\b(?:api|sql|python|typescript|sqlite|docker|git)\b",
    re.I,
)


def recall_budget(text: str) -> tuple[int, int, int]:
    """Return personal, procedural and engineering slots per ten prompt hits."""
    if _PERSONAL.search(text):
        return 10, 0, 0
    if _HISTORY.search(text):
        return 1, 1, 8
    if _TASK.search(text):
        return 2, 2, 6
    if _TECH.search(text):
        return 3, 5, 2
    return 10, 0, 0


def is_engineering(memory: Memory) -> bool:
    """Fail closed for legacy records and missing or damaged scope metadata."""
    return (
        memory.source == "engineering"
        or memory.partition_id in ENGINEERING_PARTITIONS
        or getattr(memory.metadata, "engineering_project", None) is not None
    )


def allocate(hits: list[MemorySearchResult], budget: tuple[int, int, int], limit: int) -> list[MemorySearchResult]:
    """Reserve relevant non-project hits. Never backfill empty slots with excess tool evidence."""
    slots = [limit * n // 10 for n in budget]
    # Give small requests a chance to retrieve project history.
    slots[2] = max(1, slots[2]) if budget[2] else 0
    chosen = set()
    spill = []
    for i, hit in enumerate(hits):
        m = hit.memory
        group = 2 if is_engineering(m) else int(m.partition_id == PartitionType.PROCEDURAL)
        if slots[group]:
            chosen.add(i)
            slots[group] -= 1
        elif group != 2:
            spill.append(i)
    chosen.update(spill[: limit - len(chosen)])
    return [r for i, r in enumerate(hits) if i in chosen]
