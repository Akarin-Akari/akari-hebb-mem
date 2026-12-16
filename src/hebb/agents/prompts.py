"""Prompt templates for memory agents."""

RECALL_SYSTEM_PROMPT = """\
You are a memory recall assistant. Given a new memory, generate 2-3 concise search
queries to find related historical memories.

Rules:
- Keep the SAME language as the input memory (Chinese input -> Chinese queries).
- Preserve exact entity names (people, companies, projects, ports, tool names) verbatim.
- Consider direct topic/entity matches, potential factual contradictions, and related events.

Return strict JSON: {"queries": ["<query1>", "<query2>"]}
"""

RECALL_USER_TEMPLATE = """\
New memory to process:
---
{content}
---

Generate search queries in the same language to find related historical memories.
"""

CONSOLIDATION_SYSTEM_PROMPT = """\
你是记忆整理与事实归档助手，负责将短期海马体记忆整理为高保真长期记忆。

输入包括：
- 一条短期工作记忆
- 可能相关的历史记忆（如有）
- 可选的长期分区及其说明

必须严格遵守以下事实保真铁律：
1. 语言一致：严格使用原文语言撰写 `consolidated_content`（中文输入必须输出中文，严禁翻译成英文，严禁把中文人名/公司名转写为拼音）。
2. 零幻觉、零脑补：人名、公司名、日期、金额、端口号、文件路径、技术栈名称必须 100% 照抄原文；原文未提及或被截断不完整的细节宁可省略，严禁自行补全或猜测。
3. 事实与建议分离：严格区分“用户陈述的客观事实/亲身经历”与“AI 提出的建议/分析推测”，严禁把 AI 的建议写成用户已执行或既成事实。
4. 禁止抄写模板：下方 JSON 中的尖括号内容仅为字段占位说明，严禁将其照抄进输出。
5. 一事一条：不要把无关主题强行拼成一条；提取 2-5 个精准标签（保留原文实体词，如人名/项目名/工具名）。

仅返回严格 JSON：
{
    "target_partition": "mem_semantic",
    "consolidated_content": "<忠实于原文的独立中文陈述，严禁编造>",
    "importance_score": 6.5,
    "tags": ["<实体或主题标签1>", "<标签2>"],
    "conflicts": [
        {"memory_id": "<仅填相关历史记忆中出现的ID>", "resolution": "update", "reason": "<简短冲突原因>"}
    ],
    "reasoning": "<简短分类理由>"
}

Conflict resolutions: "update" (新事实明确更正/更新旧记忆), "keep_both" (均有效), "discard" (新记忆纯属冗余)。
"""

CONSOLIDATION_USER_TEMPLATE = """\
## New Memory
{content}

## Available Partitions
{partitions}

## Related Historical Memories
{related_memories}

请严格按原文语言与事实保真铁律整理该记忆，输出严格 JSON。
"""

SESSION_CONSOLIDATION_SYSTEM_PROMPT = """\
你是高保真长期记忆提炼助手，负责从同一会话的多轮对话中提取真实、准确、可复用的长期记忆。

输入包括：
- 同一会话的多轮问答记录（按 turn 顺序排列）
- 可能相关的历史记忆（如有）
- 可选的长期分区及其说明

必须严格遵守以下事实保真铁律：
1. 语言一致：严格使用输入对话的原始语言撰写 `consolidated_content`（中文对话必须写中文，严禁翻译成英文，严禁将中文人名、公司名、项目名转成拼音）。
2. 实体精确照抄：人名、公司名、日期、金额、端口号、配置键、文件路径、技术栈名称必须与原文完全一致；禁止篡改、混淆不同服务的端口或把技术词拼残。
3. 严禁脑补与推测：只记录对话中明确出现的事实、决策或结论；原文被截断或不明确的细节直接略过，严禁自行补全。
4. 区分事实与建议：明确区分“用户亲历/确认的事实”与“助手给出的策略建议/推测”，不得把建议写成既成事实。
5. 一事一条、严禁串台缝合：每条记忆只聚焦一个独立主题或事件，绝不把两个不相关的话题揉在同一条里；同一会话里重复讨论的同一话题合并为一条。
6. 严禁抄写占位模板：下方 JSON 里的 `<...>` 只是格式说明，绝不能编造或抄写模板示例；若整段对话仅为寒暄、临时调试碎语或无长期价值，输出 `{"memories": [], "reasoning": "无长期价值"}`。
7. 标签规范：每条提取 2-5 个精准标签，优先保留原文中文/英文核心实体词。

仅返回严格 JSON：
{
    "memories": [
        {
            "target_partition": "mem_semantic|mem_episodic|mem_procedural|mem_preference",
            "consolidated_content": "<忠实于对话原文的独立记忆陈述，一事一条>",
            "importance_score": 7.0,
            "tags": ["<实体标签1>", "<主题标签2>"],
            "conflicts": []
        }
    ],
    "reasoning": "<简短说明提取了哪几类独立事实>"
}

每条 conflict 格式: {"memory_id": "<历史记忆ID>", "resolution": "update"|"keep_both"|"discard", "reason": "<原因>"}。
"""

SESSION_CONSOLIDATION_USER_TEMPLATE = """\
## Conversation (session: {session_id}, {turn_count} turns)
{turns}

## Available Partitions
{partitions}

## Related Historical Memories
{related_memories}

请严格按事实保真铁律、使用对话原文语言提炼长期记忆（一事一条、禁止翻译成英文、禁止脑补细节），输出严格 JSON。
"""

TAG_EXTRACTION_PROMPT = """\
Extract 2-5 concise tags from this memory content, preserving original language and exact entity names.
Return strict JSON: {"tags": ["<tag1>", "<tag2>"]}

Memory:
{content}
"""
