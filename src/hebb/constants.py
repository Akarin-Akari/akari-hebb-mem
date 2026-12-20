"""Memory partition types and system defaults."""

import sys
from enum import Enum

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:

    class StrEnum(str, Enum):
        """Fallback StrEnum for Python < 3.11."""


class PartitionType(StrEnum):
    HIPPOCAMPUS = "mem_hippocampus"
    SEMANTIC = "mem_semantic"
    EPISODIC = "mem_episodic"
    PREFERENCE = "mem_preference"
    PROCEDURAL = "mem_procedural"
    ENGINEERING = "mem_engineering"
    ENGINEERING_PENDING = "mem_engineering_pending"


ENGINEERING_PARTITIONS = (PartitionType.ENGINEERING.value, PartitionType.ENGINEERING_PENDING.value)
WORKING_PARTITIONS = (PartitionType.HIPPOCAMPUS.value, PartitionType.ENGINEERING_PENDING.value)
DEFAULT_PARTITION = PartitionType.HIPPOCAMPUS

SYSTEM_PARTITIONS: set[PartitionType] = {
    PartitionType.HIPPOCAMPUS,
    PartitionType.SEMANTIC,
    PartitionType.EPISODIC,
    PartitionType.PREFERENCE,
    PartitionType.PROCEDURAL,
    PartitionType.ENGINEERING,
    PartitionType.ENGINEERING_PENDING,
}

DEFAULT_PARTITION_DESCRIPTIONS: dict[PartitionType, str] = {
    PartitionType.HIPPOCAMPUS: "Working memory inbox. New memories arrive here before consolidation.",
    PartitionType.SEMANTIC: "Facts, knowledge, and general world information.",
    PartitionType.EPISODIC: "Experiences, events, and contextual interactions.",
    PartitionType.PREFERENCE: "User preferences, likes, dislikes, and personal settings.",
    PartitionType.ENGINEERING: "Verified or pending-verification project evidence, scoped by repository.",
    PartitionType.ENGINEERING_PENDING: "Local engineering evidence awaiting consolidation.",
    PartitionType.PROCEDURAL: "Skills, how-to knowledge, and learned action patterns.",
}

DEFAULT_PARTITION_NAMES: dict[PartitionType, str] = {
    PartitionType.HIPPOCAMPUS: "Hippocampus",
    PartitionType.SEMANTIC: "Semantic Memory",
    PartitionType.EPISODIC: "Episodic Memory",
    PartitionType.PREFERENCE: "Preference Memory",
    PartitionType.PROCEDURAL: "Procedural Memory",
    PartitionType.ENGINEERING: "Engineering Memory",
    PartitionType.ENGINEERING_PENDING: "Engineering Inbox",
}
