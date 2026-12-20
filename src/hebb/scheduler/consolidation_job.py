"""Consolidation job — periodic batch processing of HIPPOCAMPUS memories."""

from __future__ import annotations

import asyncio
import logging
import os
import shlex
import signal
import subprocess
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx

from hebb.agents.consolidation_agent import ConsolidationAgent, ConsolidationResult
from hebb.agents.llm_client import LLMClient
from hebb.agents.recall_agent import RecallAgent
from hebb.config.settings import Settings
from hebb.constants import WORKING_PARTITIONS
from hebb.embedding.base import EmbeddingProvider
from hebb.graph.knowledge_graph import KnowledgeGraph
from hebb.retrieval.searcher import MemorySearcher
from hebb.storage.base import MemoryStore, PartitionStore

logger = logging.getLogger(__name__)

_LLM_STARTUP_TIMEOUT_S = 90.0
_LLM_SHUTDOWN_TIMEOUT_S = 10.0


async def _is_llm_endpoint_ready(base_url: str, api_key: str | None) -> bool:
    url = f"{base_url.rstrip('/')}/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(url, headers=headers)
            return resp.status_code == 200
    except Exception:
        return False


def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            proc.terminate()
        else:
            os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=_LLM_SHUTDOWN_TIMEOUT_S)
    except Exception:
        try:
            if os.name == "nt":
                proc.kill()
            else:
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=3.0)
        except Exception:
            logger.debug("Failed to force-kill on-demand consolidation LLM", exc_info=True)


@asynccontextmanager
async def _on_demand_consolidation_llm(settings: Settings) -> AsyncIterator[None]:
    """Start a dedicated consolidation LLM only for the duration of this run, then release all RAM."""
    cmd_str = os.environ.get("HEBB_CONSOLIDATION_LLM_CMD", "").strip()
    base_url = (settings.llm_base_url or "").strip()
    if not cmd_str or not base_url:
        yield
        return

    if await _is_llm_endpoint_ready(base_url, settings.llm_api_key):
        logger.info("Consolidation LLM endpoint already active at %s; reusing it", base_url)
        yield
        return

    argv = shlex.split(cmd_str)
    log_out = open("/tmp/hebb-consolidation-llm.log", "ab")
    log_err = open("/tmp/hebb-consolidation-llm.err", "ab")
    proc: subprocess.Popen[bytes] | None = None
    try:
        logger.info("Starting on-demand consolidation LLM: %s", cmd_str)
        proc = subprocess.Popen(
            argv,
            stdout=log_out,
            stderr=log_err,
            start_new_session=(os.name != "nt"),
        )
        deadline = time.monotonic() + _LLM_STARTUP_TIMEOUT_S
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"On-demand consolidation LLM exited early with code {proc.returncode}")
            if await _is_llm_endpoint_ready(base_url, settings.llm_api_key):
                logger.info("On-demand consolidation LLM ready at %s (pid=%d)", base_url, proc.pid)
                break
            await asyncio.sleep(0.5)
        else:
            raise TimeoutError(f"On-demand consolidation LLM at {base_url} did not become ready within {_LLM_STARTUP_TIMEOUT_S}s")
        yield
    finally:
        if proc is not None:
            logger.info("Stopping on-demand consolidation LLM (pid=%d) to release memory", proc.pid)
            await asyncio.to_thread(_terminate_process_group, proc)
        log_out.close()
        log_err.close()


async def run_consolidation(
    memory_store: MemoryStore,
    partition_store: PartitionStore,
    knowledge_graph: KnowledgeGraph,
    embedder: EmbeddingProvider,
    settings: Settings,
    source_partitions: list[str] | None = None,
    keep_partition: bool = False,
) -> list[ConsolidationResult]:
    """Run consolidation for all pending memories.

    Args:
        source_partitions: When given, consolidate each of these partitions
            in turn instead of the global HIPPOCAMPUS working partition. Used
            by per-scenario benchmarks (LongMemEval/ConvoMem) to consolidate
            each isolated scenario partition.
        keep_partition: Forwarded to ``consolidate_batch`` — write consolidated
            memories back into the source partition (preserving per-scenario
            isolation) instead of moving them to a long-term partition.
    """
    if not settings.llm_model:
        logger.info("Skipping consolidation: no llm_model configured")
        return []

    if not source_partitions:
        for partition in WORKING_PARTITIONS:
            items, _ = await memory_store.list(partition_id=partition, limit=1)
            if items:
                break
        else:
            logger.info("Skipping consolidation: no pending memories")
            return []

    async with _on_demand_consolidation_llm(settings):
        llm = LLMClient(settings)
        searcher = MemorySearcher(store=memory_store, embedder=embedder)
        recall_agent = RecallAgent(llm=llm, searcher=searcher)
        agent = ConsolidationAgent(
            llm=llm,
            recall_agent=recall_agent,
            memory_store=memory_store,
            partition_store=partition_store,
            knowledge_graph=knowledge_graph,
            embedder=embedder,
            settings=settings,
        )

        if source_partitions:
            all_results: list[ConsolidationResult] = []
            for idx, partition_id in enumerate(source_partitions, 1):
                rs = await agent.consolidate_batch(
                    concurrency=settings.consolidation_concurrency,
                    source_partition=partition_id,
                    keep_partition=keep_partition,
                )
                all_results.extend(rs)
                if idx % 25 == 0 or idx == len(source_partitions):
                    logger.info(
                        "Per-partition consolidation progress: %d/%d partitions",
                        idx,
                        len(source_partitions),
                    )
        else:
            all_results = await agent.consolidate_batch(concurrency=settings.consolidation_concurrency)

    succeeded = sum(1 for r in all_results if r.success)
    logger.info("Consolidation complete: %d/%d succeeded", succeeded, len(all_results))
    return all_results
