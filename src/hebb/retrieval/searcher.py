"""Memory search orchestrator — hybrid vector + keyword + graph retrieval."""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Callable
from datetime import datetime, timezone

from hebb.constants import ENGINEERING_PARTITIONS, PartitionType
from hebb.embedding.base import EmbeddingProvider
from hebb.graph.knowledge_graph import KnowledgeGraph
from hebb.models.memory import Memory, MemoryQuery, MemorySearchResult, SearchResponse
from hebb.retrieval.domains import allocate, is_engineering, recall_budget
from hebb.retrieval.keyword_rank import blend_keyword_rank
from hebb.retrieval.lexical_relevance import (
    build_lexical_query,
    cjk_surface_tokens,
    lexical_relevance,
    make_idf,
    query_surface_tokens,
)
from hebb.retrieval.lexical_signals import extract_query_signals, lexical_boost
from hebb.retrieval.query_sanitizer import sanitize_query
from hebb.retrieval.rerank import Reranker
from hebb.retrieval.scorer import (
    compute_composite_score,
    compute_importance_score,
    compute_recency_score,
)
from hebb.retrieval.temporal_boost import parse_query_dates, temporal_boost
from hebb.storage.base import MemoryStore

logger = logging.getLogger(__name__)

# Recency decay base for ``score = decay ** hours`` (0.693 ≈ a 1-day half-life
# for the recency signal). This is the SEARCH-path recency weighting and is
# independent of the forgetting model. A module constant (not a Settings field,
# per INT-8): the searcher has no Settings handle, and recency weight is already
# tunable per-query via ``weight_recency``. The previous silent 0.99 baked in a
# near-flat decay.
_RECENCY_DECAY_FACTOR = 0.693

# Explicit raw-score filtering lives on a MIXED scale after rerank: reranked pool entries
# carry the cross-encoder *sigmoid* relevance while the tail keeps the calibrated
# composite. The two are not comparable — a genuinely relevant short memory often
# scores a bge sigmoid well below a 0.8 *composite* floor (the cross-encoder is
# conservative on terse text), so a uniform 0.8 silently empties strict-recall
# results on the hook + MCP surfaces. We translate the composite floor to a
# rerank-scale floor with this ratio: a relevant cross-encoder hit clears ~0.5
# sigmoid, so a 0.8 composite floor maps to a 0.5 sigmoid floor (0.8 * 0.625).
_RERANK_FLOOR_RATIO = 0.625


class MemorySearcher:
    """Orchestrates hybrid retrieval: vector + keyword + graph, then scoring.

    Three-path parallel recall:
        1. Vector path  — embedding cosine/L2 similarity
        2. Keyword path — FTS5 (SQLite) / tsvector (PostgreSQL)
        3. Graph path   — query → match tags → expand neighbors → collect memory_ids

    Post-expansion:
        After scoring, extract tags from top results, expand via graph,
        and return additional related memories.
    """

    def __init__(
        self,
        store: MemoryStore,
        embedder: EmbeddingProvider,
        graph: KnowledgeGraph | None = None,
        reranker: Reranker | None = None,
        *,
        vector_search_enabled: bool = True,
        keyword_search_enabled: bool = True,
        graph_search_enabled: bool = True,
        lexical_boost_enabled: bool = True,
        temporal_boost_enabled: bool = True,
        graph_expansion_enabled: bool = True,
        keyword_blend_enabled: bool = True,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.graph = graph
        self.reranker = reranker
        # Pipeline toggles — each defaults True so callers that don't
        # opt-in to ablation get the current behaviour bit-for-bit.
        self.vector_search_enabled = vector_search_enabled
        self.keyword_search_enabled = keyword_search_enabled
        self.graph_search_enabled = graph_search_enabled
        self.lexical_boost_enabled = lexical_boost_enabled
        self.temporal_boost_enabled = temporal_boost_enabled
        self.graph_expansion_enabled = graph_expansion_enabled
        # Blend re-rank the keyword channel (BM25 × coverage/proximity) — lifts
        # its intrinsic top-1/top-k so it stands on its own (and feeds RRF a
        # better rank) without depending on the cross-encoder reranker.
        self.keyword_blend_enabled = keyword_blend_enabled

    async def _diverse_hits(self, hits: list[MemorySearchResult], limit: int) -> list[MemorySearchResult]:
        """Keep the best representative per cluster without altering stored evidence."""
        load_vectors = getattr(self.store, "normalized_vectors", None)
        vectors = await load_vectors([r.memory.id for r in hits]) if load_vectors and len(hits) > 1 else {}
        seen: set[str] = set()
        selected: list[MemorySearchResult] = []
        for hit in hits:
            text = f"{is_engineering(hit.memory)}:" + " ".join(hit.memory.content.split())
            if text in seen:
                continue
            vector = vectors.get(hit.memory.id)
            if vector is not None and any(
                other.memory.id in vectors
                and other.memory.partition_id == hit.memory.partition_id
                and vector @ vectors[other.memory.id] >= 0.87
                for other in selected
            ):
                continue
            seen.add(text)
            selected.append(hit)
            if len(selected) == limit:
                break
        return selected

    async def search(self, query: MemoryQuery) -> SearchResponse:
        # Sanitize LLM-generated queries (XML tags, tool artifacts, etc.)
        sanitized = sanitize_query(query.query)
        if sanitized != query.query:
            query = query.model_copy(update={"query": sanitized})

        budget = recall_budget(query.query)
        project = query.engineering_project if budget[2] else None
        # Scope KNN and FTS before LIMIT. Keep a single embedding and reranking pass.
        scopes = getattr(self.store, "recall_partitions", None)
        available = await scopes() if scopes else None
        groups: list[list[str]] = []
        evidence: list[str] = []
        if available:
            requested = query.partition_ids or available
            general = [p for p in requested if p not in ENGINEERING_PARTITIONS]
            evidence = [p for p in requested if p in ENGINEERING_PARTITIONS and project]
            if not general and not evidence:
                return SearchResponse(results=[], related=[])
            query = query.model_copy(update={"partition_ids": general or evidence})
            if evidence:
                groups = [g for g in (
                    [p for p in general if p != PartitionType.PROCEDURAL],
                    [p for p in general if p == PartitionType.PROCEDURAL],
                    evidence,
                ) if g]

        now = datetime.now(timezone.utc)
        # Overfetch generously so RRF has long ranked lists to merge across.
        # When rerank is enabled, ensure the candidate pool is at least as
        # deep as what rerank scores — otherwise rerank can't recover an
        # answer that never made it past the recall phase.
        rerank_top_n = self.reranker.top_n if self.reranker is not None else 0
        overfetch = max(query.top_k * 6, rerank_top_n, 30)

        # === Phase 1: Three-path parallel recall ===
        # Each path is independently toggleable. Disabled paths return
        # an empty ranked list so RRF merges over only the enabled
        # channels. All three paths return list[tuple[Memory, float]].
        async def _empty_ranked() -> list[tuple[Memory, float]]:
            return []

        async def scoped(vector: bool) -> list[tuple[Memory, float]]:
            if not groups:
                search = self._vector_search if vector else self._keyword_search
                return await search(query.query, overfetch, query.partition_ids)
            embedding = await self._query_vector(query.query) if vector else []
            if vector and not embedding:
                return []
            channels = []
            for group in groups:
                options = {"project": project} if group[0] in ENGINEERING_PARTITIONS else {}
                if vector:
                    hits = await self.store.search_by_vector(embedding, overfetch, group, **options)
                else:
                    hits = await self.store.search_by_keyword(query.query, overfetch, group, **options)
                    if self.keyword_blend_enabled and len(hits) > 1:
                        hits = blend_keyword_rank(query.query, hits)
                channels.append(hits)
            # Interleave ranks so no domain always starts behind another domain's entire list.
            return [rows[i] for i in range(max(map(len, channels))) for rows in channels if i < len(rows)]

        vec_task = scoped(True) if self.vector_search_enabled else _empty_ranked()
        kw_task = scoped(False) if self.keyword_search_enabled else _empty_ranked()
        graph_task = (
            self._graph_search(query.query, overfetch, query.partition_ids)
            if self.graph_search_enabled
            else _empty_ranked()
        )
        vec_results, kw_results, graph_results = await asyncio.gather(vec_task, kw_task, graph_task)

        # Reciprocal Rank Fusion across the three retrieval channels.
        # Each channel contributes 1/(k+rank) to a memory's relevance, so a
        # document hit by multiple channels accumulates a higher score than
        # one that only tops a single channel — strictly better than the
        # previous max() merge when keyword and vector signals disagree.
        merged = self._fuse_rrf(vec_results, kw_results, graph_results)

        # Parse query once for date anchors used by the temporal boost
        # below. Reference for relative phrases is "today" — for
        # historical replay we trust the absolute anchors only.
        query_dates = parse_query_dates(query.query, reference=now.date())

        # Semantic similarity per candidate, keyed by id. The vector channel
        # now returns *true* cosine in [0, 1] (unrelated docs ≈ 0), so it can
        # serve directly as a calibrated semantic relevance.
        sem_sims: dict[str, float] = {mem.id: sim for mem, sim in vec_results}

        # Absolute keyword relevance comparator: IDF-weighted coverage + proximity
        # in [0, 1], computed per (query, content) — on the same scale as the
        # vector cosine, so the two channels are directly comparable (the
        # "类比关系") and the min_score floor means the same thing for both.
        # Parsed once; ``lexical_relevance`` is applied per candidate below.
        #
        # Wire IDF through so the "Σ idf·matched / Σ idf" contract is honoured:
        # without it every term weighs 1.0 and the calibrated score degenerates
        # to plain coverage, so a doc sharing only generic words reads as
        # relevant as one with the query's rare discriminating term — and the
        # strict floor then reads an uncalibrated number. Fetch the corpus DF for
        # the query's surface tokens (FTS/tsvector stem them the same way) and
        # build a ``token -> idf`` weighter scoped to the same partitions recall
        # ran over.
        idf = await self._build_idf(query.query, query.partition_ids)
        lexical_query = build_lexical_query(query.query, idf)

        # Surface-overlap signals for the *ranking* nudge (unchanged from the
        # tuned hybrid stack): a small multiplicative lift on the RRF relevance
        # so lexically-matching candidates rank a touch higher. This affects
        # ORDER only — the calibrated relevance below is what callers see and
        # what the min_score floor reads.
        query_signals = extract_query_signals(query.query)

        # Tag filter + scoring. We keep two scores per candidate:
        #   * rank_score — the RRF-fusion composite (recall-tuned, carries the
        #     keyword channel's blend-improved rank), used to ORDER results and
        #     feed rerank.
        #   * display score / relevance_score — ``max(keyword_blend, cosine)``,
        #     each channel on a [0, 1] scale, so the keyword score is directly
        #     comparable to the vector score (the "类比关系" the caller and the
        #     min_score floor need). This is the VALUE, not the order.
        scored: list[tuple[float, MemorySearchResult]] = []
        def visible(memory: Memory) -> bool:
            if not is_engineering(memory):
                return True
            return bool(
                project
                and project == getattr(memory.metadata, "engineering_project", None)
                and memory.source == "engineering"
                and memory.partition_id in evidence
            )

        for memory, rrf_relevance in merged.values():
            if not visible(memory):
                continue
            if query.tags and not set(query.tags).intersection(memory.tags):
                continue

            recency = compute_recency_score(memory.last_accessed_at, now, _RECENCY_DECAY_FACTOR)
            importance_norm = compute_importance_score(memory.importance_score)

            # Per-channel [0, 1] relevance VALUE: absolute keyword coverage and
            # semantic cosine. MAX — a doc strongly matched by EITHER channel
            # reads as relevant, both on the same scale (comparable without a
            # reranker, and the 0.8 floor means the same for each).
            lex_rel = lexical_relevance(lexical_query, memory.content)
            sem_rel = sem_sims.get(memory.id, 0.0)
            calibrated = max(lex_rel, sem_rel)

            # ORDERING stays on the recall-tuned RRF rank (with the surface-
            # overlap nudge): the keyword channel feeds RRF its blend-improved
            # rank, so RRF already carries the keyword top-1 gain, and RRF's
            # rank order is more robust than ordering by the calibrated value
            # (which, ordered directly, regressed LoCoMo via the turn-window
            # interaction). Scoring is the calibrated value; ordering is RRF.
            rank_relevance = rrf_relevance
            if self.lexical_boost_enabled and not query_signals.is_empty:
                rank_relevance = min(1.0, rank_relevance * lexical_boost(query_signals, memory.content))

            rank_score = compute_composite_score(
                recency=recency,
                importance=importance_norm,
                relevance=rank_relevance,
                weight_recency=query.weight_recency,
                weight_importance=query.weight_importance,
                weight_relevance=query.weight_relevance,
            )
            disp_score = compute_composite_score(
                recency=recency,
                importance=importance_norm,
                relevance=calibrated,
                weight_recency=query.weight_recency,
                weight_importance=query.weight_importance,
                weight_relevance=query.weight_relevance,
            )

            # Date proximity boost: when the query names "August 2023" or
            # "last week", up-weight candidates whose metadata.timestamp
            # falls in that window. Applied to both scores so date matches
            # rank higher *and* read as more relevant; capped at 1.0.
            if self.temporal_boost_enabled and query_dates:
                ts = memory.metadata.model_dump().get("timestamp")
                boost = temporal_boost(str(ts) if ts else None, query_dates)
                if boost > 0:
                    rank_score = min(1.0, rank_score * (1.0 + boost))
                    disp_score = min(1.0, disp_score * (1.0 + boost))

            scored.append(
                (
                    rank_score,
                    MemorySearchResult(
                        memory=memory,
                        score=disp_score,
                        recency_score=recency,
                        importance_score_normalized=importance_norm,
                        relevance_score=calibrated,
                    ),
                )
            )

        # Order by the recall-tuned RRF rank (carries the keyword channel's
        # blend-improved rank); the calibrated max-channel score is the value.
        scored.sort(key=lambda rs: rs[0], reverse=True)
        results: list[MemorySearchResult] = [r for _, r in scored]

        # Apply strict-recall relevance floor BEFORE cross-encoder reranking.
        # Both pool and tail live on the same calibrated [0, 1] scale here,
        # preventing conservative cross-encoder sigmoids (e.g. bge-reranker-v2-m3
        # on multi-term Chinese queries) from dropping the true top-30 hits
        # while letting un-reranked tail items slip through. Also require a
        # minimum pure relevance floor so high importance/recency alone cannot
        # pass completely unrelated queries; conversely allow strong pure
        # relevance to pass even when recency has decayed on older memories.
        if query.min_score > 0.0:
            rel_floor = query.min_score * 0.5
            results = [
                r
                for r in results
                if (r.score >= query.min_score or r.relevance_score >= query.min_score)
                and r.relevance_score >= rel_floor
            ]

        # === Phase 1.6: cross-encoder rerank (optional) ===
        if self.reranker is not None and results:
            pool = results[: self.reranker.top_n]
            if query.strict_recall and groups and any(is_engineering(r.memory) for r in results):
                pool = allocate(results, budget, self.reranker.top_n)
            tail = results[self.reranker.top_n :]
            rerank_scores: list[float] | None = None
            try:
                rerank_scores = await self.reranker.score(query.query, [r.memory.content for r in pool])
            except Exception:
                logger.warning("Reranker scoring failed; degrading to pre-rerank hybrid scores", exc_info=True)
                rerank_scores = None
            if rerank_scores is not None:
                log_norm = math.log1p(40.0)
                for r, raw_s in zip(pool, rerank_scores, strict=False):
                    raw_val = max(0.0, float(raw_s))
                    pre_score = r.score
                    rerank_signal = min(1.0, math.log1p(raw_val * 40.0) / log_norm)
                    # Keep the raw cross-encoder sigmoid on relevance_score so downstream
                    # callers (e.g. hooks) can enforce an absolute relevance threshold.
                    r.relevance_score = raw_val
                    r.score = min(1.0, 0.65 * rerank_signal + 0.35 * pre_score)
                if query.strict_recall:
                    # Unscored tail entries cannot pass a post-rerank gate.
                    results = sorted(pool[: len(rerank_scores)], key=lambda r: r.score, reverse=True)
                elif query.min_score:
                    # Explicit raw rerank queries use the sigmoid scale.
                    for r in pool:
                        r.score = r.relevance_score
                    results = (
                        sorted(
                            (r for r in pool if r.score >= query.min_score * _RERANK_FLOOR_RATIO),
                            key=lambda r: r.score,
                            reverse=True,
                        )
                        + tail
                    )
                else:
                    results = sorted(pool, key=lambda r: r.score, reverse=True) + tail

        if query.strict_recall:
            qualified = [r for r in results if r.score >= query.final_min_score]
            if groups and any(is_engineering(r.memory) for r in qualified):
                # Hooks over-fetch 20-100 but inject at most ten. Apply quotas to the real window.
                results = await self._diverse_hits(qualified, len(qualified))
                results = allocate(results, budget, min(query.top_k, 10))
            else:
                results = await self._diverse_hits(qualified, query.top_k)

        top_results = results[: query.top_k]
        top_ids = {r.memory.id for r in top_results}

        # === Phase 2a: Turn-window expansion ===
        # Pull adjacent turns from the same session for each hit. The
        # context window is the cheapest way to recover multi-hop facts
        # that span 2–3 consecutive utterances ("home country" + "Sweden",
        # "I read a book" + "by Tom Oliver").
        turn_neighbours: list[Memory] = []
        if query.prev_turns > 0 or query.next_turns > 0:
            turn_neighbours = await self._expand_turn_window(
                top_results,
                prev_turns=query.prev_turns,
                next_turns=query.next_turns,
                exclude_ids=top_ids,
            )

        # === Phase 2b: Post-expansion via graph ===
        if self.graph_expansion_enabled:
            exclude_for_graph = top_ids | {m.id for m in turn_neighbours}
            graph_related = await self._graph_expand_from_results(top_results, exclude_ids=exclude_for_graph, limit=5)
        else:
            graph_related = []

        related: list[Memory] = [*turn_neighbours, *graph_related]
        # Never add unranked tool evidence through adjacent turns or graph expansion.
        return SearchResponse(results=top_results, related=[m for m in related if not is_engineering(m)])

    # ------------------------------------------------------------------
    # Turn-window expansion
    # ------------------------------------------------------------------

    async def _expand_turn_window(
        self,
        results: list[MemorySearchResult],
        *,
        prev_turns: int,
        next_turns: int,
        exclude_ids: set[str],
    ) -> list[Memory]:
        """For each hit with session_id+turn metadata, fetch the
        surrounding ±N turns from the same session/partition.

        Deduplicates across hits so a memory adjacent to two different
        top-k results only surfaces once.
        """
        if not results:
            return []

        seen_ids: set[str] = set(exclude_ids)
        out: list[Memory] = []

        for r in results:
            md = r.memory.metadata.model_dump()
            session_id = md.get("session_id")
            if not session_id:
                continue

            # The hit's turn anchor: either `turn` (per-utterance) or
            # the span of `turn_pair` (per-turn-pair summary).
            anchors: list[int] = []
            if isinstance(md.get("turn"), int):
                anchors.append(int(md["turn"]))
            pair = md.get("turn_pair") or []
            if isinstance(pair, list):
                anchors.extend(int(t) for t in pair if isinstance(t, int))
            if not anchors:
                continue

            anchor_min, anchor_max = min(anchors), max(anchors)
            window_min = anchor_min - prev_turns
            window_max = anchor_max + next_turns

            neighbours = await self.store.get_turn_neighbors(
                partition_id=r.memory.partition_id,
                session_id=str(session_id),
                turn_min=window_min,
                turn_max=window_max,
                exclude_ids=list(seen_ids),
            )
            for n in neighbours:
                if n.id in seen_ids:
                    continue
                seen_ids.add(n.id)
                out.append(n)

        return out

    # ------------------------------------------------------------------
    # Fusion
    # ------------------------------------------------------------------

    @staticmethod
    def _fuse_rrf(
        *ranked_lists: list[tuple[Memory, float]],
        k: int = 60,
    ) -> dict[str, tuple[Memory, float]]:
        """Reciprocal Rank Fusion of multiple ranked retrieval lists.

        Args:
            ranked_lists: One list per retrieval channel, each already
                sorted by that channel's own score (highest first).
            k: Standard RRF dampening constant. Larger ``k`` flattens the
                contribution gap between top ranks; 60 is the value from the
                original RRF paper and balances precision with diversity.

        Returns:
            ``{memory_id: (Memory, fused_score)}`` where ``fused_score`` is
            the sum of ``1 / (k + rank_in_channel)`` contributions, capped
            at ``1.0`` so downstream composite scoring stays in ``[0, 1]``.
        """
        merged: dict[str, tuple[Memory, float]] = {}
        for ranked in ranked_lists:
            for rank, (memory, _channel_score) in enumerate(ranked):
                contribution = 1.0 / (k + rank + 1)
                if memory.id in merged:
                    existing_mem, existing_score = merged[memory.id]
                    merged[memory.id] = (existing_mem, existing_score + contribution)
                else:
                    merged[memory.id] = (memory, contribution)

        # Normalise into [0, 1] so the composite scorer (which mixes
        # relevance with recency/importance — all already in [0, 1]) keeps
        # comparable units. Max possible per memory is bounded by the number
        # of channels: 3 * 1/(k+1).
        max_per_hit = 3.0 / (k + 1)
        return {mid: (mem, min(score / max_per_hit, 1.0)) for mid, (mem, score) in merged.items()}

    # ------------------------------------------------------------------
    # Path 1: Vector retrieval
    # ------------------------------------------------------------------

    async def _query_vector(self, query_text: str) -> list[float]:
        """Compute a query embedding, preferring ``embed_query`` when available.

        Providers such as :class:`~hebb.embedding.knowledge.KnowledgeEmbedder`
        expose a fail-open ``embed_query`` method that returns ``[]`` when the
        sidecar is unreachable, allowing callers to fall back to pure FTS5
        keyword search without raising.

        Args:
            query_text: Query string to embed.

        Returns:
            Query vector, or ``[]`` when embedding is unavailable.
        """
        embed_query = getattr(self.embedder, "embed_query", None)
        if callable(embed_query):
            vector = await embed_query(query_text)
        else:
            vector = await self.embedder.embed(query_text)
        return list(vector) if vector else []

    async def _vector_search(
        self, query: str, top_k: int, partition_ids: list[str] | None
    ) -> list[tuple[Memory, float]]:
        embedding = await self._query_vector(query)
        if not embedding:
            return []
        return await self.store.search_by_vector(
            query_embedding=embedding,
            top_k=top_k,
            partition_ids=partition_ids,
        )

    # ------------------------------------------------------------------
    # Path 2: Keyword retrieval (FTS5 / tsvector)
    # ------------------------------------------------------------------

    async def _keyword_search(
        self, query: str, top_k: int, partition_ids: list[str] | None
    ) -> list[tuple[Memory, float]]:
        candidates = await self.store.search_by_keyword(
            query=query,
            top_k=top_k,
            partition_ids=partition_ids,
        )
        # Blend re-rank: BM25 magnitude × query-term coverage/proximity. Lifts
        # the keyword channel's intrinsic top-1/top-k (the channel is
        # ranking-limited — the right doc is in-pool but BM25 ranks it low).
        # Cheap (no DB round-trips). The improved order feeds RRF.
        if self.keyword_blend_enabled and len(candidates) > 1:
            candidates = blend_keyword_rank(query, candidates)
        return candidates

    # ------------------------------------------------------------------
    # IDF weighting for calibrated lexical relevance
    # ------------------------------------------------------------------

    async def _build_idf(self, query: str, partition_ids: list[str] | None) -> Callable[[str], float] | None:
        """Build a ``token -> idf`` weighter from corpus document frequencies.

        Looks up the corpus DF of the query's surface tokens (English content
        terms + CJK bigrams, the same forms :func:`build_lexical_query` weights)
        scoped to the searched partitions, then builds an IDF callable so the
        calibrated relevance honours its "Σ idf·matched / Σ idf" contract. Rare,
        discriminating terms dominate; generic shared words barely move the score.

        Args:
            query: Raw user query.
            partition_ids: Partition scope for the DF / corpus-size counts —
                matched to the partitions recall ran over.

        Returns:
            A ``token -> idf`` callable, or ``None`` when the corpus is empty or
            the query has no DF-eligible tokens (callers then fall back to plain
            coverage with every term weighing 1.0).
        """
        surface = [*query_surface_tokens(query), *cjk_surface_tokens(query)]
        if not surface:
            return None
        total_docs = await self.store.corpus_size(partition_ids)
        if total_docs <= 0:
            return None
        doc_freqs = await self.store.keyword_doc_freqs(surface, partition_ids)
        return make_idf(doc_freqs, total_docs)

    # ------------------------------------------------------------------
    # Path 3: Graph retrieval (query → match tags → expand → memories)
    # ------------------------------------------------------------------

    async def _graph_search(
        self, query: str, top_k: int, partition_ids: list[str] | None = None
    ) -> list[tuple[Memory, float]]:
        """Match query words against graph tags, expand 1 hop, collect memories.

        Args:
            query: Raw user query; matched against graph tags.
            top_k: Max memories to return.
            partition_ids: When set, drop memories whose ``partition_id`` is not
                in this set — mirroring the vector/keyword channel contract. The
                graph index is global (no partition column), so we fetch then
                filter; results outside the requested partitions are discarded.

        Returns:
            ``[(Memory, similarity)]`` for in-partition memories reachable from
            tags matching the query.
        """
        if not self.graph:
            return []

        # Find tags matching query keywords
        matched_tags = self.graph.search_tags(query)
        if not matched_tags:
            return []

        # Collect memory_ids with deterministic relevance scores:
        # direct tag matches weigh strongly (discounted for overly broad tags),
        # while 1-hop neighbors skip large hub tags (> 30 memories) so a single
        # generic tag like "job-search" does not flood the candidate pool.
        mem_scores: dict[str, float] = {}
        for tag in matched_tags:
            tag_specificity = 1.0 / (1.0 + 0.05 * len(tag.memory_ids))
            for mid in tag.memory_ids:
                mem_scores[mid] = mem_scores.get(mid, 0.0) + tag_specificity

            neighbors = self.graph.query_neighbors(tag.id, depth=1)
            for neighbor_node in neighbors.nodes:
                if neighbor_node.id == tag.id or len(neighbor_node.memory_ids) > 30:
                    continue
                neighbor_weight = 0.25 / (1.0 + 0.1 * len(neighbor_node.memory_ids))
                for mid in neighbor_node.memory_ids:
                    mem_scores[mid] = mem_scores.get(mid, 0.0) + neighbor_weight

        if not mem_scores:
            return []

        ranked_mids = sorted(mem_scores.items(), key=lambda item: (-item[1], item[0]))
        max_score = ranked_mids[0][1] or 1.0

        # The graph is partition-agnostic, so honour the query's partition scope
        # by filtering after fetch — same contract the vector/keyword channels
        # enforce at the store layer. Without this the graph channel leaks
        # cross-partition memories into a partition-scoped search.
        partition_set = set(partition_ids) if partition_ids else None

        # Fetch actual memories in ranked order and assign normalized relevance
        results: list[tuple[Memory, float]] = []
        for mid, raw_score in ranked_mids:
            memory = await self.store.get(mid)
            if not memory:
                continue
            if partition_set is not None and memory.partition_id not in partition_set:
                continue
            similarity = min(0.35 + 0.55 * (raw_score / max_score), 0.9)
            results.append((memory, similarity))
            if len(results) >= top_k:
                break

        return results

    # ------------------------------------------------------------------
    # Post-expansion: top results → extract tags → graph expand → related
    # ------------------------------------------------------------------

    async def _graph_expand_from_results(
        self,
        results: list[MemorySearchResult],
        exclude_ids: set[str],
        limit: int = 5,
    ) -> list[Memory]:
        """Expand from tags of top results to find related memories."""
        if not self.graph or not results:
            return []

        # Collect all tags from top results
        result_tags: set[str] = set()
        for r in results:
            result_tags.update(t.lower().strip() for t in r.memory.tags)

        # Expand each tag 1 hop and collect neighbor memory_ids
        related_ids: set[str] = set()
        for tag in result_tags:
            neighbors = self.graph.query_neighbors(tag, depth=1)
            for node in neighbors.nodes:
                related_ids.update(node.memory_ids)

        # Remove already-returned memory IDs
        related_ids -= exclude_ids

        # Fetch and return
        related: list[Memory] = []
        for mid in list(related_ids)[:limit]:
            memory = await self.store.get(mid)
            if memory:
                related.append(memory)

        return related
