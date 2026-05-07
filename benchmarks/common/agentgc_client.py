"""
AgentGC Client
==============

Async adapter exposing the Mem0Client interface (`add`, `search`,
`delete_user`) backed by the local agentgc Python binding. Lets us
run agentgc through the same harness Mem0 published its Apr-2026
numbers on.

Design choices:
- Per-user SQLite file at `<dbs_dir>/<user_id>.db`. delete_user just
  unlinks the file. Keeps tenants fully isolated and avoids needing
  a delete-by-scope SQL escape hatch we don't have in the binding.
- agentgc.AgentGC.{open,extract,retrieve,consolidate} are sync; we
  wrap each call in asyncio.to_thread so the harness's async
  scheduling still works.
- Score is synthetic — agentgc.retrieve returns rows in score-sorted
  order but doesn't expose the score float on MemoryRow. We assign
  rank-based scores (1.0 / (rank+1)) so the harness's downstream
  ranking metrics still work.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path
from typing import Any

import agentgc

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Temporal anchor detection
# --------------------------------------------------------------------------
# A "temporal anchor" is a phrase whose meaning depends on WHEN it was said.
# "Yesterday" only resolves to a real date if you know the speaker's today.
# "I prefer dark mode" doesn't — it's atemporal.
#
# Why this matters: the LoCoMo benchmark adapter previously prefixed EVERY
# message with the session's absolute date so agentgc.extract() could turn
# "yesterday" into "19 Jan 2023". That lifted the temporal category from
# 15% to 65% but tanked single-hop from 79% to 64% — atemporal preference
# facts ("I like blue", "Caroline hikes") suddenly inherited a date that
# both polluted retrieval and confused extract.
#
# Fix A: only prefix the date when the message actually contains a
# relative time reference. False positives are cheap (you just lose a few
# tokens to a date prefix on a fact that didn't need one); false
# negatives cost temporal recall. So the patterns below err generous.
_TEMPORAL_ANCHOR_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Relative day words: yesterday, today, tomorrow, tonight, tonite
    re.compile(r"\b(?:yesterday|today|tomorrow|tonight|tonite)\b", re.IGNORECASE),
    # Time-of-day phrases: "this morning", "this afternoon", "this evening", "this weekend"
    re.compile(
        r"\bthis\s+(?:morning|afternoon|evening|night|weekend|week|month|year)\b",
        re.IGNORECASE,
    ),
    # Relative spans: last/next/previous/coming/upcoming + (week|month|year|...)
    re.compile(
        r"\b(?:last|next|previous|prev|coming|upcoming|past|recent)\s+"
        r"(?:second|minute|hour|day|night|week|weekend|fortnight|month|"
        r"quarter|year|decade|monday|tuesday|wednesday|thursday|friday|"
        r"saturday|sunday|january|february|march|april|may|june|july|"
        r"august|september|october|november|december|summer|winter|"
        r"spring|fall|autumn|christmas|easter|holiday|holidays|"
        r"semester|term|season|birthday|anniversary)\b",
        re.IGNORECASE,
    ),
    # "N <unit> ago" / "in N <unit>" patterns: "3 days ago", "two weeks ago",
    # "in 5 minutes", "a year ago"
    re.compile(
        r"\b(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|few|several|couple)\s+"
        r"(?:second|minute|hour|day|night|week|weekend|fortnight|month|"
        r"quarter|year|decade)s?\s+ago\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bin\s+(?:\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|few|several|couple)\s+"
        r"(?:second|minute|hour|day|night|week|weekend|fortnight|month|"
        r"quarter|year|decade)s?\b",
        re.IGNORECASE,
    ),
    # "just now", "a moment ago", "right now", "recently", "lately", "earlier"
    re.compile(
        r"\b(?:just\s+now|right\s+now|a\s+moment\s+ago|moments\s+ago|"
        r"recently|lately|earlier|currently|nowadays|presently|soon|"
        r"shortly|imminently)\b",
        re.IGNORECASE,
    ),
    # Explicit month-day dates: "January 19", "Jan 19", "January 19th", "19 January"
    re.compile(
        r"\b(?:january|february|march|april|may|june|july|august|september|"
        r"october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|"
        r"oct|nov|dec)\s+\d{1,2}(?:st|nd|rd|th)?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:january|february|march|"
        r"april|may|june|july|august|september|october|november|december|"
        r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b",
        re.IGNORECASE,
    ),
    # Numeric date forms: 1/19/2023, 01-19-23, 2023-01-19, 19.01.2023
    re.compile(r"\b\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}\b"),
    # Year mentions on their own — "in 2023", "back in 1999"
    re.compile(r"\b(?:in|back\s+in|since|until|by|before|after)\s+(?:19|20)\d{2}\b", re.IGNORECASE),
    # Explicit times: "3:30 pm", "11:45", "9am", "10 PM"
    re.compile(r"\b\d{1,2}:\d{2}(?:\s*[ap]\.?m\.?)?\b", re.IGNORECASE),
    re.compile(r"\b\d{1,2}\s*[ap]\.?m\.?\b", re.IGNORECASE),
    # Day-of-week alone often implies a relative day: "On Friday", "Saturday I went"
    re.compile(
        r"\b(?:on\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        re.IGNORECASE,
    ),
)


def _has_temporal_anchor(text: str) -> bool:
    """Return True if `text` contains a time-relative phrase that the
    session date could resolve to a real moment.

    Examples:
        >>> _has_temporal_anchor("I lost my job yesterday")
        True
        >>> _has_temporal_anchor("Today I started my new role")
        True
        >>> _has_temporal_anchor("Last week I visited Paris")
        True
        >>> _has_temporal_anchor("I prefer dark mode")
        False
        >>> _has_temporal_anchor("My favorite color is blue")
        False
        >>> _has_temporal_anchor("Caroline likes hiking")
        False
    """
    if not text:
        return False
    return any(p.search(text) for p in _TEMPORAL_ANCHOR_PATTERNS)


class AgentGCClient:
    """Async agentgc client mirroring the Mem0Client surface used by the
    memory-benchmarks harness."""

    def __init__(
        self,
        dbs_dir: str | None = None,
        azure_endpoint: str | None = None,
        azure_api_key: str | None = None,
        azure_deployment: str | None = None,
        azure_api_version: str | None = None,
        model: str | None = None,
        embedder_endpoint: str | None = None,
        embedder_api_key: str | None = None,
        embedder_deployment: str | None = None,
        embedder_api_version: str | None = None,
        embedder_dimensions: int = 3072,
        max_concurrent: int = 4,
    ):
        # Storage location — one SQLite file per user_id (scope).
        self.dbs_dir = Path(dbs_dir or os.getenv("AGENTGC_DBS_DIR", "./.agentgc-bench-dbs")).resolve()
        self.dbs_dir.mkdir(parents=True, exist_ok=True)

        # Azure config — agentgc's own LLM calls (extract, consolidate)
        # use these. Fallback to common env-var names so the harness
        # picks them up automatically.
        self.azure_endpoint = azure_endpoint or os.getenv("AZURE_OPENAI_BASE_URL", "")
        self.azure_api_key = azure_api_key or os.getenv("AZURE_OPENAI_API_KEY", "")
        self.azure_deployment = azure_deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
        self.azure_api_version = azure_api_version or os.getenv("AZURE_OPENAI_API_VERSION", "")
        self.model = model or os.getenv("AZURE_OPENAI_MODEL", "gpt-4o-mini")

        # Embedder config — optional. If provided, retrieve_hybrid uses
        # vec+BM25 fusion. If absent, retrieve_hybrid falls back to
        # lexical-only inside agentgc.
        self.embedder_endpoint = embedder_endpoint or os.getenv("AZURE_EMBEDDING_BASE_URL", "")
        self.embedder_api_key = embedder_api_key or os.getenv("AZURE_EMBEDDING_API_KEY") or self.azure_api_key
        self.embedder_deployment = embedder_deployment or os.getenv("AZURE_EMBEDDING_DEPLOYMENT") or os.getenv("OPENAI_EMBEDDING_MODEL", "")
        self.embedder_api_version = embedder_api_version or os.getenv("AZURE_EMBEDDING_API_VERSION", "")
        self.embedder_dimensions = int(embedder_dimensions)
        self.embedder_enabled = bool(
            self.embedder_endpoint
            and self.embedder_api_key
            and self.embedder_deployment
            and self.embedder_api_version
        )

        if not all([self.azure_endpoint, self.azure_api_key, self.azure_deployment, self.azure_api_version]):
            raise RuntimeError(
                "AgentGCClient: Azure OpenAI chat config incomplete. Set AZURE_OPENAI_BASE_URL, "
                "AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION."
            )

        # One AgentGC handle per user, lazily opened. Caching avoids
        # re-running migrations on every search.
        self._handles: dict[str, Any] = {}
        self._handles_lock = asyncio.Lock()
        # Bounded concurrency — agentgc.extract is per-message and
        # synchronous; too many in-flight just burns Azure rate limits.
        self._sem = asyncio.Semaphore(max_concurrent)

    def _db_path(self, user_id: str) -> Path:
        # Sanitize user_id for filesystem use.
        safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in user_id)
        return self.dbs_dir / f"{safe}.db"

    async def _handle(self, user_id: str):
        async with self._handles_lock:
            h = self._handles.get(user_id)
            if h is not None:
                return h
            db_path = self._db_path(user_id)
            # ?mode=rwc — create the file if absent. Without it, SQLite
            # refuses to open a non-existent file (error code 14).
            sqlite_url = f"sqlite://{db_path}?mode=rwc"
            if self.embedder_enabled:
                h = await agentgc.AgentGC.open_with_embedder(
                    sqlite_url=sqlite_url,
                    azure_endpoint=self.azure_endpoint,
                    azure_api_key=self.azure_api_key,
                    azure_deployment=self.azure_deployment,
                    azure_api_version=self.azure_api_version,
                    model=self.model,
                    embedder_endpoint=self.embedder_endpoint,
                    embedder_api_key=self.embedder_api_key,
                    embedder_deployment=self.embedder_deployment,
                    embedder_api_version=self.embedder_api_version,
                    embedder_dimensions=self.embedder_dimensions,
                )
            else:
                h = await agentgc.AgentGC.open(
                    sqlite_url=sqlite_url,
                    azure_endpoint=self.azure_endpoint,
                    azure_api_key=self.azure_api_key,
                    azure_deployment=self.azure_deployment,
                    azure_api_version=self.azure_api_version,
                    model=self.model,
                )
            self._handles[user_id] = h
            return h

    async def add(
        self,
        messages: list[dict[str, str]],
        user_id: str,
        observation_date: str | None = None,
        timestamp: int | None = None,
        custom_instructions: str | None = None,
        metadata: dict | None = None,
    ) -> dict | None:
        """Ingest a list of conversation messages into the agentgc store
        for `user_id`. Returns mem0-shaped {"results": [{memory, id}]}.

        Each message becomes its own extract() call. agentgc may decide
        a message is uninteresting and return None — those are skipped."""
        gc = await self._handle(user_id)
        results: list[dict[str, Any]] = []

        # Compute the session-date prefix once. We attach it ONLY to
        # messages whose content has a temporal anchor (yesterday, last
        # week, "Jan 19", etc). Always-prefixing every message lifted
        # LoCoMo temporal from 15% to 65% but tanked single-hop from 79%
        # to 64% — atemporal preference facts ("I prefer dark mode")
        # picked up dates that polluted retrieval. Conditional prefixing
        # keeps the temporal win without poisoning single-hop. The
        # harness passes the session epoch via the `timestamp` kwarg.
        date_prefix = ""
        if timestamp:
            from datetime import datetime, timezone
            dt = datetime.fromtimestamp(int(timestamp), tz=timezone.utc)
            date_prefix = f"[{dt.day} {dt.strftime('%B')} {dt.year}] "

        async def _one(msg: dict[str, str]):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if not content:
                return None
            # Only prepend the absolute date when the message text
            # actually contains a relative-time reference. Otherwise the
            # date is noise.
            prefix = date_prefix if (date_prefix and _has_temporal_anchor(content)) else ""
            text = f"{prefix}[{role}] {content}"
            try:
                async with self._sem:
                    mem = await gc.extract(user_id, text)
            except Exception as exc:
                logger.warning("ADD extract failed (user=%s): %s", user_id, str(exc)[:200])
                return None
            return mem

        rows = await asyncio.gather(*[_one(m) for m in messages])
        for row in rows:
            if row is None:
                continue
            results.append({"id": row.id, "memory": row.content})
        return {"results": results}

    async def search(
        self,
        query: str,
        user_id: str,
        top_k: int = 200,
        rerank: bool = False,
        score_debug: bool = False,
    ) -> list[dict]:
        """Retrieve top_k memories for `query` from user's store. Returns
        a list of mem0-shaped {memory, score, id} dicts in rank order.

        Routing (Fix #5: CoT query expansion):
        - Queries with >=4 words go through `retrieve_hybrid_expanded`,
          which asks the LLM for 2-3 rewrites ("Alice's last day at
          Google", "Alice's role at Google", "Alice's departure from
          Google") and fuses the per-rewrite hybrid results via N-list
          RRF. Targets multi-hop questions where one phrasing alone
          misses the relevant memory.
        - Short keyword queries (<4 words) skip expansion — the LLM
          rewrite cost isn't justified when the query is already a
          single noun phrase.
        """
        gc = await self._handle(user_id)
        # Word-count gate: skip CoT expansion for short keyword queries
        # to save a per-call LLM round-trip (~500 ms - 2 s) plus the
        # N-1 extra hybrid retrievals it triggers. 4 words is the
        # threshold where multi-hop questions tend to start.
        use_expansion = len(query.split()) >= 4
        try:
            async with self._sem:
                if use_expansion:
                    # retrieve_hybrid_expanded: LLM rewrites the query
                    # into 2-3 angles, runs hybrid on each, fuses via
                    # N-list RRF. Falls back to lexical-only inside
                    # agentgc when no embedder is configured.
                    hits = await gc.retrieve_hybrid_expanded(user_id, query, top_k)
                else:
                    # retrieve_hybrid uses vec+BM25 when an embedder is
                    # configured, falls back to lexical when not — same
                    # surface either way.
                    hits = await gc.retrieve_hybrid(user_id, query, top_k)
        except Exception as exc:
            logger.warning("SEARCH retrieve failed (user=%s): %s", user_id, str(exc)[:200])
            return []

        # agentgc.retrieve returns score-sorted MemoryRow list; assign
        # synthetic rank-based scores so downstream metrics that need a
        # numeric score still work.
        results = []
        for rank, row in enumerate(hits):
            results.append({
                "id": row.id,
                "memory": row.content,
                "score": round(1.0 / (rank + 1), 6),
                "created_at": row.created_at_iso,
            })
        return results

    async def delete_user(self, user_id: str) -> bool:
        """Drop a user's entire memory store. Closes the AgentGC handle
        and unlinks the SQLite file."""
        async with self._handles_lock:
            self._handles.pop(user_id, None)
        db_path = self._db_path(user_id)
        try:
            if db_path.exists():
                db_path.unlink()
            for ext in ("-wal", "-shm"):
                p = db_path.with_name(db_path.name + ext)
                if p.exists():
                    p.unlink()
            return True
        except Exception as exc:
            logger.warning("delete_user(%s) failed: %s", user_id, str(exc)[:200])
            return False

    async def aclose(self) -> None:
        """No-op — agentgc handles don't require explicit close. Provided
        for parity with Mem0Client."""
        async with self._handles_lock:
            self._handles.clear()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.aclose()
