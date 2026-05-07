"""
MemGC Client
============

Async adapter exposing the Mem0Client interface (`add`, `search`,
`delete_user`) backed by the local memgc Python binding. Lets us
run memgc through the same harness Mem0 published its Apr-2026
numbers on.

Design choices:
- Per-user SQLite file at `<dbs_dir>/<user_id>.db`. delete_user just
  unlinks the file. Keeps tenants fully isolated and avoids needing
  a delete-by-scope SQL escape hatch we don't have in the binding.
- memgc.MemGC.{open,extract,retrieve,consolidate} are sync; we
  wrap each call in asyncio.to_thread so the harness's async
  scheduling still works.
- Session timestamps ride as STRUCTURED METADATA, not text. We call
  `extract_with_session_date(scope, message, ts)` so the in-world
  event time lands on `Memory.session_date` and never pollutes the
  embedded content. At search time we surface the timestamp from
  `row.session_date_iso` (falling back to `row.created_at_iso`) so
  the caller can prepend the date at answer-prompt time — mirrors
  the Mem0 91.6%-on-LoCoMo recipe.
- Score is the real fused score from `retrieve_hybrid` (RRF + cosine
  blend). memgc's binding exposes it as `row.score`; we surface it
  unchanged so downstream ranking / threshold metrics see the
  signal, not a synthesized rank-reciprocal.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path
from typing import Any

# The Python binding is being renamed `agentgc` -> `memgc` to match the
# crate. While that rename is mid-flight on PyPI, we accept either
# wheel: prefer `memgc` (post-rename), fall back to `agentgc` (pre-
# rename). Once `memgc` ships and the old wheel is yanked, drop the
# fallback.
try:
    import memgc as _gc  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover - transitional shim
    import agentgc as _gc  # type: ignore[import-not-found,no-redef]

# Resolve the engine class under whichever name the wheel exposes it.
# Post-rename: `memgc.MemGC`. Pre-rename: `agentgc.AgentGC`.
_MemGCEngine = getattr(_gc, "MemGC", None) or getattr(_gc, "AgentGC")

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Speaker tagging (Fix #4 — speaker-partitioned answer context)
# --------------------------------------------------------------------------
# MemOS structures the answer-LLM prompt by partitioning memories by speaker
# ("Memories for Caroline: ..."). The LoCoMo answer harness in
# `benchmarks/locomo/prompts.py` is fixed and only prints the `memory` field
# of each result, after stripping every other key via `format_search_results`
# in `benchmarks/common/mem0_client.py`. So the only channel that actually
# reaches the answer LLM from this adapter is the *content of the memory
# string itself*.
#
# Strategy:
#   1. WRITE side — when we feed a turn to `gc.extract`, wrap the text as
#      `[speaker={Speaker}] [{role}] {Speaker}: ...`. The memgc extract
#      prompt already instructs the model to "PRESERVE NAMED ENTITIES
#      verbatim", so the speaker name reliably ends up *inside* the
#      extracted fact (e.g. "Caroline lost her job"). The `[speaker=...]`
#      envelope tag itself usually does NOT survive — the extractor
#      distills facts, not envelopes — but it nudges the LLM to keep the
#      name attribution.
#   2. READ side — when we return search results, detect the most likely
#      speaker for each memory and prepend `[Speaker] ` to its `memory`
#      string. This is what reaches the answer prompt and biases its
#      reasoning ("memories about Caroline: ..."). We also expose a
#      `speaker` field on the dict so a future harness change can use it
#      directly without parsing the prefix back out.
#
# Detection is best-effort and conservative: we only tag when there is a
# clear single subject. Ambiguous rows are returned untagged rather than
# mislabelled.


def _parse_speaker_from_message(content: str) -> str | None:
    """Extract the speaker prefix from a LoCoMo message line.

    LoCoMo messages arrive shaped as ``"<Speaker>: <text>"`` (built by
    ``benchmarks/locomo/run.py::session_to_chunks``). Returns the speaker
    name when that pattern is present, else None.

    Examples:
        >>> _parse_speaker_from_message("Caroline: I love hiking")
        'Caroline'
        >>> _parse_speaker_from_message("Mary-Anne: Hello")
        'Mary-Anne'
        >>> _parse_speaker_from_message("just a sentence with no speaker")
        >>> _parse_speaker_from_message("")
    """
    if not content:
        return None
    # Speaker token: starts with a capital letter, then letters / hyphens
    # / apostrophes / spaces; immediately followed by ": ". Cap at 40 chars
    # to avoid pathological matches on long sentences with stray colons.
    m = re.match(r"^([A-Z][A-Za-z'\- ]{0,38}[A-Za-z]):\s", content)
    if m:
        return m.group(1).strip()
    return None


# Regex to detect the explicit ``[speaker=Name]`` envelope tag we add on
# write. Matches anywhere; we use it at the start of stored memory text in
# case the extractor preserved it verbatim instead of distilling it away.
_SPEAKER_TAG_RE = re.compile(
    r"\[speaker=([A-Z][A-Za-z'\- ]{0,38}[A-Za-z])\]\s*",
)

# Regex to spot a speaker name as the leading subject of a fact, e.g.
# "Caroline loves hiking" -> "Caroline". Single capitalised token at the
# start of the fact, followed by a lowercase verb-ish word. We constrain
# to one token to avoid grabbing "United States" as a speaker.
_LEADING_SUBJECT_RE = re.compile(r"^([A-Z][A-Za-z'\-]{1,30})\s+[a-z]")

# Sentence-initial words that look like proper nouns but aren't speakers.
_LEADING_SUBJECT_FALSE_POSITIVES: frozenset[str] = frozenset({
    "the", "user", "they", "their", "this", "that", "these", "those",
    "both", "neither", "either", "his", "her", "its", "our", "your",
    "my", "no", "yes", "after", "before", "during", "while", "since",
    "when", "where", "what", "who", "why", "how", "with", "without",
    "about", "around", "based", "given", "having", "being", "an", "a",
})


def _detect_speaker_for_memory(
    memory_text: str,
    known_speakers: tuple[str, ...] | None = None,
) -> str | None:
    """Best-effort speaker detection for a stored memory string.

    Resolution order:
      1. Explicit ``[speaker=X]`` tag the writer left in place (rare —
         the extractor usually drops envelopes).
      2. If a set of ``known_speakers`` is supplied, return the first one
         that appears as a whole word in the memory text. This is the
         most reliable signal once the adapter knows the conversation's
         two speakers.
      3. Fall back to the leading-subject heuristic — first capitalised
         token if it heads a sentence (``"Caroline loves hiking"``).

    Returns None when nothing matches. Callers should treat None as
    "speaker unknown" and leave the memory untagged rather than guess.
    """
    if not memory_text:
        return None

    m = _SPEAKER_TAG_RE.search(memory_text)
    if m:
        return m.group(1).strip()

    if known_speakers:
        for sp in known_speakers:
            if not sp:
                continue
            # Whole-word match — avoids matching "Mary" inside "Maryland".
            pattern = re.compile(r"\b" + re.escape(sp) + r"\b")
            if pattern.search(memory_text):
                return sp

    m = _LEADING_SUBJECT_RE.match(memory_text)
    if m:
        candidate = m.group(1)
        if candidate.lower() not in _LEADING_SUBJECT_FALSE_POSITIVES:
            return candidate
    return None


def _strip_speaker_envelope(memory_text: str) -> str:
    """Remove a leading ``[speaker=X]`` tag if the extractor preserved it
    in the stored fact. We don't want to show that envelope twice when
    we re-prepend ``[Speaker]`` on read."""
    if not memory_text:
        return memory_text
    return _SPEAKER_TAG_RE.sub("", memory_text, count=1).lstrip()


class MemGCClient:
    """Async memgc client mirroring the Mem0Client surface used by the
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
        self.dbs_dir = Path(dbs_dir or os.getenv("MEMGC_DBS_DIR", "./.memgc-bench-dbs")).resolve()
        self.dbs_dir.mkdir(parents=True, exist_ok=True)

        # Azure config — memgc's own LLM calls (extract, consolidate)
        # use these. Fallback to common env-var names so the harness
        # picks them up automatically.
        self.azure_endpoint = azure_endpoint or os.getenv("AZURE_OPENAI_BASE_URL", "")
        self.azure_api_key = azure_api_key or os.getenv("AZURE_OPENAI_API_KEY", "")
        self.azure_deployment = azure_deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT", "")
        self.azure_api_version = azure_api_version or os.getenv("AZURE_OPENAI_API_VERSION", "")
        self.model = model or os.getenv("AZURE_OPENAI_MODEL", "gpt-4o-mini")

        # Embedder config — optional. If provided, retrieve_hybrid uses
        # vec+BM25 fusion. If absent, retrieve_hybrid falls back to
        # lexical-only inside memgc.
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
                "MemGCClient: Azure OpenAI chat config incomplete. Set AZURE_OPENAI_BASE_URL, "
                "AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT, AZURE_OPENAI_API_VERSION."
            )

        # One MemGC handle per user, lazily opened. Caching avoids
        # re-running migrations on every search.
        self._handles: dict[str, Any] = {}
        self._handles_lock = asyncio.Lock()
        # Bounded concurrency — memgc.extract is per-message and
        # synchronous; too many in-flight just burns Azure rate limits.
        self._sem = asyncio.Semaphore(max_concurrent)

        # Speaker tracking (Fix #4). For each user_id we accumulate the
        # set of speaker names we've seen on writes. At read time, this
        # set is the high-confidence shortlist for matching memories
        # back to a speaker. Insertion order is preserved (dict) so we
        # match the first-seen speaker first when both names appear in
        # the same fact — for LoCoMo that's typically the conversation's
        # primary user (speaker_a), which matches the harness's
        # expectation that "User" refers to the main person.
        self._known_speakers: dict[str, dict[str, None]] = {}
        self._speakers_lock = asyncio.Lock()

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
                h = await _MemGCEngine.open_with_embedder(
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
                h = await _MemGCEngine.open(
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
        """Ingest a list of conversation messages into the memgc store
        for `user_id`. Returns mem0-shaped {"results": [{memory, id}]}.

        Each message becomes its own extract() call. memgc may decide
        a message is uninteresting and return None — those are skipped."""
        gc = await self._handle(user_id)
        results: list[dict[str, Any]] = []

        # Fix #1+#3 — session timestamp rides as STRUCTURED METADATA, not
        # text. When the harness passes a positive `timestamp`, we route
        # through `extract_with_session_date` so the in-world event time
        # lands on `Memory.session_date` instead of polluting the embedded
        # content. The text we hand the extractor stays free of date
        # prefixes; relative-time references inside the message ("yesterday")
        # are resolved by the answer LLM at retrieval time using the
        # `session_date_iso` we surface from `search()`.
        session_ts: int | None = (
            int(timestamp) if isinstance(timestamp, int) and timestamp > 0 else None
        )

        # Speaker bookkeeping for Fix #4 — see module-level notes. We
        # collect every speaker we see on this batch and merge them into
        # the per-user known set after the gather, so concurrent extracts
        # for the same user don't race on the dict.
        batch_speakers: list[str] = []

        async def _one(msg: dict[str, str]):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if not content:
                return None
            # Speaker envelope (Fix #4) — pull the speaker out of the
            # LoCoMo "Speaker: text" prefix and front-load the name as
            # an explicit tag. The extractor's "PRESERVE NAMED ENTITIES
            # verbatim" rule means the name itself reliably ends up
            # inside the distilled fact even when the [speaker=...]
            # envelope is dropped.
            speaker = _parse_speaker_from_message(content)
            if speaker:
                batch_speakers.append(speaker)
                speaker_tag = f"[speaker={speaker}] "
            else:
                speaker_tag = ""
            text = f"{speaker_tag}[{role}] {content}"
            try:
                async with self._sem:
                    if session_ts is not None:
                        # extract_with_session_date stamps the resulting
                        # Memory row with `session_date = session_ts`. No
                        # date prefix is added to the text — the timestamp
                        # is metadata only.
                        mem = await gc.extract_with_session_date(user_id, text, session_ts)
                    else:
                        mem = await gc.extract(user_id, text)
            except Exception as exc:
                logger.warning("ADD extract failed (user=%s): %s", user_id, str(exc)[:200])
                return None
            return mem

        rows = await asyncio.gather(*[_one(m) for m in messages])

        if batch_speakers:
            async with self._speakers_lock:
                seen = self._known_speakers.setdefault(user_id, {})
                for sp in batch_speakers:
                    seen.setdefault(sp, None)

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
                    # memgc when no embedder is configured.
                    hits = await gc.retrieve_hybrid_expanded(user_id, query, top_k)
                else:
                    # retrieve_hybrid uses vec+BM25 when an embedder is
                    # configured, falls back to lexical when not — same
                    # surface either way.
                    hits = await gc.retrieve_hybrid(user_id, query, top_k)
        except Exception as exc:
            logger.warning("SEARCH retrieve failed (user=%s): %s", user_id, str(exc)[:200])
            return []

        # Speaker shortlist for this user — populated on every add().
        # Iteration order is insertion order (LoCoMo: speaker_a first,
        # then speaker_b), which matches the answerer-prompt rule that
        # "User" refers to the main person whose memories these are.
        async with self._speakers_lock:
            known_speakers = tuple(self._known_speakers.get(user_id, {}).keys())

        # Fix #1+#3 — surface the REAL fused score from `retrieve_hybrid`
        # via `row.score`. Fall back to a rank-reciprocal only when the
        # binding leaves it unset (lexical-only fallback path inside
        # memgc when no embedder is configured). Also surface
        # `session_date_iso` (or `created_at_iso` when no in-world time
        # was recorded) as `timestamp` so the answer prompt can ground
        # relative-time questions ("when did X happen") against an
        # absolute date.
        results = []
        for rank, row in enumerate(hits):
            content = row.content or ""
            # Strip any leading [speaker=X] envelope the extractor may
            # have preserved — we re-prepend our own [Speaker] tag below
            # so the answer LLM sees a clean, consistent format.
            stripped = _strip_speaker_envelope(content)
            speaker = _detect_speaker_for_memory(stripped, known_speakers=known_speakers)
            # Inject the speaker into the memory string. format_search_results
            # in mem0_client.py whitelists fields and would drop a separate
            # `speaker` key, so we MUST embed it in the memory text itself —
            # that's the only channel the answer prompt actually reads.
            display_memory = f"[{speaker}] {stripped}" if speaker else stripped
            score = row.score if row.score is not None else round(1.0 / (rank + 1), 6)
            timestamp = row.session_date_iso or row.created_at_iso
            entry: dict[str, Any] = {
                "id": row.id,
                "memory": display_memory,
                "score": score,
                "created_at": row.created_at_iso,
                "timestamp": timestamp,
            }
            if speaker:
                # Surface the speaker explicitly too. The OSS harness
                # currently ignores extra keys, but a future harness that
                # partitions the answer prompt by speaker (a la MemOS) can
                # pick this up without re-parsing the prefix.
                entry["speaker"] = speaker
            results.append(entry)
        return results

    async def delete_user(self, user_id: str) -> bool:
        """Drop a user's entire memory store. Closes the MemGC handle
        and unlinks the SQLite file."""
        async with self._handles_lock:
            self._handles.pop(user_id, None)
        async with self._speakers_lock:
            self._known_speakers.pop(user_id, None)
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
        """No-op — memgc handles don't require explicit close. Provided
        for parity with Mem0Client."""
        async with self._handles_lock:
            self._handles.clear()
        async with self._speakers_lock:
            self._known_speakers.clear()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.aclose()
