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
#      `[speaker={Speaker}] [{role}] {Speaker}: ...`. The agentgc extract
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
            # Only prepend the absolute date when the message text
            # actually contains a relative-time reference. Otherwise the
            # date is noise.
            prefix = date_prefix if (date_prefix and _has_temporal_anchor(content)) else ""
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
            text = f"{prefix}{speaker_tag}[{role}] {content}"
            try:
                async with self._sem:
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

        # Speaker shortlist for this user — populated on every add().
        # Iteration order is insertion order (LoCoMo: speaker_a first,
        # then speaker_b), which matches the answerer-prompt rule that
        # "User" refers to the main person whose memories these are.
        async with self._speakers_lock:
            known_speakers = tuple(self._known_speakers.get(user_id, {}).keys())

        # agentgc.retrieve returns score-sorted MemoryRow list; assign
        # synthetic rank-based scores so downstream metrics that need a
        # numeric score still work.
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
            entry: dict[str, Any] = {
                "id": row.id,
                "memory": display_memory,
                "score": round(1.0 / (rank + 1), 6),
                "created_at": row.created_at_iso,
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
        """Drop a user's entire memory store. Closes the AgentGC handle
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
        """No-op — agentgc handles don't require explicit close. Provided
        for parity with Mem0Client."""
        async with self._handles_lock:
            self._handles.clear()
        async with self._speakers_lock:
            self._known_speakers.clear()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.aclose()
