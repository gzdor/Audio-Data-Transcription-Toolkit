#!/usr/bin/env python3
"""
100% Offline Local LLM Executive Summary Synthesis Engine.

Converts raw timestamped Whisper transcripts into strictly structured Executive Summary
reports (Executive Summary prose, Core Takeaway callout, Thematic/Chronological Topic
Breakdowns, Key Entities/Figures/Costs Table, and Action Items Table) using local
offline LLM servers only (Ollama on 127.0.0.1:11434 or LM Studio / local OpenAI-compatible
servers on 127.0.0.1:1234).

Zero external Python SDK dependencies (uses Python stdlib urllib + json) and strictly
enforces loopback-only connections so no audio or transcript ever leaves the user's machine.
"""

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from .postprocess import sec_to_hms

LOCAL_LLM_CATALOG: List[Dict[str, str]] = [
    {
        "id": "qwen2.5:7b",
        "label": "qwen2.5:7b",
        "producer": "Alibaba Qwen (Apache 2.0)",
        "size": "~4.7 GB",
        "ram": "~6.5 GB RAM",
        "speed": "Best Quality (~45–75s CPU)",
        "desc": "Highest executive prose, JSON fidelity & technical/numerical accuracy.",
        "pull_cmd": "ollama pull qwen2.5:7b",
    },
    {
        "id": "qwen2.5:3b",
        "label": "qwen2.5:3b",
        "producer": "Alibaba Qwen (Apache 2.0)",
        "size": "~1.9 GB",
        "ram": "~3.2 GB RAM",
        "speed": "Fast Laptop Default (~20–35s CPU)",
        "desc": "Lightweight, fast on CPU laptops with strong structured JSON extraction.",
        "pull_cmd": "ollama pull qwen2.5:3b",
    },
    {
        "id": "llama3.2:3b",
        "label": "llama3.2:3b",
        "producer": "Meta AI (Llama 3.2)",
        "size": "~2.0 GB",
        "ram": "~3.2 GB RAM",
        "speed": "Fast Alternative (~18–30s CPU)",
        "desc": "Natural conversational tone; lightweight Meta ecosystem option.",
        "pull_cmd": "ollama pull llama3.2:3b",
    },
]

_ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _validate_local_url(url: str) -> str:
    """Enforce 100% offline loopback-only URLs (prevents accidental cloud transmission)."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in _ALLOWED_LOCAL_HOSTS:
        raise ValueError(
            f"Offline privacy guard: LLM base URL must target localhost/127.0.0.1 (got '{url}')."
        )
    return url.rstrip("/")


@dataclass
class LLMConfig:
    """Configuration for 100% offline local LLM executive summary synthesis."""

    backend: str = "auto"  # "auto", "ollama", "lmstudio", "none"
    model: str = "qwen2.5:3b"  # "qwen2.5:7b", "qwen2.5:3b", "llama3.2:3b", or any local model tag
    base_url: Optional[str] = None
    timeout_sec: int = 300
    temperature: float = 0.2
    max_single_pass_chars: int = 32000


@dataclass
class ExecutiveReportData:
    """Validated structured payload rendered into the gold-standard Executive Summary .docx."""

    report_title: str
    subtitle: str
    conversation_type: str
    participants: List[str] = field(default_factory=list)
    primary_topics: List[str] = field(default_factory=list)
    executive_summary_paragraphs: List[str] = field(default_factory=list)
    core_takeaway_title: str = "BOTTOM-LINE EXECUTIVE TAKEAWAY"
    core_takeaway_body: str = ""
    thematic_sections: List[Dict[str, Any]] = field(default_factory=list)
    key_facts_and_entities: List[Dict[str, str]] = field(default_factory=list)
    action_items: List[Dict[str, str]] = field(default_factory=list)
    llm_backend_used: str = ""
    synthesis_sec: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def probe_local_llm_backends(timeout_sec: float = 0.5) -> Dict[str, Any]:
    """
    Fast, non-blocking probe of local offline LLM runtimes (Ollama & LM Studio).
    Returns installed model lists and readiness flags without touching the network.
    """
    ollama_models: List[str] = []
    ollama_online = False
    try:
        req = urllib.request.Request("http://127.0.0.1:11434/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            ollama_models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            ollama_online = True
    except Exception:
        pass

    lmstudio_models: List[str] = []
    lmstudio_online = False
    try:
        req = urllib.request.Request("http://127.0.0.1:1234/v1/models", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            lmstudio_models = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
            lmstudio_online = True
    except Exception:
        pass

    # Map which of the 3 curated offline models are already pulled in Ollama
    pulled_map: Dict[str, bool] = {}
    lower_ollama = [m.lower() for m in ollama_models]
    for item in LOCAL_LLM_CATALOG:
        mid = item["id"].lower()
        base = mid.split(":")[0]
        pulled_map[item["id"]] = any(
            m == mid or (mid == "llama3.2:3b" and m in ("llama3.2:latest", "llama3.2:3b", "llama3.2"))
            for m in lower_ollama
        ) or (mid == "qwen2.5:7b" and "qwen2.5:latest" in lower_ollama)

    return {
        "ollama_online": ollama_online,
        "ollama_models": ollama_models,
        "lmstudio_online": lmstudio_online,
        "lmstudio_models": lmstudio_models,
        "pulled_models": pulled_map,
        "catalog": LOCAL_LLM_CATALOG,
    }


def _strip_json_fences(raw_text: str) -> str:
    """Extract JSON object even if a local LLM wraps it in markdown fences or preamble."""
    txt = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    first = txt.find("{")
    last = txt.rfind("}")
    if first != -1 and last != -1 and last > first:
        return txt[first : last + 1]
    return txt


def _format_timestamped_transcript(segments: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for s in segments:
        t0 = sec_to_hms(float(s.get("start", 0.0)))
        txt = (s.get("text") or "").strip()
        if txt:
            lines.append(f"[{t0}] {txt}")
    return "\n".join(lines)


SYSTEM_PROMPT_EXECUTIVE = """You are an executive technical writer and chief-of-staff analyst.
Your job is to transform a raw, unedited speech-to-text transcript into a polished, publication-grade Executive Summary Report in strict JSON format.

CRITICAL WRITING RULES:
1. NEVER copy raw conversational filler, stutters, false starts, or verbatim back-and-forth ("um", "you know", "I mean", "yeah okay cool").
2. ALWAYS synthesize the conversation into crisp, authoritative third-person executive prose.
3. Preserve concrete facts: exact dollar costs/quotes, measurements, technical diagnoses, part/system names, people, organizations, dates, and decisions—citing approximate timestamps like [04:10] where helpful.
4. Write 2 to 3 substantive, cohesive paragraphs for `executive_summary_paragraphs` explaining: (a) who spoke and the purpose of the conversation, (b) the core technical/business findings, diagnoses, or trade-offs, and (c) the bottom-line outcome and next steps.
5. Group the discussion into 2 to 5 logical `thematic_sections`, each with a descriptive heading, time window, 1–2 sentence overview, and 2–5 concise analytical bullets with bold-style `prefix` labels.
6. Return ONLY a valid JSON object matching this exact schema (no markdown commentary outside JSON):
{
  "report_title": "Descriptive Executive Title (NOT the raw filename)",
  "subtitle": "Concise 1-line thematic subtitle",
  "conversation_type": "e.g., Technical Diagnostic Consultation / Engineering Sync / Vendor Briefing",
  "participants": ["Name or Role (Affiliation/Context if mentioned)"],
  "primary_topics": ["Synthesized Topic Phrase 1", "Synthesized Topic Phrase 2", "Synthesized Topic Phrase 3"],
  "executive_summary_paragraphs": [
    "Paragraph 1: Context, participants, and primary objective...",
    "Paragraph 2: Core findings, technical/business analysis, and key numbers...",
    "Paragraph 3: Bottom-line conclusion, options evaluated, and immediate path forward..."
  ],
  "core_takeaway_title": "SHORT UPPERCASE CALLOUT TITLE",
  "core_takeaway_body": "1–2 sentence high-impact bottom-line takeaway.",
  "thematic_sections": [
    {
      "heading": "Topic Title",
      "time_window": "00:00:00 – 00:08:30",
      "summary": "1–2 sentence synthesized overview of this discussion segment.",
      "bullets": [
        {"prefix": "Concept or Finding Label: ", "detail": "Synthesized analytical detail with [MM:SS] citation."}
      ]
    }
  ],
  "key_facts_and_entities": [
    {"category": "Cost / Quote | Technical Metric | Person / Org | Option / Recommendation", "item": "Entity or Metric", "details": "Concrete detail from recording"}
  ],
  "action_items": [
    {"action": "Concrete next step or decision", "owner": "Responsible person or role", "next_step": "Timeline, rationale, or follow-up detail"}
  ]
}"""

MAP_CHUNK_SYSTEM_PROMPT = """You are an analytical note-taker extracting structured facts from ONE chronological segment of a longer audio transcript.
Return ONLY a valid JSON object with:
{
  "time_window": "start – end",
  "participants_mentioned": ["..."],
  "topic_heading": "Concise descriptive topic title for this segment",
  "synthesized_summary": "2–3 sentences of clean executive prose (NO verbatim filler)",
  "key_bullets": [{"prefix": "Label: ", "detail": "Synthesized fact with [MM:SS]"}],
  "facts_and_numbers": [{"category": "Cost / Metric / Person / Org / Decision", "item": "...", "details": "..."}],
  "action_items": [{"action": "...", "owner": "...", "next_step": "..."}]
}"""


def build_manual_prompt_markdown(
    audio_filename: str,
    segments: List[Dict[str, Any]],
) -> str:
    """
    Create a self-contained Markdown prompt bundle so users without a local LLM running
    can optionally copy/paste into any local LLM chat interface later.
    """
    ts_text = _format_timestamped_transcript(segments)
    return (
        f"# Executive Summary Synthesis Prompt — {audio_filename}\n\n"
        "> **Tip:** To generate Executive Summary `.docx` reports automatically 100% offline inside "
        "Audio Data Transcription Toolkit, install [Ollama](https://ollama.com) and run one of:\n"
        "> - `ollama pull qwen2.5:7b` (Best quality)\n"
        "> - `ollama pull qwen2.5:3b` (Fast CPU laptop default)\n"
        "> - `ollama pull llama3.2:3b` (Lightweight Meta alternative)\n\n"
        "## System Instructions\n\n"
        "```text\n"
        f"{SYSTEM_PROMPT_EXECUTIVE}\n"
        "```\n\n"
        "## Timestamped Transcript\n\n"
        "```text\n"
        f"{ts_text}\n"
        "```\n"
    )


class ExecutiveSummarizer:
    """Runs 100% offline LLM synthesis via Ollama or LM Studio with Map-Reduce support."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ):
        self.config = config or LLMConfig()
        self.log_fn = log_fn or (lambda m: print(m, flush=True))

    def _resolve_endpoint(self) -> Tuple[str, str, str]:
        """
        Resolve (backend_kind, base_url, model_name).
        Returns ("none", "", "") if no local offline LLM backend is available.
        """
        backend = (self.config.backend or "auto").strip().lower()
        if backend == "none":
            return "none", "", ""

        probe = probe_local_llm_backends(timeout_sec=0.6)

        if backend == "ollama" or (backend == "auto" and probe["ollama_online"]):
            url = _validate_local_url(self.config.base_url or "http://127.0.0.1:11434")
            model = (self.config.model or "").strip()
            installed = probe["ollama_models"]
            if not probe["ollama_online"] and backend == "auto":
                return "none", "", ""
            if installed:
                # Match requested model, else prefer qwen2.5:7b -> qwen2.5:3b -> llama3.2:3b -> first installed
                if model and any(m.lower() == model.lower() or m.lower().startswith(model.lower()) for m in installed):
                    chosen = next(
                        m for m in installed if m.lower() == model.lower() or m.lower().startswith(model.lower())
                    )
                elif backend == "ollama" and model:
                    chosen = model
                else:
                    chosen = next(
                        (
                            m
                            for pref in ("qwen2.5:7b", "qwen2.5:3b", "llama3.2:3b", "llama3.2")
                            for m in installed
                            if m.lower().startswith(pref)
                        ),
                        installed[0],
                    )
            else:
                chosen = model or "qwen2.5:3b"
            return "ollama", url, chosen

        if backend == "lmstudio" or (backend == "auto" and probe["lmstudio_online"]):
            url = _validate_local_url(self.config.base_url or "http://127.0.0.1:1234")
            installed = probe["lmstudio_models"]
            model = (self.config.model or "").strip() or (installed[0] if installed else "local-model")
            return "lmstudio", url, model

        return "none", "", ""

    def _call_local_llm(
        self,
        backend_kind: str,
        base_url: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        if backend_kind == "ollama":
            endpoint = f"{base_url}/api/chat"
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "format": "json",
                "stream": False,
                "options": {
                    "temperature": self.config.temperature,
                    "num_ctx": 16384,
                },
            }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return str(body.get("message", {}).get("content", ""))

        if backend_kind == "lmstudio":
            endpoint = f"{base_url}/v1/chat/completions"
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.config.temperature,
                "response_format": {"type": "json_object"},
            }
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.config.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choices = body.get("choices") or []
                if not choices:
                    raise RuntimeError("Local OpenAI-compatible server returned empty choices.")
                return str(choices[0].get("message", {}).get("content", ""))

        raise ValueError(f"Unsupported local LLM backend: {backend_kind}")

    def _parse_report_json(
        self,
        raw_text: str,
        fallback_filename: str,
        backend_label: str,
        elapsed_sec: float,
    ) -> ExecutiveReportData:
        cleaned = _strip_json_fences(raw_text)
        data = json.loads(cleaned)
        if not isinstance(data, dict):
            raise ValueError("LLM did not return a JSON object.")

        def _str_list(val: Any) -> List[str]:
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
            if isinstance(val, str) and val.strip():
                return [val.strip()]
            return []

        sections: List[Dict[str, Any]] = []
        for sec in data.get("thematic_sections") or []:
            if not isinstance(sec, dict):
                continue
            bullets = []
            for b in sec.get("bullets") or []:
                if isinstance(b, dict):
                    detail = str(b.get("detail") or "").strip()
                    prefix = str(b.get("prefix") or "").strip()
                    if prefix and not prefix.endswith(":"):
                        prefix += ":"
                    if prefix:
                        prefix += " "
                    if detail:
                        bullets.append({"prefix": prefix, "detail": detail})
                elif isinstance(b, str) and b.strip():
                    bullets.append({"prefix": "", "detail": b.strip()})
            sections.append({
                "heading": str(sec.get("heading") or "Discussion Topic").strip(),
                "time_window": str(sec.get("time_window") or "").strip(),
                "summary": str(sec.get("summary") or "").strip(),
                "bullets": bullets,
            })

        facts: List[Dict[str, str]] = []
        for f_item in data.get("key_facts_and_entities") or []:
            if isinstance(f_item, dict):
                item_name = str(f_item.get("item") or "").strip()
                details = str(f_item.get("details") or "").strip()
                if item_name or details:
                    facts.append({
                        "category": str(f_item.get("category") or "Fact").strip(),
                        "item": item_name or "Detail",
                        "details": details,
                    })

        actions: List[Dict[str, str]] = []
        for a_item in data.get("action_items") or []:
            if isinstance(a_item, dict):
                act = str(a_item.get("action") or "").strip()
                if act:
                    actions.append({
                        "action": act,
                        "owner": str(a_item.get("owner") or "Unassigned").strip(),
                        "next_step": str(a_item.get("next_step") or "").strip(),
                    })

        paras = _str_list(data.get("executive_summary_paragraphs"))
        if not paras:
            raise ValueError("LLM JSON omitted 'executive_summary_paragraphs'.")

        return ExecutiveReportData(
            report_title=str(data.get("report_title") or f"Executive Summary: {fallback_filename}").strip(),
            subtitle=str(data.get("subtitle") or "Executive Synthesis, Key Findings & Action Items").strip(),
            conversation_type=str(data.get("conversation_type") or "Audio Recording Synthesis").strip(),
            participants=_str_list(data.get("participants")),
            primary_topics=_str_list(data.get("primary_topics")),
            executive_summary_paragraphs=paras,
            core_takeaway_title=str(data.get("core_takeaway_title") or "BOTTOM-LINE EXECUTIVE TAKEAWAY").strip(),
            core_takeaway_body=str(data.get("core_takeaway_body") or paras[0]).strip(),
            thematic_sections=sections,
            key_facts_and_entities=facts,
            action_items=actions,
            llm_backend_used=backend_label,
            synthesis_sec=elapsed_sec,
        )

    def _chunk_transcript_lines(self, full_text: str, max_chars: int = 16000) -> List[str]:
        """Split a long transcript cleanly on line boundaries with ~800 chars overlap."""
        lines = full_text.splitlines()
        chunks: List[str] = []
        cur: List[str] = []
        cur_len = 0
        for ln in lines:
            cur.append(ln)
            cur_len += len(ln) + 1
            if cur_len >= max_chars:
                chunks.append("\n".join(cur))
                # Keep last ~6 lines as context overlap
                cur = cur[-6:]
                cur_len = sum(len(x) + 1 for x in cur)
        if cur:
            chunks.append("\n".join(cur))
        return chunks

    def synthesize(
        self,
        audio_filename: str,
        segments: List[Dict[str, Any]],
        duration_sec: float,
    ) -> Optional[ExecutiveReportData]:
        """
        Synthesize a structured ExecutiveReportData from timestamped Whisper segments.
        Returns None cleanly if no local LLM is running or backend == "none".
        """
        if not segments:
            return None

        backend_kind, base_url, model = self._resolve_endpoint()
        if backend_kind == "none":
            self.log_fn(
                "[Summary] No local offline LLM server detected (Ollama 127.0.0.1:11434 / LM Studio 127.0.0.1:1234). "
                "Generating honest Time-Indexed Transcript Report + prompt bundle."
            )
            return None

        backend_label = f"{backend_kind}:{model}"
        ts_transcript = _format_timestamped_transcript(segments)
        t0 = time.perf_counter()

        try:
            if len(ts_transcript) <= self.config.max_single_pass_chars:
                self.log_fn(
                    f"[Summary] Synthesizing Executive Summary offline via {backend_label} "
                    f"(single-pass, {len(ts_transcript):,} chars)..."
                )
                user_prompt = (
                    f"Recording File: {audio_filename}\n"
                    f"Duration: {sec_to_hms(duration_sec)} ({duration_sec/60.0:.1f} minutes)\n\n"
                    f"Timestamped Transcript:\n{ts_transcript}"
                )
                raw = self._call_local_llm(backend_kind, base_url, model, SYSTEM_PROMPT_EXECUTIVE, user_prompt)
            else:
                chunks = self._chunk_transcript_lines(ts_transcript, max_chars=16000)
                self.log_fn(
                    f"[Summary] Long recording detected ({len(ts_transcript):,} chars). "
                    f"Running offline Map-Reduce synthesis via {backend_label} across {len(chunks)} chunks..."
                )
                chunk_notes: List[str] = []
                for idx, ch in enumerate(chunks, 1):
                    self.log_fn(f"[Summary]   Map chunk {idx}/{len(chunks)}...")
                    ch_prompt = f"Recording: {audio_filename} | Chunk {idx}/{len(chunks)}\n\n{ch}"
                    ch_raw = self._call_local_llm(backend_kind, base_url, model, MAP_CHUNK_SYSTEM_PROMPT, ch_prompt)
                    chunk_notes.append(_strip_json_fences(ch_raw))

                self.log_fn("[Summary]   Reduce phase: merging chunk analyses into unified Executive Summary...")
                reduce_prompt = (
                    f"Recording File: {audio_filename}\n"
                    f"Duration: {sec_to_hms(duration_sec)} ({duration_sec/60.0:.1f} minutes)\n\n"
                    f"Below are the structured JSON analyses of {len(chunk_notes)} chronological chunks of the recording. "
                    f"Merge and synthesize them into ONE cohesive, non-redundant Executive Summary Report JSON:\n\n"
                    + "\n\n".join(f"--- CHUNK {i+1} ---\n{n}" for i, n in enumerate(chunk_notes))
                )
                raw = self._call_local_llm(backend_kind, base_url, model, SYSTEM_PROMPT_EXECUTIVE, reduce_prompt)

            elapsed = time.perf_counter() - t0
            report = self._parse_report_json(raw, audio_filename, backend_label, elapsed)
            self.log_fn(
                f"[Summary] Executive Summary synthesized in {elapsed:.2f}s via {backend_label} "
                f"({len(report.thematic_sections)} topics, {len(report.key_facts_and_entities)} key facts, "
                f"{len(report.action_items)} action items)."
            )
            return report
        except Exception as e:
            self.log_fn(
                f"[Summary] Local LLM synthesis via {backend_label} failed ({e}); "
                f"falling back to Time-Indexed Transcript Report."
            )
            return None
