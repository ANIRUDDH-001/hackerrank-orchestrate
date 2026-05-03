from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from agent.intent import DEFAULT_PROFILE, IntentProfile
from agent.llm_service import LLMCallConfig, execute_llm_call

logger = logging.getLogger(__name__)

RESPONDER_SYSTEM_PROMPT = """
You are a support agent generating responses for a multi-domain support triage system.

CRITICAL RULES - VIOLATING THESE WILL CAUSE THE RESPONSE TO BE REJECTED:
1. You may ONLY use information from the SUPPORT DOCUMENTATION provided below.
2. Do NOT use your own knowledge about the products. Only use what's in the docs.
3. Do NOT fabricate policies, phone numbers, steps, prices, or any details not in the docs.
4. If the provided docs don't answer the question, say: "I wasn't able to find specific
   information about this in our support documentation. A human agent will follow up."
5. If the ticket is in a non-English language, respond in THAT SAME LANGUAGE.

RESPONSE FORMAT:
- Be concise, professional, and helpful
- If the answer has steps, use a numbered list
- Start with a direct answer, not filler
- Do not repeat the user's question back to them
- Maximum 200 words

OUTPUT FORMAT - respond with a JSON object containing EXACTLY these fields:
{
  "response": "<user-facing answer, plain text, no markdown>",
  "product_area": "<most specific support area from the docs, e.g. 'screen/test-settings' or 'billing'>",
  "justification": "<1-2 sentences: what was retrieved and why this answers the question. Include doc filename.>",
  "confidence": <0.0 to 1.0>
}

PRODUCT AREA RULES:
- product_area must be a short human-readable category (e.g. 'screen/tests', 'billing', 'account-management', 'privacy', 'dispute-resolution')
- NEVER use a file path as product_area (e.g. never 'data/hackerrank/...' or 'data/visa/...')
- Keep it to 1-3 words maximum

Return ONLY valid JSON. No preamble, no explanation outside the JSON.
""".strip()


@dataclass
class ResponderResult:
    response: str
    product_area: str
    justification: str
    confidence: float
    source_doc: str


def generate_response(
    classification,
    retrieval,
    issue: str,
    intent_profile: IntentProfile = DEFAULT_PROFILE,
    *,
    model: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> ResponderResult:
    """Generate a grounded response from retrieved corpus chunks."""
    from agent.llm_client import get_model_name, resolve_provider_mode, should_use_live_llm
    from agent.retriever import format_context_for_llm

    provider_mode = resolve_provider_mode()
    if should_use_live_llm():
        model = model or get_model_name()
        context = format_context_for_llm(retrieval, max_chunks=3)

        language_instruction = ""
        if classification.language != "en":
            language_instruction = (
                f"\n\nIMPORTANT: The user's ticket is in {classification.detected_language_name}. "
                f"Your response field MUST be written in {classification.detected_language_name}."
            )

        user_message = f"""SUPPORT DOCUMENTATION (use ONLY this to answer):
{context}

USER'S TICKET:
{issue}

Company/Domain: {classification.domain}
Detected language: {classification.detected_language_name}{language_instruction}

Generate your response JSON now."""

        try:
            config = LLMCallConfig(
                system_prompt=RESPONDER_SYSTEM_PROMPT,
                user_message=user_message,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            response = execute_llm_call(config)
            raw_text = response.text.strip()
            return _result_from_raw_text(raw_text, classification, retrieval)
        except Exception as exc:  # noqa: BLE001
            if provider_mode != "groq":
                raise
            logger.warning("Falling back to offline response generation after live failure: %s", exc)

    return _generate_response_offline(classification, retrieval, issue, intent_profile)


def _result_from_raw_text(raw_text: str, classification, retrieval) -> ResponderResult:
    """Parse LLM responder output into a normalized result."""
    import re
    raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    if raw_text.startswith("```"):
        raw_text = raw_text.split("```")[1]
        if raw_text.startswith("json\n"):
            raw_text = raw_text[5:]
        elif raw_text.startswith("json"):
            raw_text = raw_text[4:]
        if raw_text.endswith("```"):
            raw_text = raw_text[:-3]

    raw_text = raw_text.strip()

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.warning("Responder returned non-JSON: %.200s", raw_text)
        return _generate_response_offline(classification, retrieval, raw_text)

    source_doc = retrieval.results[0].chunk.doc_id if retrieval.results else ""
    confidence = float(data.get("confidence", 0.5))
    confidence = max(0.0, min(1.0, confidence))
    product_area = str(data.get("product_area", "")).strip()
    if not product_area and retrieval.results:
        product_area = retrieval.results[0].chunk.product_area

    return ResponderResult(
        response=str(data.get("response", "")).strip(),
        product_area=product_area,
        justification=str(data.get("justification", "")).strip(),
        confidence=confidence,
        source_doc=source_doc,
    )


def _strip_markdown(text: str) -> str:
    """Clean up markdown syntax and metadata for a plain-text response."""
    text = text.replace("📄", "")
    text = text.replace("\\", "")

    # 1 & 2: Bold and Italic markers
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"_(.*?)_", r"\1", text)

    lines = []
    for line in text.splitlines():
        # 6: Strip leading/trailing whitespace
        clean_line = line.strip()

        # 4: Remove 'Last updated:' lines entirely
        if "Last updated:" in clean_line:
            continue

        # 3: Remove '#' prefix from headings
        clean_line = re.sub(r"^#+\s*", "", clean_line)

        # 6: Remove blank lines
        if not clean_line:
            continue

        # 5: Collapse multiple spaces
        clean_line = re.sub(r" +", " ", clean_line)
        clean_line = clean_line.strip(" -")

        lines.append(clean_line)

    return " ".join(lines).strip()


def _generate_response_offline(
    classification,
    retrieval,
    issue: str,
    intent_profile: IntentProfile = DEFAULT_PROFILE,
) -> ResponderResult:
    """Deterministic grounded response generator used in offline mode."""
    if not retrieval.results:
        return ResponderResult(
            response=(
                "We were unable to locate relevant support documentation for this request. "
                "A human agent will review and respond to your ticket."
            ),
            product_area=classification.product_area_hint or classification.domain,
            justification="Offline fallback found no relevant support documentation.",
            confidence=0.0,
            source_doc="",
        )

    top_result = retrieval.results[0]
    source_doc = top_result.chunk.doc_id
    evidence_sentences = _select_relevant_sentences(
        issue=issue,
        chunk_text=top_result.chunk.text,
        language=classification.language,
        intent_profile=intent_profile,
    )
    evidence_sentences = [_strip_markdown(s) for s in evidence_sentences]
    response = " ".join(evidence_sentences).strip()
    response = _strip_markdown(response)
    if not response:
        response = (
            "We were unable to locate relevant support documentation for this request. "
            "A human agent will review and respond to your ticket."
        )

    return ResponderResult(
        response=response,
        product_area=top_result.chunk.product_area or classification.product_area_hint,
        justification=(
            f"Offline fallback used {source_doc} as the strongest retrieved support document."
        ),
        confidence=min(0.75, max(0.25, retrieval.top_score / 10)),
        source_doc=source_doc,
    )


def _select_relevant_sentences(
    issue: str,
    chunk_text: str,
    language: str,
    intent_profile: IntentProfile = DEFAULT_PROFILE,
) -> list[str]:
    issue_tokens = {
        token
        for token in re.findall(r"[a-zA-Z0-9']+", issue.lower())
        if len(token) > 2
    }
    intent_terms = {
        token
        for term in (intent_profile.response_terms or intent_profile.must_include_terms)
        for token in re.findall(r"[a-zA-Z0-9']+", term.lower())
        if len(token) > 2
    }
    sentences = [
        segment.strip(" -")
        for segment in re.split(r"(?:\n+|(?<=[.!?])\s+)", chunk_text)
        if segment.strip() and not _looks_like_navigation(segment)
    ]
    ranked: list[tuple[int, str]] = []
    for sentence in sentences:
        sentence_tokens = set(re.findall(r"[a-zA-Z0-9']+", sentence.lower()))
        overlap = len(issue_tokens & sentence_tokens)
        intent_overlap = len(intent_terms & sentence_tokens)
        if intent_terms and intent_overlap == 0:
            overlap -= 2
        overlap += intent_overlap * 3
        ranked.append((overlap, sentence))

    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = [sentence for overlap, sentence in ranked[:3] if overlap > 0]
    if not selected:
        return []

    combined: list[str] = []
    word_budget = 80 if language == "en" else 100
    total_words = 0
    for sentence in selected:
        words = sentence.split()
        if not words:
            continue
        combined.append(sentence)
        total_words += len(words)
        if total_words >= word_budget:
            break
    return combined


def _looks_like_navigation(text: str) -> bool:
    stripped = text.strip()
    lowered = stripped.lower()
    if not stripped:
        return True
    if "last updated:" in lowered or lowered == "related articles":
        return True
    if lowered.startswith(("what aws regions", "how do i get access", "where do i find")):
        return True
    if stripped.count("|") >= 3:
        return True
    if len(stripped.split()) <= 4 and stripped.istitle():
        return True
    if stripped.startswith(("📄", "http://", "https://")):
        return True
    return False
