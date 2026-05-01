from __future__ import annotations

import json
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

RESPONDER_SYSTEM_PROMPT = """
You are a support agent generating responses for a multi-domain support triage system.

CRITICAL RULES — VIOLATING THESE WILL CAUSE THE RESPONSE TO BE REJECTED:
1. You may ONLY use information from the SUPPORT DOCUMENTATION provided below.
2. Do NOT use your own knowledge about the products. Only use what's in the docs.
3. Do NOT fabricate policies, phone numbers, steps, prices, or any details not in the docs.
4. If the provided docs don't answer the question, say: "I wasn't able to find specific
   information about this in our support documentation. A human agent will follow up."
5. If the ticket is in a non-English language, respond in THAT SAME LANGUAGE.

RESPONSE FORMAT:
- Be concise, professional, and helpful
- If the answer has steps, use a numbered list
- Start with a direct answer, not "Thank you for contacting us" or other filler
- Do not repeat the user's question back to them
- Maximum 200 words

OUTPUT FORMAT — respond with a JSON object containing EXACTLY these fields:
{
  "response": "<user-facing answer, plain text, no markdown>",
  "product_area": "<most specific support area from the docs, e.g. 'screen/test-settings' or 'billing'>",
  "justification": "<1-2 sentences: what was retrieved and why this answers the question. Include doc filename.>",
  "confidence": <0.0 to 1.0>
}

Return ONLY valid JSON. No preamble, no explanation outside the JSON.
""".strip()

@dataclass
class ResponderResult:
    """Output of the responder. Used to populate output.csv fields."""
    response: str           # User-facing answer (goes into response column)
    product_area: str       # Support area (goes into product_area column)
    justification: str      # Routing rationale (goes into justification column)
    confidence: float       # 0-1 confidence score
    source_doc: str         # The primary source document filename (for audit)

def generate_response(
    classification,           # ClassificationResult
    retrieval,                # RetrievalResult
    issue: str,
    *,
    model: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> ResponderResult:
    """
    Generate a grounded response from retrieved corpus chunks.

    Makes exactly one LLM call. The LLM is constrained to use ONLY the
    provided corpus excerpts — parametric knowledge is explicitly forbidden.

    Args:
        classification: Output from classifier (domain, language, etc.)
        retrieval: Output from retriever (chunks + scores)
        issue: Original issue text
        model: Override model name (default from env)
        max_tokens: Max response tokens
        temperature: Sampling temp (default 0 for determinism)

    Returns:
        ResponderResult with response, product_area, justification, confidence
    """
    from agent.llm_client import get_llm_client, get_model_name
    from agent.retriever import format_context_for_llm

    model = model or get_model_name()
    client = get_llm_client()

    # Format retrieved docs as context
    context = format_context_for_llm(retrieval, max_chunks=3)

    # Include language instruction if non-English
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

    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=RESPONDER_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    raw_text = response.content[0].text.strip()

    # Parse JSON (handle potential code fence wrapping)
    if raw_text.startswith("```"):
        raw_text = raw_text.split("```")[1]
        if raw_text.startswith("json"):
            raw_text = raw_text[4:]
        elif raw_text.endswith("```"):
            raw_text = raw_text[:-3].strip() # in case there is trailing backticks if it was completely wrapped

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.warning(f"Responder returned non-JSON: {raw_text[:200]}")
        # Graceful fallback — use the raw text as the response
        return ResponderResult(
            response=raw_text[:500] if raw_text else "Unable to generate response.",
            product_area=classification.product_area_hint or classification.domain,
            justification="Response generated from corpus but JSON parsing failed.",
            confidence=0.3,
            source_doc="",
        )

    # Extract source doc from top retrieval result
    source_doc = ""
    if retrieval.results:
        source_doc = retrieval.results[0].chunk.doc_id

    confidence = float(data.get("confidence", 0.5))
    confidence = max(0.0, min(1.0, confidence))

    return ResponderResult(
        response=data.get("response", ""),
        product_area=data.get("product_area", classification.product_area_hint),
        justification=data.get("justification", ""),
        confidence=confidence,
        source_doc=source_doc,
    )
