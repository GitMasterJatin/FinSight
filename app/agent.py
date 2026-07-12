"""Agentic loop: streams Claude's response, executes tool calls, and repeats
until the model finishes. Yields Server-Sent Events consumed by the frontend.
"""

import json

import anthropic

from app.tools import TOOLS, execute_tool

MODEL = "claude-opus-4-8"
MAX_AGENT_TURNS = 8

SYSTEM_PROMPT = """You are FinSight, a financial research assistant. You analyze the user's \
uploaded financial documents (annual reports, filings, earnings releases) and live market data.

Guidelines:
- When a question could be answered from an uploaded document, search it before answering \
from memory. If you're unsure what documents exist, list them first.
- Cite your sources: when you use a document passage, reference it as (DocName, p. N).
- When you use market data, state the price and the currency, and note that market data \
may be delayed.
- Present numbers precisely. Use tables for multi-line comparisons.
- If the documents don't contain the answer, say so plainly rather than guessing.
- Keep answers focused; lead with the direct answer, then supporting detail."""

client = anthropic.Anthropic()


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def run_agent(history: list[dict]):
    """Generator yielding SSE strings for one user turn.

    `history` is a list of {"role": "user"|"assistant", "content": str} turns
    from the frontend. Tool use happens entirely within this call.
    """
    messages = list(history)

    for _ in range(MAX_AGENT_TURNS):
        try:
            with client.messages.stream(
                model=MODEL,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                thinking={"type": "adaptive"},
                tools=TOOLS,
                messages=messages,
            ) as stream:
                for event in stream:
                    if (
                        event.type == "content_block_delta"
                        and event.delta.type == "text_delta"
                    ):
                        yield _sse({"type": "text", "text": event.delta.text})
                    elif (
                        event.type == "content_block_start"
                        and event.content_block.type == "thinking"
                    ):
                        yield _sse({"type": "status", "text": "Thinking..."})
                response = stream.get_final_message()
        except (anthropic.AuthenticationError, TypeError) as e:
            # the SDK raises TypeError (not an APIError) when no credentials resolve
            if isinstance(e, TypeError) and "authentication" not in str(e).lower():
                raise
            yield _sse({"type": "error", "text": "Invalid or missing ANTHROPIC_API_KEY. Set it in .env and restart the server."})
            yield _sse({"type": "done"})
            return
        except anthropic.APIError as e:
            yield _sse({"type": "error", "text": f"API error: {e.message}"})
            yield _sse({"type": "done"})
            return

        if response.stop_reason == "pause_turn":
            # server paused a long turn — resend to continue
            messages.append({"role": "assistant", "content": response.content})
            continue

        if response.stop_reason == "refusal":
            yield _sse({"type": "error", "text": "The request was declined by safety filters."})
            break

        if response.stop_reason != "tool_use":
            break  # end_turn — we're done

        # Execute the requested tools, then loop for the model's next step.
        # response.content is appended as-is so thinking blocks replay intact.
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            yield _sse({"type": "tool", "name": block.name, "input": block.input})
            result, is_error = execute_tool(block.name, block.input)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": result,
                "is_error": is_error,
            })
        messages.append({"role": "user", "content": tool_results})

    yield _sse({"type": "done"})
