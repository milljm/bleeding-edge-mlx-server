"""Strip Harmony / MiniMax / gpt-oss channel wrappers from model output.

MiniMax-M2.7 / M3 (Hugging Face templates) wrap thinking in ``<think>`` /
``<mm:think>`` and put the opener in the *prompt*, so the first generated
tokens are thinking text and the closer ``</think>`` is the switch to the
answer. ConfigI / gpt-oss use Harmony ``<|channel|>`` tokens instead.

Edge keeps OpenAI ``content`` as the final answer and puts analysis in
``reasoning_content``. If a MiniMax generation never emits a think/Harmony
closer, the buffered analysis is promoted back to ``content`` so clients
do not see an empty reply.

``fold_reasoning`` (Settings → Reason as response) routes that analysis
channel onto ``content`` as tokens arrive and drops a trailing replay, for
checkpoints that generate on reasoning with no think tags. mlx-lm emits
that channel as ``delta.reasoning``; DeepSeek-style servers use
``reasoning_content``. Fold reads both.
"""

from __future__ import annotations

import re
from typing import Any
from mlx_edge.replace import LiteralReplacer
from mlx_edge.tools import (
    extract_tool_markup,
    incomplete_special_start,
    incomplete_tool_start,
    openai_tool_call,
    parse_harmony_recipient,
    parse_tool_args,
    normalize_minimax_text,
)

TOKEN = re.compile(r"<\|[a-zA-Z0-9_-]+\|>")
ROLE = re.compile(r"^(assistant|user|system|tool|developer)\b")
CHANNEL_NAME = re.compile(r"^(analysis|commentary|final|tool)\b")
THINK_OPEN = re.compile(r"<think>|<mm:think>", re.I)
THINK_CLOSE = re.compile(r"</think>|</mm:think>", re.I)

# Incomplete Harmony or think tag at a chunk boundary.
INCOMPLETE = re.compile(
    r"(?:<\|[a-zA-Z0-9_-]*|<\|?|</(?:mm:)?(?:think|thin|thi|th|t)?|<(?:mm:)?(?:think|thin|thi|th|t)?|</?mm:?)$",
    re.I,
)

# mlx-lm: `reasoning`. DeepSeek / vLLM-compat: `reasoning_content`.
REASON_KEYS = ("reasoning_content", "reasoning")
_MARKDOWN = re.compile(r"[*_`#>\[\]()]+")
_SPACE = re.compile(r"\s+")


def _plain(text: str) -> str:
    return _SPACE.sub(" ", _MARKDOWN.sub(" ", text)).strip().lower()


def _one_copy(reasoning: str, content: str) -> str:
    """If both fields carry the same blob (alias or trailing dump), keep one."""
    if not reasoning:
        return content
    if not content:
        return reasoning
    if content == reasoning or content.strip() == reasoning.strip():
        return reasoning
    if content.startswith(reasoning):
        return content
    if reasoning.startswith(content):
        return reasoning
    if _plain(content) == _plain(reasoning):
        return reasoning
    return reasoning + content


def _is_replay(chunk: str, emitted: str) -> bool:
    if not chunk or not emitted:
        return False
    if chunk == emitted or chunk.strip() == emitted.strip():
        return True
    plain_c, plain_e = _plain(chunk), _plain(emitted)
    if plain_c and plain_e and plain_c == plain_e:
        return True
    # Trailing dump is often markdown-stripped and arrives as one blob.
    if plain_c and plain_e and len(plain_c) > 40 and (plain_c in plain_e or plain_e in plain_c):
        return True
    return False


def native_reasoning(obj: dict[str, Any]) -> str:
    """Collect reasoning text from any vendor field, without concatenating aliases."""
    parts: list[str] = []
    for key in REASON_KEYS:
        val = obj.get(key)
        if isinstance(val, str) and val and val not in parts:
            parts.append(val)
    if len(parts) >= 2:
        return _one_copy(parts[0], parts[1])
    return parts[0] if parts else ""


def strip_reasoning_fields(obj: dict[str, Any]) -> None:
    for key in REASON_KEYS:
        obj.pop(key, None)


def _advance_code(
    text: str, fence: bool = False, inline_run: int = 0, bol: bool = True
) -> tuple[bool, int, bool]:
    i = 0
    n = len(text)
    while i < n:
        if fence:
            if text.startswith("```", i):
                fence = False
                i += 3
                bol = False
                continue
            bol = text[i] == "\n"
            i += 1
            continue
        if inline_run:
            if text[i] == "`":
                j = i
                while j < n and text[j] == "`":
                    j += 1
                if j - i == inline_run:
                    inline_run = 0
                    i = j
                    bol = False
                    continue
                i = j
                bol = False
                continue
            bol = text[i] == "\n"
            i += 1
            continue
        if text[i] == "`":
            j = i
            while j < n and text[j] == "`":
                j += 1
            run = j - i
            at_line = bol if i == 0 else text[i - 1] == "\n"
            if run >= 3 and at_line:
                fence = True
                i = j
                bol = False
                continue
            inline_run = run
            i = j
            bol = False
            continue
        bol = text[i] == "\n"
        i += 1
    return fence, inline_run, bol


def _in_markdown_code(
    buf: str, at: int, fence: bool = False, inline_run: int = 0, bol: bool = True
) -> bool:
    """True if index ``at`` sits inside a fenced block or inline code span.

    Models often *talk about* ``<think>`` / Harmony tokens inside backticks.
    Those must stay in the reply, not switch channels.
    """
    fence, inline_run, _ = _advance_code(buf[: max(at, 0)], fence, inline_run, bol)
    return fence or bool(inline_run)


def _next_tag(
    buf: str, fence: bool = False, inline_run: int = 0, bol: bool = True
) -> tuple[int, int, str, str] | None:
    pos = 0
    while pos < len(buf):
        hits: list[tuple[int, int, str, str]] = []
        for rx, kind in ((TOKEN, "harmony"), (THINK_OPEN, "think_open"), (THINK_CLOSE, "think_close")):
            match = rx.search(buf, pos)
            if match:
                hits.append((match.start(), match.end(), kind, match.group(0)))
        if not hits:
            return None
        hits.sort(key=lambda row: row[0])
        start, end, kind, raw = hits[0]
        if _in_markdown_code(buf, start, fence, inline_run, bol):
            pos = end
            continue
        return start, end, kind, raw
    return None


def _incomplete_start(
    buf: str, fence: bool = False, inline_run: int = 0, bol: bool = True
) -> int | None:
    match = INCOMPLETE.search(buf)
    special = incomplete_special_start(buf)
    starts = []
    if match and match.end() == len(buf) and not _in_markdown_code(
        buf, match.start(), fence, inline_run, bol
    ):
        starts.append(match.start())
    if special is not None:
        starts.append(special)
    return min(starts) if starts else None


class HarmonyFilter:  # pylint: disable=too-many-instance-attributes
    """Streaming think/Harmony/tool-call filter; one instance per request."""

    def __init__(
        self,
        assume_analysis: bool = False,
        parse_tools: bool = True,
        fold_reasoning: bool = False,
        replace_content: list[tuple[str, str]] | None = None,
        replace_reasoning: list[tuple[str, str]] | None = None,
    ) -> None:
        self.buf = ""
        # MiniMax-M2.7's HF template already wrote `<think>\n` in the prompt,
        # so generation starts *inside* a think block. Qwen/Llama stay in
        # content unless they emit tags themselves.
        self.assume = assume_analysis
        self.parse_tools = parse_tools
        self.fold_reasoning = fold_reasoning
        self.mode = "analysis" if assume_analysis else "content"
        self.seen_channel = False
        self.seen_think = False
        self.held = ""
        self._folded = ""
        self.tool_calls: list[dict[str, Any]] = []
        self._pending_tools: list[dict[str, Any]] = []
        self._tool_name: str | None = None
        self._tool_buf = ""
        self._channel_header = ""
        self.saw_tools = False
        self._content_rep = LiteralReplacer(replace_content)
        self._reason_rep = LiteralReplacer(replace_reasoning)
        self._fence = False
        self._inline_run = 0
        self._bol = True
        # Set once the engine streams on delta.reasoning / reasoning_content.
        # After that, content is the user-visible reply — do not mine it for
        # think/Harmony tags (models talk about ``<think>`` in prose).
        self.seen_native_reason = False

    def _rewrite_channels(self, content: str, reasoning: str, flush: bool = False) -> tuple[str, str]:
        content = self._content_rep.push(content or "")
        reasoning = self._reason_rep.push(reasoning or "")
        if flush:
            content += self._content_rep.flush()
            reasoning += self._reason_rep.flush()
        return content, reasoning

    def take_tool_calls(self) -> list[dict[str, Any]]:
        out = self._pending_tools
        self._pending_tools = []
        return out

    def fold_out(self, content: str, reasoning: str) -> tuple[str, str]:
        """Move reasoning onto content and drop a trailing replay of the same text.

        Some checkpoints stream every token on ``reasoning`` /
        ``reasoning_content`` and, with no think tags, copy that blob into
        ``content`` at EOS. Folding makes them look like a model that never
        had a reasoning stream.
        """
        if not self.fold_reasoning:
            return content, reasoning
        chunk = _one_copy(reasoning or "", content or "")
        if not chunk:
            return "", ""
        emitted = self._folded
        if not emitted:
            self._folded = chunk
            return chunk, ""
        if _is_replay(chunk, emitted):
            return "", ""
        if chunk.startswith(emitted):
            extra = chunk[len(emitted) :]
            if not extra:
                return "", ""
            self._folded += extra
            return extra, ""
        if emitted.startswith(chunk):
            return "", ""
        self._folded += chunk
        return chunk, ""

    def _add_tools(self, calls: list[dict[str, Any]]) -> None:
        if not calls:
            return
        start = len(self.tool_calls)
        for i, call in enumerate(calls):
            row = dict(call)
            row["index"] = start + i
            self.tool_calls.append(row)
            self._pending_tools.append(row)
        self.saw_tools = True

    def push(self, text: str) -> tuple[str, str]:
        """Consume one text chunk; returns (content, reasoning) emitted."""
        if not text:
            return "", ""
        if self.seen_native_reason:
            return self._push_user_content(text)
        self.buf += text
        self.buf = normalize_minimax_text(self.buf)
        content: list[str] = []
        reasoning: list[str] = []
        while self.buf:
            tag = _next_tag(self.buf, self._fence, self._inline_run, self._bol)
            if tag:
                start, end, kind, raw = tag
                self._emit(self.buf[:start], content, reasoning)
                if kind == "harmony":
                    self._token(raw)
                elif kind == "think_open":
                    self.seen_think = True
                    self.mode = "analysis"
                else:
                    self.seen_think = True
                    self.mode = "content"
                self.buf = self.buf[end:]
                continue
            hold = _incomplete_start(self.buf, self._fence, self._inline_run, self._bol)
            tool_hold = self._tool_hold_index()
            cuts = [i for i in (hold, tool_hold) if i is not None]
            if cuts:
                cut = min(cuts)
                if cut > 0:
                    self._emit(self.buf[:cut], content, reasoning)
                    self.buf = self.buf[cut:]
                break
            self._emit(self.buf, content, reasoning)
            self.buf = ""
            break
        content_s = "".join(content)
        reasoning_s = "".join(reasoning)
        if self.parse_tools:
            content_s, extra = extract_tool_markup(content_s)
            self._add_tools(extra)
            reasoning_s, extra_r = extract_tool_markup(reasoning_s)
            self._add_tools(extra_r)
        confirmed = self.seen_think or self.seen_channel
        if self.assume and not confirmed and not self.fold_reasoning:
            # Stream thinking live as reasoning; remember it so flush can
            # promote to content if MiniMax never emits a closer.
            blob = content_s + reasoning_s
            self.held += blob
            return self._rewrite_channels("", blob)
        if self.held:
            # Already streamed as reasoning — do not re-emit on the switch.
            self.held = ""
        return self._rewrite_channels(content_s, reasoning_s)

    def flush(self) -> tuple[str, str]:
        """Emit everything held back; returns (content, reasoning)."""
        content: list[str] = []
        reasoning: list[str] = []
        if self.buf:
            self._emit(self.buf, content, reasoning)
            self.buf = ""
        self._finish_tool()
        content_s = "".join(content)
        reasoning_s = "".join(reasoning)
        if self.parse_tools:
            content_s, extra = extract_tool_markup(content_s)
            self._add_tools(extra)
            reasoning_s, extra_r = extract_tool_markup(reasoning_s)
            self._add_tools(extra_r)
        blob = self.held + content_s + reasoning_s
        self.held = ""
        if self.assume and not self.seen_think and not self.seen_channel and not self.fold_reasoning:
            leftover = blob
            if self.parse_tools:
                leftover, more = extract_tool_markup(blob)
                self._add_tools(more)
            return self._rewrite_channels(leftover, "", flush=True)
        return self._rewrite_channels(content_s, reasoning_s, flush=True)

    def feed_reasoning(self, text: str) -> str:
        if text:
            self.seen_native_reason = True
        return self._reason_rep.push(text or "")

    def _push_user_content(self, text: str) -> tuple[str, str]:
        """Content after a native reasoning stream is the reply — no think split."""
        self.mode = "content"
        self.buf += text
        chunk = self.buf
        hold = self._tool_hold_index() if self.parse_tools else None
        if hold is not None:
            if hold > 0:
                visible, extra = extract_tool_markup(chunk[:hold]) if self.parse_tools else (chunk[:hold], [])
                self._add_tools(extra)
                self.buf = chunk[hold:]
                return self._rewrite_channels(visible, "")
            return "", ""
        self.buf = ""
        if self.parse_tools:
            chunk, extra = extract_tool_markup(chunk)
            self._add_tools(extra)
        return self._rewrite_channels(chunk, "")

    def _tool_hold_index(self) -> int | None:
        """Hold an unclosed tool block only in the *answer*, never while thinking.

        MiniMax-M2 drafts ``<minimax:tool_call>`` inside ``<think>``. Buffering
        that used to freeze the rest of the generation and dump it at EOS.
        """
        if not self.parse_tools:
            return None
        if self.mode == "analysis":
            return None
        return incomplete_tool_start(self.buf)

    def _finish_tool(self) -> None:
        if not self._tool_name:
            self._tool_buf = ""
            return
        self._add_tools([openai_tool_call(self._tool_name, parse_tool_args(self._tool_buf))])
        self._tool_name = None
        self._tool_buf = ""

    def _token(self, token: str) -> None:
        name = token[2:-2]
        if name == "channel":
            self.seen_channel = True
            self.mode = "skip_channel"
            self._channel_header = ""
            return
        if name == "start":
            self.mode = "skip_role"
            return
        if name == "message":
            self._apply_channel_header()
            if self._tool_name:
                self.mode = "tool_args"
            elif self.mode == "skip_role":
                self.mode = "content"
            elif self.mode in {"skip_channel", "skip_constrain"}:
                self.mode = "analysis"
            return
        if name == "constrain":
            self._apply_channel_header()
            self.mode = "skip_constrain"
            return
        if name == "call":
            self._finish_tool()
            self.mode = "skip_role"
            return
        if name in {"end", "return"}:
            if self._tool_name:
                self._finish_tool()
            self.mode = "skip_role"
            return

    def _apply_channel_header(self) -> None:
        header = self._channel_header
        self._channel_header = ""
        if not header:
            return
        recipient = parse_harmony_recipient(header)
        if recipient and recipient not in {"functions", "function"}:
            self._tool_name = recipient
            self._tool_buf = ""
            return
        match = CHANNEL_NAME.match(header.lstrip())
        channel = match.group(1) if match else ""
        if channel in {"analysis", "commentary"}:
            self.mode = "analysis"
        elif channel:
            self.mode = "content"

    def _emit(self, text: str, content: list[str], reasoning: list[str]) -> None:
        if not text:
            return
        if self.mode not in {"skip_channel", "skip_constrain", "skip_role"}:
            self._fence, self._inline_run, self._bol = _advance_code(
                text, self._fence, self._inline_run, self._bol
            )
        if self.mode == "skip_channel":
            self._channel_header += text
            return
        if self.mode == "skip_constrain":
            # Drop the "json" type token; args follow <|message|>.
            return
        if self.mode == "tool_args":
            self._tool_buf += text
            return
        if self.mode == "skip_role":
            stripped = text.lstrip()
            match = ROLE.match(stripped)
            if match:
                rest = stripped[match.end() :]
                self.mode = "content"
                if rest:
                    self._emit(rest, content, reasoning)
                return
            self.mode = "content"
        if self.mode == "analysis":
            reasoning.append(text)
            return
        content.append(text)


def filter_text(text: str, assume_analysis: bool = False, fold_reasoning: bool = False) -> tuple[str, str]:
    filt = HarmonyFilter(assume_analysis=assume_analysis, fold_reasoning=fold_reasoning)
    content, reasoning = filt.push(text)
    more_c, more_r = filt.flush()
    content, reasoning = content + more_c, reasoning + more_r
    if fold_reasoning:
        return filt.fold_out(content, reasoning)
    if assume_analysis and not filt.seen_think and not filt.seen_channel:
        return (content or reasoning), ""
    return content, reasoning


def looks_like_harmony(text: str) -> bool:
    if not text:
        return False
    return "<|channel|>" in text or "<|message|>" in text or "<|start|>" in text


def looks_like_think(text: str) -> bool:
    if not text:
        return False
    lower = text.lower()
    return "<think>" in lower or "</think>" in lower or "<mm:think>" in lower or "</mm:think>" in lower


def looks_like_tools(text: str) -> bool:
    if not text:
        return False
    lower = text.lower()
    return (
        "<minimax:tool_call>" in lower
        or "</minimax:tool_call>" in lower
        or "<tool_call>" in lower
        or "]<]minimax" in lower
        or "<invoke" in lower
        or bool(re.search(r"(?<!<)invoke\s+name\s*=", lower))
    )


def assume_think_start(*names: str) -> bool:
    """HF MiniMax-M2.7 / M3 templates put ``<think>`` in the prompt.

    Generation then starts *inside* thinking, so the filter must treat the
    first tokens as analysis. ConfigI / gpt-oss are Harmony and start in
    the final channel — those tokens are already the answer.
    """
    blob = " ".join(n for n in names if n).lower()
    if "configi" in blob or "gpt-oss" in blob or "gpt_oss" in blob or "harmony" in blob:
        return False
    return "minimax" in blob


def rewrite_choice_delta(delta: dict[str, Any], filt: HarmonyFilter) -> dict[str, Any] | None:  # pylint: disable=too-many-branches
    """Rewrite an OpenAI delta in-place. Returns the delta, or None to drop the event."""
    raw = delta.get("content")
    native_in = native_reasoning(delta)
    native_out = filt.feed_reasoning(native_in) if native_in else ""
    if isinstance(raw, str):
        content, reasoning = filt.push(raw)
        if native_out:
            reasoning = native_out + (reasoning or "")
        out: dict[str, Any] = {k: v for k, v in delta.items() if k != "content"}
        strip_reasoning_fields(out)
        if reasoning:
            out["reasoning_content"] = reasoning
        if content:
            out["content"] = content
        elif "content" in delta and not reasoning and delta.get("finish_reason"):
            out["content"] = ""
    else:
        out = dict(delta)
        if native_in:
            for key in REASON_KEYS:
                if key in out:
                    if native_out:
                        out[key] = native_out
                    else:
                        out.pop(key, None)
            if native_out and "reasoning_content" not in out:
                out["reasoning_content"] = native_out
    if filt.fold_reasoning:
        folded_c = out.get("content") if isinstance(out.get("content"), str) else ""
        folded_r = native_reasoning(out)
        folded_c, folded_r = filt.fold_out(folded_c, folded_r)
        strip_reasoning_fields(out)
        if folded_r:
            out["reasoning_content"] = folded_r
        if folded_c:
            out["content"] = folded_c
        else:
            out.pop("content", None)
    else:
        reason = native_reasoning(out)
        if reason:
            out["reasoning_content"] = reason
    tools = filt.take_tool_calls()
    if tools:
        prev_tools = out.get("tool_calls")
        merged = list(prev_tools) if isinstance(prev_tools, list) else []
        merged.extend(tools)
        out["tool_calls"] = merged
        if filt.saw_tools and out.get("finish_reason") == "stop":
            out["finish_reason"] = "tool_calls"
    if (
        "content" not in out
        and "reasoning_content" not in out
        and "reasoning" not in out
        and "tool_calls" not in out
        and not out.get("finish_reason")
    ):
        if not out:
            return None
        if set(out) <= {"role"}:
            return out
        if not out:
            return None
    return out


def rewrite_message(
    message: dict[str, Any],
    assume_analysis: bool = False,
    parse_tools: bool = True,
    fold_reasoning: bool = False,
    replace_content: list[tuple[str, str]] | None = None,
    replace_reasoning: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Rewrite one non-streaming message: channels, tools, reasoning, replaces."""
    raw = message.get("content")
    native_reason = native_reasoning(message)
    needs_filter = isinstance(raw, str) and (
        looks_like_harmony(raw) or looks_like_think(raw) or looks_like_tools(raw) or assume_analysis
    )
    has_replace = bool(replace_content or replace_reasoning)
    if not needs_filter:
        if not has_replace:
            if fold_reasoning and native_reason:
                out = dict(message)
                content = raw if isinstance(raw, str) else ""
                folded, _ = HarmonyFilter(fold_reasoning=True).fold_out(content, native_reason)
                out["content"] = folded
                strip_reasoning_fields(out)
                return out
            if native_reason and "reasoning_content" not in message:
                out = dict(message)
                out["reasoning_content"] = native_reason
                return out
            return message
        filt = HarmonyFilter(
            fold_reasoning=fold_reasoning,
            replace_content=replace_content,
            replace_reasoning=replace_reasoning,
        )
        content, reasoning = filt.push(raw if isinstance(raw, str) else "")
        if native_reason:
            reasoning = (reasoning or "") + filt.feed_reasoning(native_reason)
        more_c, more_r = filt.flush()
        content, reasoning = content + more_c, reasoning + more_r
        if fold_reasoning:
            content, reasoning = filt.fold_out(content, reasoning)
        out = dict(message)
        if isinstance(raw, str) or content:
            out["content"] = content
        strip_reasoning_fields(out)
        if reasoning:
            out["reasoning_content"] = reasoning
        return out
    filt = HarmonyFilter(
        assume_analysis=assume_analysis,
        parse_tools=parse_tools,
        fold_reasoning=fold_reasoning,
        replace_content=replace_content,
        replace_reasoning=replace_reasoning,
    )
    content, reasoning = filt.push(raw if isinstance(raw, str) else "")
    if native_reason:
        reasoning = (reasoning or "") + filt.feed_reasoning(native_reason)
    more_c, more_r = filt.flush()
    content, reasoning = content + more_c, reasoning + more_r
    if fold_reasoning:
        content, reasoning = filt.fold_out(content, reasoning)
    out = dict(message)
    out["content"] = content
    strip_reasoning_fields(out)
    if reasoning:
        out["reasoning_content"] = reasoning
    tools = filt.take_tool_calls() or list(filt.tool_calls)
    if tools:
        existing = out.get("tool_calls")
        merged = list(existing) if isinstance(existing, list) else []
        merged.extend(tools)
        out["tool_calls"] = merged
        if not out.get("content"):
            out["content"] = None
    return out


def rewrite_completion_payload(
    payload: dict[str, Any],
    filt: HarmonyFilter | None = None,
    assume_analysis: bool = False,
    parse_tools: bool = True,
    fold_reasoning: bool = False,
    replace_content: list[tuple[str, str]] | None = None,
    replace_reasoning: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Apply the channel filter across a whole chat.completion payload."""
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return payload
    filt = filt or HarmonyFilter(
        assume_analysis=assume_analysis,
        parse_tools=parse_tools,
        fold_reasoning=fold_reasoning,
        replace_content=replace_content,
        replace_reasoning=replace_reasoning,
    )
    out_choices = []
    for choice in choices:
        if not isinstance(choice, dict):
            out_choices.append(choice)
            continue
        row = dict(choice)
        if isinstance(row.get("delta"), dict):
            delta = rewrite_choice_delta(dict(row["delta"]), filt)
            if delta is None:
                continue
            row["delta"] = delta
            if filt.saw_tools and row.get("finish_reason") == "stop":
                row["finish_reason"] = "tool_calls"
                if delta.get("finish_reason") == "stop":
                    delta["finish_reason"] = "tool_calls"
        if isinstance(row.get("message"), dict):
            row["message"] = rewrite_message(
                dict(row["message"]),
                assume_analysis=assume_analysis,
                parse_tools=filt.parse_tools,
                fold_reasoning=filt.fold_reasoning,
            )
            msg = row["message"]
            if isinstance(msg, dict) and msg.get("tool_calls") and row.get("finish_reason") in {None, "stop"}:
                row["finish_reason"] = "tool_calls"
        out_choices.append(row)
    payload = dict(payload)
    payload["choices"] = out_choices
    return payload
