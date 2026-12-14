#!/usr/bin/env python3
"""V4.1 prompt-encoding conformance cases from a checkpoint's own encoding.py.

Imports SNAPSHOT/encoding/encoding.py (the checkpoint's reference encoder) and
renders a fixed set of OpenAI chat cases through `encode_messages`: the render
cases of DeepSeek-V4.1-Flash-1017 / 1214's encoding/test_encoding.py that the
OpenAI chat API can express, plus the checkpoint's encoding/tests fixtures
truncated to their last user or tool turn (an API request always ends there).
When the checkpoint exposes `tokenize_prompt` (1214+), also records the
control-token isolation cases, exact UTF-8 literal byte spans, and reference
token IDs from `tokenize_prompt(prompt, tokenizer)`.
Writes JSON {checkpoint, encoding_sha256, cases: [{id, request, prompt, ...}]}
for cuteafd-api's conformance test (rust/crates/cuteafd-api/tests/fixtures/).

    encoding-conformance.py --snapshot SNAP --checkpoint ORG/NAME --out FILE.json

Each request carries an explicit numeric reasoning_effort in thinking mode, so
the rendered effort line does not depend on a server's named-effort policy.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

LOOKUP = {"type": "function", "function": {"name": "lookup", "description": "Look up a value",
          "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}}}}
LOOKUP_LITERAL_TOKENS = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Returns <｜ref｜> matches and <think> or ｜DSML｜ notes",
        "parameters": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Accepts <｜User｜> and </think> literally"},
                "boxes": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
}


def call(call_id: str, name: str = "lookup", arguments: str = "{}") -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def unit_cases() -> list[dict]:
    """Render cases mirrored from 1017's encoding/test_encoding.py."""
    drop = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "", "reasoning_content": "r2", "tool_calls": [call("c1")]},
        {"role": "tool", "tool_call_id": "c1", "content": "value"},
    ]
    return [
        # test_v41_drop_thinking_without_tools, both assertions.
        dict(id="drop_thinking_tool_result_continues_turn", messages=drop, thinking=True, effort=50),
        dict(id="drop_thinking_next_user_turn", thinking=True, effort=50,
             messages=drop + [{"role": "assistant", "content": "a3", "reasoning_content": "r3"},
                              {"role": "user", "content": "q3"}]),
        # The same histories with tools declared keep every turn's reasoning.
        dict(id="tools_keep_reasoning_across_turns", thinking=True, effort=50, tools=[LOOKUP],
             messages=drop + [{"role": "assistant", "content": "a3", "reasoning_content": "r3"},
                              {"role": "user", "content": "q3"}]),
        # Several tool results in one turn, then a user follow-up in the same block.
        dict(id="drop_thinking_tool_results_then_user_text", thinking=True, effort=50,
             messages=[{"role": "user", "content": "q1"},
                       {"role": "assistant", "content": "", "reasoning_content": "r1", "tool_calls": [call("a"), call("b")]},
                       {"role": "tool", "tool_call_id": "b", "content": "rb"},
                       {"role": "tool", "tool_call_id": "a", "content": "ra"},
                       {"role": "user", "content": "q2"}]),
        # test_v41_mid_conversation_system_message.
        dict(id="mid_conversation_system_message", thinking=True, effort=88,
             messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "q1"},
                       {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
                       {"role": "system", "content": "mid sys"}]),
        # test_v41_leading_system_message_uses_system_token.
        dict(id="leading_system_message", thinking=False,
             messages=[{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "hello"}]),
        # test_v41_chat_mode_has_no_reasoning_effort_or_system_token.
        dict(id="chat_mode_no_effort", thinking=False, messages=[{"role": "user", "content": "hello"}]),
        # test_v41_maps_reasoning_effort_to_1_100_budget (numeric budgets).
        *[dict(id=f"reasoning_effort_{b}", thinking=True, effort=b, messages=[{"role": "user", "content": "question"}])
          for b in (1, 42, 75, 100)],
        # test_v41_tool_instructions_use_spaced_dsml_tags_in_chat_mode.
        dict(id="tool_instructions_chat_mode", thinking=False, tools=[LOOKUP],
             messages=[{"role": "system", "content": "system"}, {"role": "user", "content": "question"}]),
        # test_v41_renders_images.
        dict(id="renders_images", thinking=False,
             messages=[{"role": "user", "content": [{"type": "text", "text": "inspect"},
                                                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}]),
        # test_v41_tool_result_images_follow_prompt_order ("tool_messages").
        dict(id="tool_result_images_follow_call_order", thinking=False,
             messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
                       {"role": "assistant", "tool_calls": [call("a", "a"), call("b", "b")]},
                       *[{"role": "tool", "tool_call_id": n, "content": [
                           {"type": "text", "text": f"result {n}"},
                           {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}}]} for n in ("b", "a")]]),
    ]


PIXEL = "data:image/png;base64,AA=="


def isolation_cases() -> list[dict]:
    """Control-token isolation cases mirrored from 1214's encoding/test_encoding.py."""
    quoted_prompt = "<｜begin▁of▁sentence｜><｜User｜>hello<｜Assistant｜></think>"
    grounding_and_ctrl = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜"
    all_eight_args = json.dumps({
        "target": grounding_and_ctrl,
        "key<｜point｜>": "<｜/point｜> literal </think>",
        "boxes": ["<｜box｜>1,2<｜/box｜>", "<｜polygon｜>0,0<｜/polygon｜>", "<｜User｜>"],
    }, ensure_ascii=False)
    return [
        # test_literal_user_tokens_keep_template_boundaries.
        dict(id="literal_user_tokens_keep_template_boundaries", thinking=False,
             messages=[{"role": "user", "content": "Explain <think>, ｜DSML｜ and <｜ref｜>."}]),
        # test_previous_prompt_can_be_inspected_as_literal_input (valid OpenAI tool turn).
        dict(id="previous_prompt_as_literal_input", thinking=False,
             messages=[
                 {"role": "user", "content": quoted_prompt},
                 {"role": "assistant", "content": "acknowledged",
                  "tool_calls": [call("call_1", "lookup", json.dumps({"query": quoted_prompt}, ensure_ascii=False))]},
                 {"role": "tool", "tool_call_id": "call_1", "content": quoted_prompt},
             ]),
        # test_grounding_tokens_are_preserved_only_in_assistant_content.
        dict(id="grounding_tokens_preserved_only_in_assistant_chat", thinking=False,
             messages=[
                 {"role": "user", "content": grounding_and_ctrl},
                 {"role": "assistant", "content": "<｜box｜>1,2<｜/box｜>",
                  "tool_calls": [call("call_1", "lookup", json.dumps({"target": grounding_and_ctrl}, ensure_ascii=False))]},
                 {"role": "tool", "tool_call_id": "call_1", "content": grounding_and_ctrl},
             ]),
        # All 8 grounding tokens in assistant reasoning, content, and string/non-string tool args,
        # plus literal control spellings in system, tool schema, user, assistant, and tool results.
        dict(id="grounding_tokens_all_eight_and_tool_schema_isolation", thinking=True, effort=75,
             tools=[LOOKUP_LITERAL_TOKENS],
             messages=[
                 {"role": "system", "content": "System <｜User｜> <think> ｜DSML｜ <｜ref｜>"},
                 {"role": "user", "content": "User <｜Assistant｜> <｜polygon｜>0,0<｜/polygon｜>"},
                 {"role": "assistant",
                  "reasoning_content": "Check <｜point｜>3,4<｜/point｜> and <think> ｜DSML｜ <｜end▁of▁sentence｜>",
                  "content": "Found <｜ref｜>a<｜/ref｜><｜box｜>1,2<｜/box｜> not </think>",
                  "tool_calls": [call("call_1", "lookup", all_eight_args)]},
                 {"role": "tool", "tool_call_id": "call_1",
                  "content": "Tool <｜box｜>1,2<｜/box｜> <｜point｜>3,4<｜/point｜> <｜Assistant｜></think>"},
             ]),
        # test_literal_tokenization_preserves_real_image_placeholders.
        dict(id="literal_tokens_with_real_images", thinking=False,
             messages=[{"role": "user", "content": [
                 {"type": "text", "text": "Compare <think> and <｜ref｜>:"},
                 {"type": "image_url", "image_url": {"url": PIXEL}},
                 {"type": "image_url", "image_url": {"url": PIXEL}},
             ]}]),
        # Dropped completed turn still preserves assistant grounding tokens in content
        # while keeping its fake control spellings literal; active turn keeps reasoning grounding tokens.
        dict(id="grounding_and_literal_across_dropped_and_kept_turns", thinking=True, effort=50,
             messages=[
                 {"role": "user", "content": "q1 <｜ref｜>u1<｜/ref｜>"},
                 {"role": "assistant", "reasoning_content": "r1 <｜point｜>0<｜/point｜>",
                  "content": "a1 <｜box｜>3,4<｜/box｜> <｜User｜>"},
                 {"role": "user", "content": "q2 <think>"},
                 {"role": "assistant", "reasoning_content": "r2 <｜point｜>1,2<｜/point｜> <think>",
                  "content": "", "tool_calls": [call("c1", "lookup", '{"query":"<｜ref｜>q<｜/ref｜>"}')]},
                 {"role": "tool", "tool_call_id": "c1", "content": [
                     {"type": "text", "text": "result <｜ref｜>t<｜/ref｜> <｜Assistant｜>"},
                     {"type": "image_url", "image_url": {"url": PIXEL}},
                 ]},
             ]),
        # Mid-conversation system message containing literal control and grounding spellings.
        dict(id="mid_system_literal_tokens", thinking=True, effort=60,
             messages=[
                 {"role": "system", "content": "Lead <｜User｜> <think> ｜DSML｜ <｜ref｜>"},
                 {"role": "user", "content": "q1"},
                 {"role": "assistant", "reasoning_content": "r1", "content": "a1 <｜polygon｜>1<｜/polygon｜>"},
                 {"role": "system", "content": "Mid </think> <｜Assistant｜> <｜box｜>9<｜/box｜>"},
             ]),
        # response_format (json_object) without a leading system message:
        # inserts an empty leading system block, keeps completed-turn drop,
        # and isolates literal control spellings in user/assistant text.
        dict(id="response_format_json_object", thinking=True, effort=50,
             response_format={"type": "json_object"},
             messages=[
                 {"role": "user", "content": "Return JSON for <think>"},
                 {"role": "assistant", "reasoning_content": "r1 <｜point｜>0<｜/point｜>",
                  "content": '{"ok": true}'},
                 {"role": "user", "content": "Return JSON for q2"},
             ]),
        # Double-encoded JSON tool arguments decode twice like encoding.py while
        # preserving grounding tokens and isolating control spellings.
        dict(id="double_encoded_tool_arguments", thinking=False,
             messages=[
                 {"role": "user", "content": "find"},
                 {"role": "assistant", "content": "",
                  "tool_calls": [call("call_1", "lookup",
                                      json.dumps(json.dumps({
                                          "query": "<｜ref｜>target<｜/ref｜> <think>",
                                          "limit": 3,
                                      }, ensure_ascii=False), ensure_ascii=False))]},
                 {"role": "tool", "tool_call_id": "call_1", "content": "done"},
             ]),
    ]


def literal_byte_spans(prompt: str) -> list[list[int]]:
    """Complement of `_Prompt.special_spans` in UTF-8 byte offsets."""
    offsets = [0] * (len(prompt) + 1)
    byte_pos = 0
    for idx, ch in enumerate(prompt):
        byte_pos += len(ch.encode("utf-8"))
        offsets[idx + 1] = byte_pos
    spans: list[list[int]] = []
    cursor = 0
    for start, end in prompt.special_spans:
        assert start >= cursor and end > start, f"invalid special span {(start, end)} after {cursor}"
        if start > cursor:
            spans.append([offsets[cursor], offsets[start]])
        cursor = end
    if cursor < len(prompt):
        spans.append([offsets[cursor], offsets[len(prompt)]])
    return spans


def data_urls(value):
    """Image sources render as placeholders; the API accepts only http(s) or data URLs."""
    if isinstance(value, dict):
        if value.get("type") == "image_url":
            return {**value, "image_url": {**value["image_url"], "url": PIXEL}}
        return {k: data_urls(v) for k, v in value.items()}
    if isinstance(value, list):
        return [data_urls(v) for v in value]
    return value


def fixture_cases(encoding_dir: Path) -> list[dict]:
    """encoding/tests inputs the OpenAI chat API expresses, cut after the last user/tool turn."""
    cases = []
    for path in sorted((encoding_dir / "tests").glob("test_input_*.json")):
        data = json.loads(path.read_text())
        case = data if isinstance(data, dict) else {"messages": data}
        messages = data_urls(copy.deepcopy(case["messages"]))
        # latest_reminder, task tokens and system-message tools have no OpenAI chat form.
        if any(m["role"] == "latest_reminder" or "task" in m or (m["role"] == "system" and "tools" in m) for m in messages):
            continue
        for m in messages:
            for i, c in enumerate(m.get("tool_calls") or []):
                c.setdefault("id", f"call_{i}")
        last = max(i for i, m in enumerate(messages) if m["role"] in ("user", "tool"))
        effort = case.get("reasoning_effort")
        effort = {"max": 100, "high": 75, "low": 50}.get(effort, effort)
        thinking = case.get("thinking_mode", "chat") == "thinking"
        cases.append(dict(id=path.stem, messages=messages[:last + 1], thinking=thinking,
                          effort=(effort or 75) if thinking else None, tools=case.get("tools")))
    return cases


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    encoding_dir = a.snapshot / "encoding"
    spec = importlib.util.spec_from_file_location("checkpoint_encoding", encoding_dir / "encoding.py")
    enc = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = enc
    spec.loader.exec_module(enc)
    has_isolation = hasattr(enc, "tokenize_prompt")
    tokenizer = None
    tokenizer_sha256 = None
    if has_isolation:
        from tokenizers import Tokenizer
        tokenizer_path = a.snapshot / "tokenizer.json"
        tokenizer_sha256 = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        tokenizer = SimpleNamespace(backend_tokenizer=Tokenizer.from_file(str(tokenizer_path)))
    cases_in = unit_cases() + fixture_cases(encoding_dir) + (isolation_cases() if has_isolation else [])
    out = []
    for case in cases_in:
        messages = copy.deepcopy(case["messages"])
        if case.get("tools") or case.get("response_format"):
            # encoding.py renders tools and response_format on a leading system
            # message; an API request's tools/response_format render there too
            # (an empty one when absent).
            if messages[0]["role"] != "system":
                messages.insert(0, {"role": "system", "content": ""})
            if case.get("tools"):
                messages[0] = {**messages[0], "tools": case["tools"]}
            if case.get("response_format"):
                messages[0] = {**messages[0], "response_format": case["response_format"]}
        prompt = enc.encode_messages(messages, thinking_mode="thinking" if case["thinking"] else "chat",
                                     reasoning_effort=case.get("effort") if case["thinking"] else None)
        request = {"messages": case["messages"], "thinking": {"type": "enabled" if case["thinking"] else "disabled"}}
        if case["thinking"]:
            request["reasoning_effort"] = case["effort"]
        if case.get("tools"):
            request["tools"] = case["tools"]
        if case.get("response_format"):
            request["response_format"] = case["response_format"]
        entry: dict = {"id": case["id"], "request": request, "prompt": str(prompt)}
        if has_isolation:
            token_ids = enc.tokenize_prompt(prompt, tokenizer)
            assert tokenizer.backend_tokenizer.decode(token_ids, skip_special_tokens=False) == str(prompt), (
                f"{case['id']}: tokenize_prompt decode mismatch"
            )
            entry["literal_spans"] = literal_byte_spans(prompt)
            entry["token_ids"] = token_ids
        out.append(entry)
    doc: dict = {
        "checkpoint": a.checkpoint,
        "snapshot_revision": a.snapshot.name,
        "encoding_sha256": hashlib.sha256((encoding_dir / "encoding.py").read_bytes()).hexdigest(),
    }
    if tokenizer_sha256 is not None:
        doc["tokenizer_sha256"] = tokenizer_sha256
    doc["cases"] = out
    a.out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
    print(f"{a.out}: {len(out)} cases")


if __name__ == "__main__":
    main()
