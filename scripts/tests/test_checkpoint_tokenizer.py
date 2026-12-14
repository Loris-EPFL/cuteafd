"""Native checkpoint tokenization/rendering is pinned, not converted to a fast tokenizer."""
import hashlib
import json
from pathlib import Path
import sys

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/reference"))
from checkpoint_tokenizer import load_tokenizer, tokenizer_identity
from fidelity_generation import ChatRenderer, token_ids
from fidelity_windows import verify_snapshot


@pytest.fixture
def native(tmp_path):
    snapshot = tmp_path / ("a" * 40)
    snapshot.mkdir()
    (snapshot / "config.json").write_text('{"model_type":"fixture"}')
    (snapshot / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "FixtureTokenizer", "auto_map": {
            "AutoTokenizer": ["tokenization_fixture.FixtureTokenizer", None]}}))
    (snapshot / "vocab.model").write_text("fixture byte vocabulary")
    (snapshot / "render_fixture.py").write_text('''import json

def render(messages, add_generation_prompt):
    return "".join(m["role"] + ":" + (m.get("reasoning_content") or "") +
                   (m.get("content") or "") +
                   (json.dumps(m["tool_calls"], sort_keys=True) if m.get("tool_calls") else "") +
                   "|" for m in messages) + ("assistant:" if add_generation_prompt else "")
''')
    (snapshot / "tokenization_fixture.py").write_text('''from transformers import PreTrainedTokenizer
from .render_fixture import render

class FixtureTokenizer(PreTrainedTokenizer):
    vocab_files_names = {"vocab_file": "vocab.model"}
    def __init__(self, vocab_file, **kwargs):
        self.resource = open(vocab_file).read()
        super().__init__(**kwargs)
    @property
    def vocab_size(self):
        return 256
    def get_vocab(self):
        return {chr(i): i for i in range(256)}
    def _tokenize(self, text):
        return list(text)
    def _convert_token_to_id(self, token):
        return ord(token)
    def _convert_id_to_token(self, index):
        return chr(index)
    def convert_tokens_to_string(self, tokens):
        return "".join(tokens)
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        text = render(messages, add_generation_prompt)
        return self.encode(text, add_special_tokens=False) if tokenize else text
''')
    return snapshot


def manifest(snapshot):
    identity = tokenizer_identity(snapshot)
    arm = {**identity, "snapshot_revision": snapshot.name,
           "config_sha256": hashlib.sha256((snapshot / "config.json").read_bytes()).hexdigest()}
    return {**identity, "generation_arm": arm, "reference_snapshot": arm}


def test_fast_checkpoint_identity_and_token_ids_unchanged(tmp_path):
    tokenizer = Tokenizer(models.WordLevel({"hello": 0, "world": 1, "[UNK]": 2}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    assert tokenizer_identity(tmp_path) == {"tokenizer_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert load_tokenizer(path).encode("hello world").ids == tokenizer.encode("hello world").ids


def test_native_source_closure_and_snapshot_hashes(native):
    pin = tokenizer_identity(native)
    assert set(pin["tokenizer_files"]) == {
        "tokenization_fixture.py", "render_fixture.py", "tokenizer_config.json", "vocab.model"}
    panel = manifest(native)
    assert verify_snapshot(panel, native)["tokenizer_files"] == pin["tokenizer_files"]
    # A caller cannot attest only a combined hash and omit the resource inventory.
    panel["generation_arm"] = {k: v for k, v in panel["generation_arm"].items() if k != "tokenizer_files"}
    with pytest.raises(ValueError, match="source/resource hashes differ"):
        verify_snapshot(panel, native)


@pytest.mark.parametrize("name", ["tokenization_fixture.py", "render_fixture.py", "tokenizer_config.json", "vocab.model"])
def test_native_source_and_resource_mutation_rejected(native, name):
    panel = manifest(native)
    path = native / name
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="snapshot tokenizer differs"):
        verify_snapshot(panel, native)


def test_native_fixture_roundtrips_shipped_python_chat(native):
    pytest.importorskip("transformers")
    tokenizer = load_tokenizer(native / "vocab.model", chat=True)
    renderer = ChatRenderer(tokenizer)
    body = {"messages": [{"role": "user", "content": "fixture"}]}
    assistant = {"role": "assistant", "reasoning_content": "reason;", "content": "answer"}
    ids = renderer.prompt(body) + renderer.completion(body, assistant)
    assert tokenizer.decode(ids, clean_up_tokenization_spaces=False) == renderer.render(body, assistant)
    assert ids == tokenizer.apply_chat_template(body["messages"] + [assistant], tokenize=True)
    assert token_ids(tokenizer, "fixture") == tokenizer.encode("fixture")
    assert renderer.identity["tokenizer_files"] == tokenizer_identity(native)["tokenizer_files"]
    assert renderer.identity["chat_template_kind"] == "checkpoint_python"


def test_native_conversation_preserves_reasoning_tools_and_trailing_context(native):
    pytest.importorskip("transformers")
    from fidelity_generation import normalized_messages
    tokenizer = load_tokenizer(native / "vocab.model", chat=True)
    renderer = ChatRenderer(tokenizer)
    call = {"id": "call0", "type": "function", "function": {
        "name": "read_file", "arguments": '{"path":"README.md"}'}}
    messages = [{"role": "user", "content": "Read README"},
                {"role": "assistant", "reasoning_content": "Need contents;", "content": "",
                 "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call0", "content": "repository text"},
                {"role": "assistant", "reasoning_content": "Now answer;", "content": "Summary"}]
    body = {"messages": messages, "tools": [{"type": "function", "function": {"name": "read_file"}}]}
    trailing = messages + [{"role": "user", "content": "source text " * 20}]
    ids = renderer.conversation_ids(body, trailing)
    expected = tokenizer.apply_chat_template(normalized_messages(trailing), tools=body["tools"],
                                             tokenize=True, add_generation_prompt=False)
    assert ids == expected
    prefix = renderer.conversation_ids(body, messages)
    assert ids[:len(prefix)] == prefix
    split = prefix + ids[len(prefix):len(prefix) + 64]
    assert token_ids(tokenizer, tokenizer.decode(split)) == split
    assert "Need contents;" in tokenizer.decode(ids) and "read_file" in tokenizer.decode(ids)
    assert isinstance(call["function"]["arguments"], str)
    original = tokenizer.decode
    tokenizer.decode = lambda *args, **kwargs: original(*args, **kwargs) + "changed"
    with pytest.raises(ValueError, match="losslessly"):
        renderer.conversation_ids(body, trailing)


def test_official_checkpoint_encoder_is_used_without_a_jinja_template(tmp_path):
    pytest.importorskip("transformers")
    from tokenizers import decoders, trainers
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(["system user assistant reason answer"],
        trainers.BpeTrainer(vocab_size=300, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                            special_tokens=["[UNK]"]))
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text('{"model_type":"deepseek_v41"}')
    (tmp_path / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}')
    encoding = tmp_path / "encoding/encoding.py"
    encoding.parent.mkdir()
    encoding.write_text('''def encode_messages(messages, *, thinking_mode, reasoning_effort):
    assert thinking_mode == "thinking" and reasoning_effort == "high"
    assert messages[0]["tools"][0]["function"]["name"] == "read_file"
    return "".join(m["role"] + ":" + (m.get("reasoning_content") or "") +
                   (m.get("content") or "") + "|" for m in messages) + (
                       "assistant:" if messages[-1]["role"] != "assistant" else "")
''')
    renderer = ChatRenderer(load_tokenizer(tmp_path, chat=True))
    body = {"messages": [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}],
            "tools": [{"type": "function", "function": {"name": "read_file"}}]}
    assistant = {"role": "assistant", "reasoning_content": "reason", "content": "answer"}
    ids = renderer.prompt(body) + renderer.completion(body, assistant)
    assert renderer.tokenizer.decode(ids, clean_up_tokenization_spaces=False) == renderer.render(body, assistant)
    assert "tools" not in body["messages"][0]
    assert renderer.identity == {"chat_template_kind": "checkpoint_encoder",
        "chat_template_sha256": hashlib.sha256(encoding.read_bytes()).hexdigest(),
        "chat_encoder_file": "encoding/encoding.py"}
    panel = manifest(tmp_path)
    panel["generation_arm"].update(renderer.identity)
    verify_snapshot(panel, tmp_path)
    encoding.write_text(encoding.read_text() + "\n")
    with pytest.raises(ValueError, match="checkpoint chat encoder differs"):
        verify_snapshot(panel, tmp_path)
    encoding.unlink()
    with pytest.raises(ValueError, match="official encoding/encoding.py"):
        load_tokenizer(tmp_path, chat=True)


def test_native_mapping_cannot_load_another_repository(native):
    path = native / "tokenizer_config.json"
    path.write_text(json.dumps({"auto_map": {"AutoTokenizer": ["other/repo--module.Tokenizer", None]}}))
    with pytest.raises(ValueError, match="local AutoTokenizer"):
        tokenizer_identity(native)


def test_v41_1214_tokenize_prompt_isolates_literal_control_tokens(tmp_path):
    """#808: ChatRenderer uses encoding.py::tokenize_prompt when present (DeepSeek-V4.1-Flash-1214)
    so literal control tokens in user/assistant text stay ordinary BPE tokens."""
    from tokenizers import decoders, trainers

    ctrl_user = "<|User|>"
    ctrl_asst = "<|Assistant|>"
    ctrl_eos = "<|eos|>"
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        ["system user assistant reason answer quote literal <|User|> <|Assistant|>"],
        trainers.BpeTrainer(
            vocab_size=300,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["[UNK]", ctrl_user, ctrl_asst, ctrl_eos],
        ),
    )
    tok_path = tmp_path / "tokenizer.json"
    tok.save(str(tok_path))

    raw = json.loads(tok.to_str())
    special_ids = {t["content"]: t["id"] for t in raw["added_tokens"]}
    raw["added_tokens"] = []
    plain = Tokenizer.from_str(json.dumps(raw))

    class Prompt(str):
        def __new__(cls, text, spans=()):
            obj = super().__new__(cls, text)
            obj.special_spans = tuple(spans)
            return obj

    def encode_messages(messages, *, thinking_mode, reasoning_effort):
        assert thinking_mode == "thinking" and reasoning_effort == "high"
        parts, spans, offset = [], [], 0
        for msg in messages:
            if msg["role"] == "user":
                parts.append(ctrl_user)
                spans.append((offset, offset + len(ctrl_user)))
                offset += len(ctrl_user)
                text = msg.get("content") or ""
                parts.append(text)
                offset += len(text)
                parts.append(ctrl_asst)
                spans.append((offset, offset + len(ctrl_asst)))
                offset += len(ctrl_asst)
            elif msg["role"] == "assistant":
                text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
                parts.append(text)
                offset += len(text)
                parts.append(ctrl_eos)
                spans.append((offset, offset + len(ctrl_eos)))
                offset += len(ctrl_eos)
        return Prompt("".join(parts), spans)

    def tokenize_prompt(prompt, tokenizer):
        assert isinstance(prompt, Prompt)
        out, cursor = [], 0
        for start, end in prompt.special_spans:
            if start > cursor:
                out.extend(plain.encode(prompt[cursor:start], add_special_tokens=False).ids)
            out.append(special_ids[prompt[start:end]])
            cursor = end
        if cursor < len(prompt):
            out.extend(plain.encode(prompt[cursor:], add_special_tokens=False).ids)
        return out

    class FastTokenizerStub:
        def __init__(self, backend):
            self.backend_tokenizer = backend
            self._fidelity_encode_messages = encode_messages
            self._fidelity_tokenize_prompt = tokenize_prompt
            self._fidelity_chat_identity = {
                "chat_template_kind": "checkpoint_encoder",
                "chat_template_sha256": "0" * 64,
                "chat_encoder_file": "encoding/encoding.py",
            }

        def encode(self, text, add_special_tokens=False):
            return self.backend_tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

        def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
            return self.backend_tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    stub = FastTokenizerStub(tok)
    renderer = ChatRenderer(stub)
    body = {"messages": [{"role": "user", "content": f"quote {ctrl_user} literally"}]}
    assistant = {"role": "assistant", "reasoning_content": f"seen {ctrl_asst} ", "content": "answer"}

    prompt_ids = renderer.prompt(body)
    # Only the leading structural ctrl_user and trailing ctrl_asst get special IDs; the quoted ctrl_user stays BPE.
    assert prompt_ids.count(special_ids[ctrl_user]) == 1
    assert prompt_ids.count(special_ids[ctrl_asst]) == 1
    assert prompt_ids != token_ids(stub, renderer.render(body))

    completion_ids = renderer.completion(body, assistant)
    assert special_ids[ctrl_asst] not in completion_ids
    assert completion_ids[-1] == special_ids[ctrl_eos]

    full_ids = renderer.conversation_ids(body, body["messages"] + [assistant])
    assert full_ids == prompt_ids + completion_ids
    assert stub.decode(full_ids, skip_special_tokens=False) == renderer.render(body, assistant)


def test_load_tokenizer_wires_v41_tokenize_prompt_when_present(tmp_path, monkeypatch):
    """load_tokenizer(chat=True) attaches _fidelity_tokenize_prompt from 1214 encoding/encoding.py
    and leaves it None for 1017-style encoding.py without tokenize_prompt."""
    import types

    tok = Tokenizer(models.WordLevel({"a": 0, "[UNK]": 1}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text('{"model_type":"deepseek_v41"}')
    encoding = tmp_path / "encoding/encoding.py"
    encoding.parent.mkdir()

    class DummyFast:
        @classmethod
        def from_pretrained(cls, path, local_files_only=True):
            inst = cls()
            inst.path = path
            return inst

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(PreTrainedTokenizerFast=DummyFast))

    encoding.write_text("def encode_messages(messages, **kwargs): return ''\n")
    tok_1017 = load_tokenizer(tmp_path, chat=True)
    assert callable(tok_1017._fidelity_encode_messages)
    assert tok_1017._fidelity_tokenize_prompt is None

    encoding.write_text(
        "def encode_messages(messages, **kwargs): return ''\n"
        "def tokenize_prompt(prompt, tokenizer): return [0]\n"
        "def parse_message_from_completion_text(text, mode): return {'role': 'assistant'}\n"
    )
    tok_1214 = load_tokenizer(tmp_path, chat=True)
    assert callable(tok_1214._fidelity_encode_messages)
    assert callable(tok_1214._fidelity_tokenize_prompt)
    assert callable(tok_1214._fidelity_parse_completion)
    assert tok_1214._fidelity_tokenize_prompt("", tok_1214) == [0]

