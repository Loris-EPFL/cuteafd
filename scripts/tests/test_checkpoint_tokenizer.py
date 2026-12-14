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


class _FastTokenizerAdapter:
    """Minimal PreTrainedTokenizerFast adapter backed by tokenizers.Tokenizer (no transformers required)."""

    def __init__(self, snapshot: Path):
        self.backend_tokenizer = Tokenizer.from_file(str(Path(snapshot) / "tokenizer.json"))

    @classmethod
    def from_pretrained(cls, path, local_files_only=True):
        assert local_files_only is True
        return cls(Path(path))

    def encode(self, text: str, add_special_tokens: bool = False):
        return self.backend_tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False):
        return self.backend_tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def _install_fast_tokenizer_adapter(monkeypatch):
    import types

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(PreTrainedTokenizerFast=_FastTokenizerAdapter),
    )


def _literal_byte_spans(prompt: str) -> list[list[int]]:
    """UTF-8 byte complement of a 1214 `_Prompt.special_spans`."""
    offsets = [0] * (len(prompt) + 1)
    byte_pos = 0
    for idx, ch in enumerate(prompt):
        byte_pos += len(ch.encode("utf-8"))
        offsets[idx + 1] = byte_pos
    spans: list[list[int]] = []
    cursor = 0
    for start, end in prompt.special_spans:
        assert start >= cursor and end > start
        if start > cursor:
            spans.append([offsets[cursor], offsets[start]])
        cursor = end
    if cursor < len(prompt):
        spans.append([offsets[cursor], offsets[len(prompt)]])
    return spans


def _cached_v41_snapshot(checkpoint: str, revision: str) -> Path | None:
    import os

    candidates: list[Path] = []
    if checkpoint.endswith("-1214") and (explicit := os.environ.get("CUTEAFD_V41_1214_SNAPSHOT")):
        candidates.append(Path(explicit))
    rel = Path("hub") / f"models--{checkpoint.replace('/', '--')}" / "snapshots" / revision
    for env_key in ("CUTEAFD_DEPLOYMENT_TEST_HF_HOME", "HF_HOME"):
        if home := os.environ.get(env_key):
            candidates.append(Path(home) / rel)
    ns_root = os.environ.get("CUTEAFD_NAMESPACE_ROOT") or "/mnt/sparknest"
    candidates.append(Path(ns_root) / "hf-home" / rel)
    candidates.append(Path.home() / ".cache/huggingface" / rel)
    for candidate in candidates:
        if (candidate / "tokenizer.json").is_file() and (candidate / "encoding/encoding.py").is_file():
            return candidate
    return None


def test_v41_1017_encoder_without_tokenize_prompt_keeps_plain_token_ids(tmp_path, monkeypatch):
    """Gate-venv (no transformers): a 1017-style encoding.py without tokenize_prompt routes
    prompt(), completion(), and conversation_ids() through plain token_ids() unchanged."""
    from tokenizers import decoders, trainers

    _install_fast_tokenizer_adapter(monkeypatch)
    ctrl_user, ctrl_asst, ctrl_eos = "<|User|>", "<|Assistant|>", "<|eos|>"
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
    tok.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "config.json").write_text('{"model_type":"deepseek_v41"}')
    encoding = tmp_path / "encoding/encoding.py"
    encoding.parent.mkdir()
    encoding.write_text(
        'def encode_messages(messages, *, thinking_mode, reasoning_effort):\n'
        '    assert thinking_mode == "thinking" and reasoning_effort == "high"\n'
        '    assert messages[0]["tools"][0]["function"]["name"] == "read_file"\n'
        '    out = []\n'
        '    for m in messages:\n'
        '        if m["role"] == "system":\n'
        '            out.append("sys:" + (m.get("content") or ""))\n'
        '        elif m["role"] == "user":\n'
        '            out.append("<|User|>" + (m.get("content") or "") + "<|Assistant|>")\n'
        '        elif m["role"] == "assistant":\n'
        '            out.append((m.get("reasoning_content") or "") + (m.get("content") or "") + "<|eos|>")\n'
        '    return "".join(out)\n'
    )

    loaded = load_tokenizer(tmp_path, chat=True)
    assert loaded._fidelity_tokenize_prompt is None
    renderer = ChatRenderer(loaded)
    body = {
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": f"quote {ctrl_user} literally"},
        ],
        "tools": [{"type": "function", "function": {"name": "read_file"}}],
    }
    assistant = {"role": "assistant", "reasoning_content": f"seen {ctrl_asst} ", "content": "answer"}

    rendered_prompt = renderer.render(body)
    rendered_full = renderer.render(body, assistant)
    prompt_ids = renderer.prompt(body)
    completion_ids = renderer.completion(body, assistant)
    conv_ids = renderer.conversation_ids(body, body["messages"] + [assistant])

    assert prompt_ids == token_ids(loaded, rendered_prompt)
    assert completion_ids == token_ids(loaded, rendered_full[len(rendered_prompt):])
    assert conv_ids == token_ids(loaded, rendered_full)
    assert conv_ids == prompt_ids + completion_ids
    assert loaded.decode(conv_ids, skip_special_tokens=False) == rendered_full
    # 1017 has no isolation: the quoted <|User|> also encodes as its special ID.
    special_ids = {t["content"]: t["id"] for t in json.loads(tok.to_str())["added_tokens"]}
    assert prompt_ids.count(special_ids[ctrl_user]) == 2
    assert "tools" not in body["messages"][0]

    panel = manifest(tmp_path)
    panel["generation_arm"].update(renderer.identity)
    verify_snapshot(panel, tmp_path)
    encoding.write_text(encoding.read_text() + "\n")
    with pytest.raises(ValueError, match="checkpoint chat encoder differs"):
        verify_snapshot(panel, tmp_path)
    encoding.unlink()
    with pytest.raises(ValueError, match="official encoding/encoding.py"):
        load_tokenizer(tmp_path, chat=True)


def test_load_tokenizer_never_writes_pycache_and_ignores_stale_pyc(tmp_path, monkeypatch):
    """load_tokenizer(chat=True) compiles exact hashed encoder bytes with dont_write_bytecode=True
    so shared HF snapshots never accumulate __pycache__ and stale .pyc files cannot execute."""
    import importlib.util
    import os
    import py_compile

    _install_fast_tokenizer_adapter(monkeypatch)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)

    # 1. DeepSeek V4.1: no __pycache__ created and dont_write_bytecode restored on success.
    v41 = tmp_path / "v41"
    v41.mkdir()
    tok = Tokenizer(models.WordLevel({"a": 0, "[UNK]": 1}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(v41 / "tokenizer.json"))
    (v41 / "config.json").write_text('{"model_type":"deepseek_v41"}')
    enc = v41 / "encoding/encoding.py"
    enc.parent.mkdir()
    enc.write_text("def encode_messages(messages, **kwargs): return 'OK'\n")

    loaded = load_tokenizer(v41, chat=True)
    assert loaded._fidelity_encode_messages([]) == "OK"
    assert sys.dont_write_bytecode is False
    assert not (enc.parent / "__pycache__").exists()

    # 2. Restored in finally even when encoding.py raises during exec.
    enc.write_text("raise RuntimeError('broken encoder')\n")
    with pytest.raises(RuntimeError, match="broken encoder"):
        load_tokenizer(v41, chat=True)
    assert sys.dont_write_bytecode is False
    assert not (enc.parent / "__pycache__").exists()

    # 3. Pre-existing poisoned .pyc with matching mtime and file size is completely ignored.
    poison = "def encode_messages(messages, **kwargs): return 'POISON'\n"
    actual = "def encode_messages(messages, **kwargs): return 'ACTUAL'\n"
    assert len(poison) == len(actual)
    enc.write_text(poison)
    pyc_path = Path(importlib.util.cache_from_source(str(enc)))
    py_compile.compile(str(enc), cfile=str(pyc_path), doraise=True)
    assert pyc_path.is_file()
    st = enc.stat()
    enc.write_text(actual)
    os.utime(enc, ns=(st.st_atime_ns, st.st_mtime_ns))

    loaded_actual = load_tokenizer(v41, chat=True)
    assert loaded_actual._fidelity_encode_messages([]) == "ACTUAL"
    assert loaded_actual._fidelity_chat_identity["chat_template_sha256"] == hashlib.sha256(actual.encode()).hexdigest()
    assert sys.dont_write_bytecode is False

    # 4. ERNIE 5.5 encoding_ernie.py also never writes __pycache__.
    ernie = tmp_path / "ernie"
    ernie.mkdir()
    tok.save(str(ernie / "tokenizer.json"))
    (ernie / "config.json").write_text('{"model_type":"ernie5_5_moe"}')
    (ernie / "encoding_ernie.py").write_text("def render_chat(*a, **k): return None\n")
    load_tokenizer(ernie, chat=True)
    assert sys.dont_write_bytecode is False
    assert not (ernie / "__pycache__").exists()


def test_v41_fixture_files_match_schema_and_literal_span_invariants():
    """Offline check on the in-tree 1017 and 1214 conformance fixtures."""
    root = Path(__file__).resolve().parents[2] / "rust/crates/cuteafd-api/tests/fixtures/v41-encoding"
    f1017 = json.loads((root / "deepseek-v4.1-flash-1017.json").read_text())
    f1214 = json.loads((root / "deepseek-v4.1-flash-1214.json").read_text())

    assert f1017["checkpoint"] == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert len(f1017["cases"]) == 17
    assert len(f1017["encoding_sha256"]) == 64

    assert f1214["checkpoint"] == "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    assert f1214["snapshot_revision"] == "8108c1f477ea07125394e8be834696f6f9b13cfe"
    assert len(f1214["cases"]) == 26
    assert len(f1214["encoding_sha256"]) == 64
    assert len(f1214["tokenizer_sha256"]) == 64

    response_format_ids = set()
    for case in f1214["cases"]:
        raw = case["prompt"].encode("utf-8")
        cursor = 0
        for start, end in case["literal_spans"]:
            assert 0 <= cursor <= start < end <= len(raw), case["id"]
            # Every literal span boundary must align on a valid UTF-8 codepoint boundary.
            raw[start:end].decode("utf-8")
            cursor = end
        assert isinstance(case["token_ids"], list) and case["token_ids"], case["id"]
        if "response_format" in case["request"]:
            response_format_ids.add(case["id"])
    assert response_format_ids == {"response_format_json_object"}


@pytest.mark.parametrize(
    "fixture_name,has_isolation,expected_matched,expected_completions",
    [
        ("deepseek-v4.1-flash-1017.json", False, 17, 13),
        ("deepseek-v4.1-flash-1214.json", True, 25, 20),
    ],
    ids=["v41-1017", "v41-1214"],
)
def test_v41_real_snapshots_match_engine_fixtures_without_transformers(
    monkeypatch, fixture_name, has_isolation, expected_matched, expected_completions,
):
    """Gate-venv (no transformers): real 1017/1214 encoding.py + tokenizer.json through
    load_tokenizer() and ChatRenderer match the Rust engine's conformance fixtures."""
    root = Path(__file__).resolve().parents[2] / "rust/crates/cuteafd-api/tests/fixtures/v41-encoding"
    fixture = json.loads((root / fixture_name).read_text())
    snapshot = _cached_v41_snapshot(fixture["checkpoint"], fixture["snapshot_revision"])
    if snapshot is None:
        pytest.skip(f"cached snapshot not found for {fixture['checkpoint']}@{fixture['snapshot_revision']}")

    _install_fast_tokenizer_adapter(monkeypatch)
    loaded = load_tokenizer(snapshot, chat=True)
    renderer = ChatRenderer(loaded)

    assert renderer.identity["chat_template_sha256"] == fixture["encoding_sha256"]
    if has_isolation:
        assert callable(loaded._fidelity_tokenize_prompt)
        assert tokenizer_identity(snapshot)["tokenizer_sha256"] == fixture["tokenizer_sha256"]
    else:
        assert loaded._fidelity_tokenize_prompt is None

    matched = 0
    completions_checked = 0
    excluded_response_format = set()
    isolated_diverged = set()

    for case in fixture["cases"]:
        req = case["request"]
        if "response_format" in req:
            # Fidelity recipe omits response_format in ChatRenderer (EngineClient drops it on the wire).
            excluded_response_format.add(case["id"])
            assert "## Response Format:" in case["prompt"]
            assert "## Response Format:" not in str(renderer.render(req))
            continue

        rendered = renderer.render(req)
        assert str(rendered) == case["prompt"], f"{fixture_name}:{case['id']} prompt mismatch"
        prompt_ids = renderer.prompt(req)
        if has_isolation:
            assert _literal_byte_spans(rendered) == case["literal_spans"], f"{case['id']} literal_spans mismatch"
            assert prompt_ids == case["token_ids"], f"{case['id']} token_ids mismatch"
            if prompt_ids != token_ids(loaded, str(rendered)):
                isolated_diverged.add(case["id"])
        else:
            assert prompt_ids == token_ids(loaded, case["prompt"]), f"{case['id']} plain token_ids mismatch"

        conv_ids = renderer.conversation_ids(req, req["messages"])
        assert conv_ids == prompt_ids, f"{fixture_name}:{case['id']} conversation_ids mismatch"
        matched += 1

        for idx, msg in enumerate(req["messages"]):
            if msg["role"] != "assistant" or idx == 0:
                continue
            prefix_body = {**req, "messages": req["messages"][:idx]}
            comp_ids = renderer.completion(prefix_body, msg)
            assert comp_ids, f"{fixture_name}:{case['id']} turn {idx} empty completion"
            full_ids = renderer.conversation_ids(prefix_body, prefix_body["messages"] + [msg])
            assert full_ids == renderer.prompt(prefix_body) + comp_ids
            if not has_isolation:
                prefix_text = renderer.render(prefix_body)
                full_text = renderer.render(prefix_body, msg)
                assert comp_ids == token_ids(loaded, full_text[len(prefix_text):])
            completions_checked += 1

    assert matched == expected_matched
    assert completions_checked == expected_completions
    if has_isolation:
        assert excluded_response_format == {"response_format_json_object"}
        assert {
            "literal_user_tokens_keep_template_boundaries",
            "previous_prompt_as_literal_input",
            "grounding_tokens_all_eight_and_tool_schema_isolation",
        } <= isolated_diverged
    else:
        assert excluded_response_format == set()
