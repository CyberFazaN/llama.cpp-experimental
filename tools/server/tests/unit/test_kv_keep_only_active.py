import os
import struct
import tempfile
import time
import pytest
from utils import *

server = ServerPreset.tinyllama2()

class LogReader:
    def __init__(self, path):
        self.path = path
        self.pos = 0
    def drain(self):
        with open(self.path) as f:
            f.seek(self.pos)
            content = f.read()
            self.pos = f.tell()
        return content
    def wait_for_tag(self, tag, timeout=10):
        deadline = time.time() + timeout
        content = ""
        while True:
            content += self.drain()
            if tag in content:
                return content
            if time.time() >= deadline:
                raise AssertionError(f"timed out waiting for {tag!r} in {self.path}")
            time.sleep(0.01)

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.n_predict = 4
    server.temperature = 0.0
    server.server_slots = True
    server.cache_ram = 100
    server.kv_unified = True
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix='.log')
    os.close(fd)
    yield


LONG_PROMPT = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
    "He met many creatures along the way including dragons and fairies "
    "and wizards who helped him on his noble quest to save the kingdom."
)

TAG_RECLAIM = "__TEST_TAG_RECLAIM_DISPLACED_PROMPT__"
TAG_MARK_DISPLACED = "__TEST_TAG_MARK_DISPLACED_PROMPT__"
TAG_RETRY = "retrying prompt restore"


def tokenize_pair():
    res = server.make_request("POST", "/tokenize", data={"content": "Hello world, hello again?"})
    assert res.status_code == 200
    tokens = list(dict.fromkeys(res.body["tokens"]))
    assert len(tokens) >= 5
    return tokens


def complete_pair(prompt, cache_prompt=True, **kwargs):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": 1,
        "temperature": 0.0,
        "ignore_eos": True,
        "return_tokens": True,
        "cache_prompt": cache_prompt,
        **kwargs,
    })
    assert res.status_code == 200
    return res.body


def assert_cold_outputs(prompts, results):
    cold = complete_pair(prompts, cache_prompt=False)
    assert all(r["timings"]["cache_n"] == 0 for r in cold)
    assert [r["tokens"] for r in results] == [r["tokens"] for r in cold]


def slot_file(action):
    res = server.make_request("POST", f"/slots/0?action={action}", data={"filename": "old-slot.bin"})
    assert res.status_code == 200


# idle slot cleared on launch should restore from cache-ram
def test_clear_and_restore():
    global server
    server.start()
    log = LogReader(server.log_path)

    # verify feature is enabled
    log.wait_for_tag("__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__")

    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    original_prompt_n = res.body["timings"]["prompt_n"]

    # Slot 0 is the only slot with KV — should NOT be cleared
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert res.body[0].get("n_prompt_tokens", 0) > 0
    assert res.body[1].get("n_prompt_tokens", 0) == 0

    # Launching slot 1 clears idle slot 0
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    log.wait_for_tag("__TEST_TAG_CACHE_IDLE_SLOT__")
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert res.body[0].get("n_prompt_tokens", 0) == 0
    assert res.body[1].get("n_prompt_tokens", 0) > 0

    # Re-send same prompt — should restore from cache-ram
    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] > 0
    assert res.body["timings"]["prompt_n"] < original_prompt_n

    # Follow-up — slot 0 kept its KV, no clearing needed
    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT + " The knight finally reached the castle gates.",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert res.body[0].get("n_prompt_tokens", 0) > 0
    assert res.body[1].get("n_prompt_tokens", 0) == 0


@pytest.mark.parametrize("n_slots,n_ctx,cache_ram,n_tokens_a,n_tokens_b", [
    (2, 512, 100, 350, 300),
    (3, 512, 100, 350, 300),
    # Both prompts fit in KV, but their states do not fit together in RAM.
    (2, 2048, 1, 1200, 700),
])
def test_restore_under_cache_pressure(n_slots, n_ctx, cache_ram, n_tokens_a, n_tokens_b):
    global server
    server.n_slots = n_slots
    server.n_ctx = n_ctx
    server.cache_ram = cache_ram
    server.override_kv = f"llama.context_length=int:{n_ctx}"
    server.start()

    res = server.make_request("POST", "/tokenize", data={"content": "Hello world"})
    assert res.status_code == 200
    tokens = res.body["tokens"]
    prompt_a = [tokens[0]] * n_tokens_a
    prompt_b = [tokens[-1]] * n_tokens_b

    for prompt, n_cached in [
        (prompt_a, 0),
        (prompt_a + [tokens[0]] * 10, n_tokens_a),
        (prompt_b, 0),
        (prompt_a + [tokens[0]] * 20, n_tokens_a + 10),
        (prompt_b + [tokens[-1]] * 10, n_tokens_b),
        (prompt_a + [tokens[0]] * 30, n_tokens_a + 20),
    ]:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 1,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        assert res.body["timings"]["cache_n"] >= n_cached
        assert res.body["timings"]["prompt_n"] <= len(prompt) - n_cached


@pytest.mark.parametrize("n_slots,model,selected_by", [
    (2, "llama", "LCP similarity"),
    (2, "llama", "LRU"),
    (4, "llama", "LRU"),
    (2, "swa", "LCP similarity"),
    (2, "swa", "LRU"),
])
def test_restore_while_slot_is_taken_over(n_slots, model, selected_by, monkeypatch):
    global server
    if model == "swa":
        log_path = server.log_path
        server = ServerPreset.tinygemma3()
        server.log_path = log_path
        server.kv_unified = True
        server.cache_ram = 100
        server.debug = True
        server.no_mmproj = True
        server.override_kv = "gemma3.attention.sliding_window=int:300"
        server.n_ubatch = 64
    else:
        monkeypatch.setenv("LLAMA_KV_ROWS_DISABLE", "1")
    server.n_ctx = 512
    server.n_slots = n_slots
    server.n_batch = 512
    server.start()
    log = LogReader(server.log_path)
    tokens = tokenize_pair()
    prompt_long = [tokens[0]] * 350

    if selected_by == "LRU":
        # Both SWA prompts cross the two checkpoint splits. All prompts finish in the same batch.
        filler_len = 80 if model == "swa" else 40
        complete_pair([prompt_long] + [[token] * filler_len for token in tokens[1:n_slots]])
        prompt_short = [tokens[-1]] + [tokens[0]] * 40
    else:
        complete_pair(prompt_long)
        prompt_short = [tokens[0]] * 10 + [tokens[-1]] * 40
    log.drain()

    prompts = [prompt_short, prompt_long + [tokens[0]] * 10]
    results = complete_pair(prompts)
    content = log.drain()
    assert f"selected slot by {selected_by}" in content
    assert content.count(TAG_RECLAIM) == 1
    assert content.count(TAG_RETRY) == 1
    assert results[1]["timings"]["cache_n"] == len(prompt_long)
    assert results[1]["timings"]["prompt_n"] == 10
    assert_cold_outputs(prompts, results)


@pytest.mark.parametrize("overlap", [49, 50, 51])
def test_reclaim_displaced_prompt_overlap_boundary(overlap, monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_KV_ROWS_DISABLE", "1")
    server.n_ctx = 768
    server.n_batch = 512
    server.override_kv = "llama.context_length=int:768"
    server.slot_save_path = str(tmp_path)
    server.start()
    log = LogReader(server.log_path)
    tokens = tokenize_pair()
    prompt_long = [tokens[0]] * 400
    complete_pair(prompt_long, id_slot=0)

    # Keep the same prompt in slot 0 and in RAM at every overlap.
    slot_file("save")
    log.drain()
    complete_pair([tokens[-1]] * 40, id_slot=0)
    assert log.drain().count(TAG_MARK_DISPLACED) == 1
    slot_file("restore")
    log.drain()

    n_shared = len(prompt_long) * overlap // 100
    prompts = [prompt_long[:n_shared] + [tokens[-1]] * 16, prompt_long + [tokens[0]] * 10]
    results = complete_pair(prompts)
    content = log.drain()
    assert content.count(TAG_RETRY) == 1
    assert content.count(TAG_MARK_DISPLACED) == (overlap < 50)
    assert content.count(TAG_RECLAIM) == (overlap < 50)
    assert results[1]["timings"]["cache_n"] == (len(prompt_long) if overlap < 50 else 0)
    assert_cold_outputs(prompts, results)


@pytest.mark.parametrize("policy", ["cache off", "idle policy off", "fixed KV"])
def test_displaced_prompt_reclamation_requires_unified_idle_cache(policy, monkeypatch):
    monkeypatch.setenv("LLAMA_KV_ROWS_DISABLE", "1")
    server.cache_ram = 0 if policy == "cache off" else 100
    server.no_cache_idle_slots = policy == "idle policy off"
    server.kv_unified = policy != "fixed KV"
    server.n_ctx = 512 if server.kv_unified else 1024
    server.n_batch = 512
    server.start()
    log = LogReader(server.log_path)
    tokens = tokenize_pair()
    prompt_long = [tokens[0]] * 350
    complete_pair(prompt_long)
    log.drain()

    prompts = [[tokens[0]] * 10 + [tokens[-1]] * 40, prompt_long + [tokens[0]] * 10]
    results = complete_pair(prompts)
    content = log.drain()
    assert TAG_RECLAIM not in content
    assert TAG_RETRY not in content
    assert_cold_outputs(prompts, results)


def test_reclaim_displaced_prompt_requires_exact_backup(monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_KV_ROWS_DISABLE", "1")
    server.n_ctx = 2304
    server.n_batch = 512
    server.override_kv = "llama.context_length=int:2304"
    server.cache_ram = 1
    server.slot_save_path = str(tmp_path)
    server.start()
    log = LogReader(server.log_path)
    tokens = tokenize_pair()
    prompt_long = [tokens[0]] * 2100
    complete_pair(prompt_long, id_slot=0)
    slot_file("save")
    res = server.make_request("POST", "/slots/0?action=erase")
    assert res.status_code == 200
    complete_pair([tokens[0]] * 800 + [tokens[1]] * 100, id_slot=0)
    complete_pair([tokens[-1]] * 40, id_slot=0)
    slot_file("restore")
    log.drain()

    # The long prompt is too large to save. The other RAM entry is a good starting point for the
    # continuation, but it does not prove that the long outgoing prompt can be dropped.
    prompts = [[tokens[0]] * 10 + [tokens[-1]] * 40, prompt_long + [tokens[0]] * 10]
    results = complete_pair(prompts)
    content = log.drain()
    assert "exceeds cache size limit" in content
    assert content.count(TAG_RETRY) == 1
    assert TAG_RECLAIM not in content
    assert results[1]["timings"]["cache_n"] == 0
    assert_cold_outputs(prompts, results)


def test_reclaim_displaced_prompt_keeps_a_waiting_slots_donor(monkeypatch):
    monkeypatch.delenv("LLAMA_KV_ROWS_DISABLE", raising=False)
    server.n_gpu_layer = 0
    server.no_op_offload = True
    server.n_slots = 3
    server.n_ctx = 768
    server.n_batch = 512
    server.override_kv = "llama.context_length=int:768"
    server.start()
    log = LogReader(server.log_path)
    tokens = tokenize_pair()
    prompt_long = [tokens[0]] * 400
    complete_pair(prompt_long)
    assert "prompt sharing between slots is enabled" in log.drain()

    donor = [tokens[0]] * 10 + [tokens[-1]] * 260
    dependent = donor[:260] + [tokens[1]] * 10
    prompts = [donor, dependent, prompt_long + [tokens[0]] * 10]
    results = complete_pair(prompts)
    content = log.drain()
    assert "__TEST_TAG_WAIT_DONOR_SLOT__" in content
    assert content.count(TAG_RETRY) == 1
    assert TAG_RECLAIM not in content
    assert_cold_outputs(prompts, results)


def test_restore_draft_failure_clears_destination_before_cold_fallback(monkeypatch, tmp_path):
    global server
    log_path = server.log_path
    server = ServerPreset.stories15m_moe()
    server.log_path = log_path
    server.kv_unified = True
    server.n_slots = 2
    server.n_ctx = 512
    server.cache_ram = 100
    server.cache_disk = str(tmp_path)
    server.cache_disk_min_tokens = 0
    server.debug = True
    server.share_console = True
    server.model_draft = download_file("https://huggingface.co/ggml-org-dev/tiny-llamas/resolve/main/stories15M-q4_0.gguf")
    server.spec_type = "draft-simple"
    server.fa = "off"
    monkeypatch.setenv("LLAMA_KV_ROWS_DISABLE", "1")
    server.start()
    tokens = tokenize_pair()
    prompt = [tokens[0]] * 120
    complete_pair(prompt)
    server.stop()

    # Damage the draft state magic and leave the cache header and target state readable.
    (cache_file,) = tmp_path.glob("*.cache")
    header = struct.Struct("=II6Q")
    with cache_file.open("r+b") as f:
        magic, version, _, _, size_tokens, size_target, size_draft, _ = header.unpack(f.read(header.size))
        assert magic == 0x48434143
        assert version == 2
        assert size_draft >= 4
        f.seek(header.size + size_tokens + size_target)
        f.write(b"\0" * 4)

    server.start()
    log = LogReader(server.log_path)
    continuation = prompt + [tokens[0]] * 10
    result = complete_pair(continuation)
    content = log.drain()
    assert content.count("__TEST_TAG_PROMPT_CACHE_DISK_LOAD__") == 1
    assert content.count("failed to restore draft state") == 2
    assert "failed to restore target state" not in content
    assert content.count(TAG_RETRY) == 1
    assert TAG_RECLAIM not in content
    assert result["timings"]["cache_n"] == 0
    cold = complete_pair(continuation, cache_prompt=False)
    assert cold["timings"]["cache_n"] == 0
    assert result["tokens"] == cold["tokens"]

    follow_up = complete_pair(continuation + [tokens[0]])
    assert follow_up["timings"]["cache_n"] >= len(continuation)


def test_disabled_with_flag():
    global server
    server.no_cache_idle_slots = True
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # Request on different slot — should NOT trigger clearing
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    assert res.body[0].get("n_prompt_tokens", 0) > 0
    assert res.body[1].get("n_prompt_tokens", 0) > 0

    server.stop()
    with open(server.log_path) as f:
        log = f.read()
    assert "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__" not in log
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" not in log
