import os

import pytest
from utils import ServerPreset, ServerProcess


def tokenize(server, content):
    res = server.make_request("POST", "/tokenize", data={"content": content})
    assert res.status_code == 200
    return res.body["tokens"]


def complete(server, prompt, *, cache_prompt, n_predict=8):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "id_slot": 0,
        "temperature": 0.0,
        "seed": 42,
        "n_predict": n_predict,
        "ignore_eos": True,
        "cache_prompt": cache_prompt,
        "return_tokens": True,
    })
    assert res.status_code == 200
    assert len(res.body["tokens"]) == n_predict
    return res.body


def short_prompt(server):
    tokens = tokenize(server, "The quick brown fox jumps over the lazy dog. " * 24)
    assert len(tokens) >= 110
    tail = tokenize(server, " Purple elephants investigate a puzzling mystery.")
    different = next(token for token in tail if token != tokens[104])
    suffix = [different] + tail[-5:]
    assert len(suffix) == 6
    return tokens[:110], suffix


def check_live_reuse(server, prompt, suffix):
    for query, cached in [(prompt, 109), (prompt + suffix, 110), (prompt[:104] + suffix, 104)]:
        cold = complete(server, query, cache_prompt=False)
        complete(server, prompt, cache_prompt=False, n_predict=1)
        warm = complete(server, query, cache_prompt=True)

        assert warm["timings"]["cache_n"] == cached
        assert warm["timings"]["prompt_n"] == len(query) - cached
        assert warm["tokens"] == cold["tokens"]


def test_short_live_swa_reuse():
    server = ServerPreset.tinygemma3()
    server.n_slots = 1
    server.n_batch = 128
    server.n_ubatch = 16
    server.n_predict = 8
    server.cache_ram = 0
    server.no_mmproj = True
    server.override_kv = "gemma3.attention.sliding_window=int:128"
    server.start()

    check_live_reuse(server, *short_prompt(server))


@pytest.mark.heavy
@pytest.mark.slow
def test_short_live_swa_reuse_with_dflash2(tmp_path):
    target = os.environ.get("SWA_REUSE_TARGET")
    draft = os.environ.get("SWA_REUSE_DRAFT")
    if not target or not draft:
        pytest.skip("set SWA_REUSE_TARGET and SWA_REUSE_DRAFT to local Muse Glimmer 1.5 and DFlash2 GGUF files")

    server = ServerProcess()
    server.offline = True
    server.model_hf_repo = None
    server.model_hf_file = None
    server.model_file = target
    server.no_mmproj = True
    server.n_slots = 1
    server.n_ctx = 512
    server.n_batch = 128
    server.n_ubatch = 64
    server.cache_ram = 0
    server.slot_save_path = str(tmp_path)
    server.n_gpu_layer = int(os.environ.get("N_GPU_LAYERS", 99))
    server.fa = "on"

    slot_file = {"filename": "target-only.bin"}
    try:
        server.start(timeout_seconds=1800)
        prompt, suffix = short_prompt(server)
        complete(server, prompt, cache_prompt=False, n_predict=1)
        saved = server.make_request("POST", "/slots/0?action=save", data=slot_file)
        assert saved.status_code == 200
        assert saved.body["n_saved"] == len(prompt)
    finally:
        server.stop()

    server.model_draft = draft
    server.spec_type = "draft-dflash2"
    server.spec_draft_n_gpu_layer = server.n_gpu_layer
    server.spec_draft_n_max = 7
    try:
        server.start(timeout_seconds=1800)
        check_live_reuse(server, prompt, suffix)

        query = prompt[:104] + suffix
        cold = complete(server, query, cache_prompt=False)
        assert cold["timings"]["draft_n"] > 0

        # The target prefix and its checkpoints came from a server without a draft.
        restored = server.make_request("POST", "/slots/0?action=restore", data=slot_file)
        assert restored.status_code == 200
        assert restored.body["n_restored"] == len(prompt)
        assert restored.body["n_read"] == saved.body["n_written"]

        warm = complete(server, query, cache_prompt=True)
        assert warm["timings"]["cache_n"] == 0
        assert warm["timings"]["prompt_n"] == len(query)
        assert warm["tokens"] == cold["tokens"]
    finally:
        server.stop()
