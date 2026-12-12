"""Tests for VLLMEngine's control flow against a stand-in for vLLM (which runs on Linux only)."""
import dataclasses
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from pecunia import inference
from pecunia.inference import BATCH, EngineFailure, VLLMEngine, model_revision
from pecunia.prompt import Request
from tests.helpers import CONTRACT, make_adapter


class EngineDeadError(RuntimeError):
    """Named like vLLM's: the engine core process has died."""


class FakeLLM:
    """vllm.LLM and its llm_engine in one: answers every request at the next step unless stalled."""

    def __init__(self, dies_in=None, rejects=None, stalls=False):
        self.dies_in, self.rejects, self.stalls = dies_in, rejects, stalls
        self.llm_engine, self.pending, self.aborted, self.removed, self.count = self, {}, [], [], 0

    def _call(self, name):
        if self.dies_in == name:
            raise EngineDeadError("EngineCore encountered an issue")

    def add_lora(self, lora):
        self._call("add_lora")

    def remove_lora(self, lora_id):
        self.removed.append(lora_id)

    def reset_mm_cache(self):
        self._call("reset_mm_cache")

    def reset_prefix_cache(self):
        self._call("reset_prefix_cache")

    def enqueue_chat(self, conversations, params, use_tqdm, lora_request):
        self._call("enqueue_chat")
        texts = [c[1]["content"][-1]["text"] for c in conversations]
        if self.rejects in texts:
            raise ValueError("the prompt is longer than the maximum model length")
        ids = []
        for text in texts:
            self.count += 1
            self.pending[str(self.count)] = text
            ids.append(f"{self.count}-0a1b")  # vLLM's internal ids carry a suffix
        return ids

    def has_unfinished_requests(self):
        return bool(self.pending)

    def step(self):
        self._call("step")
        if self.stalls:
            return []
        done, self.pending = self.pending, {}
        return [SimpleNamespace(request_id=i, finished=True,
                                outputs=[SimpleNamespace(text=f"answer to {t}", token_ids=[1, 2, 3])])
                for i, t in done.items()]

    def abort_request(self, ids, internal):
        assert internal
        self.aborted += ids
        for i in ids:
            self.pending.pop(i.rsplit("-", 1)[0], None)


@pytest.fixture(autouse=True)
def fake_vllm(monkeypatch):
    vllm, lora, request = (types.ModuleType(n) for n in ("vllm", "vllm.lora", "vllm.lora.request"))
    vllm.SamplingParams = lambda **kwargs: kwargs
    request.LoRARequest = lambda name, int_id, path: SimpleNamespace(lora_name=name, lora_int_id=int_id, lora_path=path)
    for module in (vllm, lora, request):
        monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.fixture
def adapter(tmp_path):
    return make_adapter(tmp_path / "adapter")


def engine_with(llm, contract=CONTRACT) -> VLLMEngine:
    engine = object.__new__(VLLMEngine)  # skips loading the model
    engine.contract, engine.llm, engine.adapters = contract, llm, 0
    return engine


def requests(*texts):
    return [Request(text, [], "system", text) for text in texts]


@pytest.mark.parametrize("dies_in", ["add_lora", "reset_mm_cache", "enqueue_chat", "step"])
def test_a_dead_engine_is_never_blamed_on_the_adapter(dies_in, adapter):
    llm = FakeLLM(dies_in=dies_in)
    with pytest.raises(EngineFailure):
        engine_with(llm).run(adapter, requests("a", "b"))
    assert llm.removed == ([] if dies_in == "add_lora" else [1])  # a loaded adapter is always removed


def test_a_rejected_document_does_not_sink_its_batch():
    results = engine_with(FakeLLM(rejects="b")).run(None, requests("a", "b", "c"))
    assert [r.text for r in results] == ["answer to a", "", "answer to c"]


def test_documents_that_run_out_of_time_are_aborted():
    llm = FakeLLM(stalls=True)
    results = engine_with(llm, dataclasses.replace(CONTRACT, max_seconds_per_document=0)).run(None, requests("a", "b"))
    assert [r.text for r in results] == ["", ""] and llm.aborted == ["1-0a1b", "2-0a1b"]


def test_the_evaluation_budget_covers_all_documents(adapter):
    llm = FakeLLM()
    contract = dataclasses.replace(CONTRACT, max_seconds_per_evaluation=0)
    results = engine_with(llm, contract).run(adapter, requests("a", "b"))
    assert [r.text for r in results] == ["", ""] and llm.count == 0 and llm.removed == [1]


def test_the_base_model_must_be_the_pinned_revision(tmp_path):
    meta = tmp_path / ".cache" / "huggingface" / "download" / "config.json.metadata"
    meta.parent.mkdir(parents=True)
    meta.write_text("f" * 40 + '\n"etag"\n1700000000.0\n')  # what `hf download --local-dir` writes
    assert model_revision(tmp_path) == "f" * 40
    with pytest.raises(RuntimeError, match="the contract pins"):
        VLLMEngine(CONTRACT, tmp_path)


def test_a_rejected_batch_keeps_its_budget():
    llm = FakeLLM(rejects="b")
    contract = dataclasses.replace(CONTRACT, max_seconds_per_document=0)
    results = engine_with(llm, contract).run(None, requests("a", "b", "c"))
    assert [r.text for r in results] == ["", "", ""] and llm.count == 0  # not 30 s each, one by one


def test_a_page_image_that_cannot_be_read_is_not_the_adapters_fault(tmp_path, adapter):
    from pecunia.inference import BenchmarkUnreadable
    with pytest.raises(BenchmarkUnreadable):
        engine_with(FakeLLM()).run(adapter, [Request("a", (tmp_path / "missing.png",), "system", "a")])


# --- results say whether the adapter finished its answer --------------------------------------------------

class Cutting(FakeLLM):
    """Answers to texts ending in "long" stop at the token limit."""

    def step(self):
        outputs = super().step()
        for output in outputs:
            answer = output.outputs[0]
            answer.finish_reason = "length" if answer.text.endswith("long") else "stop"
        return outputs


def test_an_answer_stopped_by_the_token_limit_is_cut_off():
    results = engine_with(Cutting()).run(None, requests("short", "too long"))
    assert [(r.cut_off, r.tokens) for r in results] == [(False, 3), (True, 3)]


def test_answers_that_run_out_of_time_are_cut_off_but_rejected_documents_are_not():
    stalled = engine_with(FakeLLM(stalls=True), dataclasses.replace(CONTRACT, max_seconds_per_document=0))
    assert [r.cut_off for r in stalled.run(None, requests("a", "b"))] == [True, True]
    spent = engine_with(FakeLLM(), dataclasses.replace(CONTRACT, max_seconds_per_evaluation=0))
    assert [r.cut_off for r in spent.run(None, requests("a"))] == [True]
    rejected = engine_with(FakeLLM(rejects="b")).run(None, requests("a", "b", "c"))
    assert [r.cut_off for r in rejected] == [False, False, False]  # too long a prompt is not the adapter's doing


def test_the_echo_engine_can_stand_for_a_cut_off_answer():
    from pecunia.inference import EchoEngine, Result
    engine = EchoEngine(lambda adapter, request: Result("{", 0.0, 8192, True) if request.text == "b" else "{}")
    assert [(r.text, r.cut_off) for r in engine.run(None, requests("a", "b"))] == [("{}", False), ("{", True)]


class Stumbling(FakeLLM):
    """The first step after a batch was queued fails, without the engine being dead."""

    def __init__(self):
        super().__init__()
        self.stumbled = False

    def step(self):
        if not self.stumbled:
            self.stumbled = True
            raise RuntimeError("CUDA error: out of memory")
        return super().step()


def test_a_batch_that_fails_after_it_was_queued_is_aborted_before_it_runs_again():
    llm = Stumbling()
    results = engine_with(llm).run(None, requests("a", "b"))
    assert llm.aborted == ["1-0a1b", "2-0a1b"]               # the batch's requests are taken out of the engine
    assert [r.text for r in results] == ["answer to a", "answer to b"] and llm.count == 4   # then run one by one


class Inspecting(FakeLLM):
    """Notes what the adapter folder holds when the engine loads it."""

    def add_lora(self, lora):
        super().add_lora(lora)
        folder = Path(lora.lora_path)
        self.seen = (folder, sorted(p.name for p in folder.iterdir()),
                     __import__("json").loads((folder / "adapter_config.json").read_text()),
                     (folder / "adapter_model.safetensors").read_bytes())


def test_the_engine_loads_a_folder_the_validator_wrote(tmp_path):
    import json
    adapter = make_adapter(tmp_path / "adapter", fill=3, rank_pattern={}, notes="anything at all", use_rslora=True,
                           base_model_name_or_path="https://example.invalid/model")
    (adapter / "README.md").write_text("not for the engine")
    (adapter / "adapter_model.bin").write_bytes(b"a pickle would be here")
    llm = Inspecting()
    engine_with(llm).run(adapter, requests("a"))
    folder, names, config, weights = llm.seen
    assert names == ["adapter_config.json", "adapter_model.safetensors"]   # no .bin to fall back to, nothing else
    assert config == {"peft_type": "LORA", "r": 8, "lora_alpha": 16, "use_rslora": True, "bias": "none",
                      "target_modules": ["down_proj", "q_proj"]}            # only what decides the computation
    assert weights == (adapter / "adapter_model.safetensors").read_bytes()
    assert not folder.exists()                                              # removed once the adapter is done
    assert json.loads((adapter / "adapter_config.json").read_text())["notes"] == "anything at all"  # original kept


# --- every batch has the same time budget ------------------------------------------------------------------

class Timed(FakeLLM):
    """Answers run side by side on a clock that each step moves on by a second; each takes needs(text) seconds."""

    def __init__(self, monkeypatch, needs):
        super().__init__()
        self.now, self.needs, self.ends, self.aborted_at = 0, needs, {}, []
        monkeypatch.setattr(inference, "time", SimpleNamespace(monotonic=lambda: self.now))

    def enqueue_chat(self, conversations, params, use_tqdm, lora_request):
        ids = super().enqueue_chat(conversations, params, use_tqdm, lora_request)
        for i in ids:
            key = i.rsplit("-", 1)[0]
            self.ends[key] = self.now + self.needs(self.pending[key])
        return ids

    def step(self):
        self.now += 1
        done = {i: text for i, text in self.pending.items() if self.ends[i] <= self.now}
        for i in done:
            del self.pending[i]
        return [SimpleNamespace(request_id=i, finished=True, outputs=[SimpleNamespace(
            text=f"answer to {text}", token_ids=[1, 2, 3], finish_reason="stop")]) for i, text in done.items()]

    def abort_request(self, ids, internal):
        self.aborted_at.append(self.now)
        super().abort_request(ids, internal)


def test_every_batch_has_the_budget_of_a_full_one_within_the_evaluations(monkeypatch):
    budget = CONTRACT.max_seconds_per_document * BATCH
    alone = engine_with(Timed(monkeypatch, lambda text: budget)).run(None, requests("a"))  # a batch of one document
    assert [(r.text, r.timed_out, r.finish) for r in alone] == [("answer to a", False, "stop")]
    llm = Timed(monkeypatch, lambda text: 2 * budget)
    late = engine_with(llm).run(None, requests("a"))
    assert llm.aborted_at == [budget + 1]                   # the first step past its batch's budget
    assert [(r.cut_off, r.timed_out, r.finish) for r in late] == [(True, True, None)]
    # The evaluation's budget bounds every batch: a full batch, then one document that starts 100 s later.
    llm = Timed(monkeypatch, lambda text: 2 * budget if text == "last" else 100)
    contract = dataclasses.replace(CONTRACT, max_seconds_per_evaluation=budget + 50)
    results = engine_with(llm, contract).run(None, requests(*["d"] * BATCH, "last"))
    assert llm.aborted_at == [budget + 51] and [r.timed_out for r in results] == [False] * BATCH + [True]


def test_a_long_answer_is_not_cut_off_for_its_place_in_the_list(monkeypatch):
    slow = CONTRACT.max_seconds_per_document * BATCH // 2   # within a full batch's budget
    seen = []
    for place in (0, BATCH + 6):                            # first, or 39th of 40: in a last batch of 8
        texts = [f"d{i}" for i in range(BATCH + 7)]
        texts.insert(place, "long")
        llm = Timed(monkeypatch, lambda text: slow if text == "long" else 5)
        results = engine_with(llm).run(None, requests(*texts))
        assert not llm.aborted_at and not any(r.cut_off for r in results)
        assert [r.batch for r in results] == [0] * BATCH + [1] * 8
        long = results[place]
        seen.append((long.text, long.tokens, long.cut_off, long.timed_out, long.finish))
    assert seen[0] == seen[1] == ("answer to long", 3, False, False, "stop")


def test_each_result_says_how_its_answer_ended():
    cut = engine_with(Cutting()).run(None, requests("short", "too long"))
    assert [(r.finish, r.timed_out, r.batch) for r in cut] == [("stop", False, 0), ("length", False, 0)]
    stalled = engine_with(FakeLLM(stalls=True), dataclasses.replace(CONTRACT, max_seconds_per_document=0))
    assert [(r.finish, r.timed_out) for r in stalled.run(None, requests("a"))] == [(None, True)]   # aborted
    spent = engine_with(FakeLLM(), dataclasses.replace(CONTRACT, max_seconds_per_evaluation=0))
    assert [(r.finish, r.timed_out) for r in spent.run(None, requests("a"))] == [(None, True)]     # never started
    rejected = engine_with(Cutting(rejects="b")).run(None, requests("a", "b"))
    assert [(r.text, r.finish, r.timed_out) for r in rejected] == [("answer to a", "stop", False), ("", None, False)]


def test_the_engine_runs_offline(monkeypatch, tmp_path):
    import os
    from pecunia import inference
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=lambda *a, **k: FakeLLM()))
    VLLMEngine(dataclasses.replace(CONTRACT, base_revision=None), tmp_path)
    assert all(os.environ[name] == value for name, value in inference.OFFLINE.items())
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["VLLM_PLUGINS"] == ""
