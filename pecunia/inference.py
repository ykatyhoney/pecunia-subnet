"""Running the base model, alone or with one miner's LoRA adapter, over a batch of documents."""
from __future__ import annotations

import logging
import os
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Protocol

from .adapter import write_engine_folder
from .contract import Contract
from .prompt import Request, load_image

log = logging.getLogger(__name__)
BATCH = 32            # documents per batch: bounds the page images held in memory at once
MIN_PIXELS = 65_536   # the processor's floor; pages from prompt.load_image are normally far above it


@dataclass(frozen=True)
class Result:
    text: str
    seconds: float         # inference time charged to this document
    tokens: int = 0        # tokens generated
    cut_off: bool = False  # the answer hit the token limit or ran out of time: the adapter did not finish it
    finish: str | None = None  # why the engine ended it: "stop", or "length" at the token limit; None: no answer
    timed_out: bool = False    # the time budget ran out before the answer was finished, or before it was started
    batch: int | None = None   # the batch the document ran in, counted from 0; None for an engine without batches


def _finish(output) -> str | None:
    reason = getattr(output.outputs[0], "finish_reason", None)
    return None if reason is None else str(reason)


def _cut(output) -> bool:
    return _finish(output) == "length"


OFFLINE = {"VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "VLLM_PLUGINS": "", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}


class EngineFailure(RuntimeError):
    """The inference engine itself broke; no adapter is to blame, and the validator should restart."""


class AdapterRejected(RuntimeError):
    """The engine could not load this adapter: the adapter's fault, unlike anything that goes wrong afterwards."""


class BenchmarkUnreadable(OSError):
    """A page image or OCR file of the benchmark could not be read: a problem on this machine, not the adapter's."""


class Engine(Protocol):
    def run(self, adapter_dir: Path | None, requests: list[Request]) -> list[Result]:
        """One result per request, in order. adapter_dir None runs the plain base model."""


def model_revision(model_dir: Path) -> str | None:
    """The Hugging Face commit a local copy was downloaded at, as `hf download --local-dir` records it."""
    try:
        text = (Path(model_dir) / ".cache" / "huggingface" / "download" / "config.json.metadata").read_text("utf-8")
    except OSError:
        return None
    return text.split("\n", 1)[0].strip() or None


class VLLMEngine:
    """vLLM 0.33: one copy of the base model; each miner's adapter is loaded, run and removed in turn.

    Linux with an NVIDIA GPU (compute capability 8.0+ for bf16). vLLM only ever gets local paths,
    so it never downloads anything, and adapters are tensors only, so nothing a miner submits can run.
    Every batch, a shorter last one too, has contract.max_seconds_per_document for each of the BATCH
    documents a batch can hold, so a document's budget does not depend on where in the list it falls;
    documents still running when their batch's budget is spent are aborted and get an empty answer. All of
    one adapter's documents share contract.max_seconds_per_evaluation; those not started by then get none either.
    """

    def __init__(self, contract: Contract, model_dir: Path, gpu_memory_utilization: float = 0.9):
        found = model_revision(model_dir)
        if contract.base_revision and found and found != contract.base_revision:
            raise RuntimeError(f"{model_dir} holds {contract.base_model} at {found}, but the contract pins "
                               f"{contract.base_revision}: download that revision")
        if contract.base_revision and not found:
            log.warning("cannot tell which revision %s holds; it must be %s", model_dir, contract.base_revision)
        # Set, not defaulted: the engine runs on files a miner sent, and nothing in it may reach the network
        # (usage statistics, a model or tokenizer download) or load code from installed plugins.
        for name, value in OFFLINE.items():
            os.environ[name] = value
        from vllm import LLM

        self.contract = contract
        self.llm = LLM(str(Path(model_dir).resolve()), dtype="bfloat16", seed=0, max_model_len=contract.max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization,
                       limit_mm_per_prompt={"image": contract.max_pages, "video": 0},
                       mm_processor_kwargs={"min_pixels": MIN_PIXELS, "max_pixels": contract.max_image_pixels},
                       enable_lora=True, max_lora_rank=contract.max_lora_rank, max_loras=1,
                       lora_target_modules=["qkv_proj", "o_proj", "gate_up_proj", "down_proj"])
        self.adapters = 0

    @staticmethod
    def _engine(call):
        """Run one engine call; a dead engine becomes EngineFailure, never an adapter's fault."""
        try:
            return call()
        except Exception as exc:
            if "EngineDead" in type(exc).__name__:
                raise EngineFailure(f"vLLM engine died: {exc}") from exc
            raise

    def messages(self, request: Request) -> list[dict]:
        try:
            images = [{"type": "image_pil", "image_pil": load_image(path, self.contract.max_image_pixels)}
                      for path in request.images]
        except OSError as exc:
            raise BenchmarkUnreadable(f"a page image could not be read: {str(exc)[:200]}") from None
        return [{"role": "system", "content": request.system},
                {"role": "user", "content": images + [{"type": "text", "text": request.text}]}]

    def run(self, adapter_dir: Path | None, requests: list[Request]) -> list[Result]:
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest

        # Explicit parameters: without them vLLM samples with the model's defaults and stops at 16 tokens.
        params = SamplingParams(temperature=0.0, max_tokens=self.contract.max_new_tokens, seed=0)
        lora, scratch = None, None
        if adapter_dir is not None:
            # The engine reads a folder the validator wrote: the checked weights and a config of the fields that
            # matter (adapter.engine_config), never the miner's own config or any other file it sent.
            # The package passed check() already, so a failure here is this machine's (a lost file, a full disk):
            # it propagates as an ordinary error, never as the adapter's fault.
            scratch = tempfile.TemporaryDirectory(prefix="pecunia-lora-")
            try:
                folder = write_engine_folder(Path(adapter_dir), Path(scratch.name) / "adapter")
            except BaseException:
                scratch.cleanup()
                raise
            self.adapters += 1  # a fresh id and name per adapter: vLLM caches adapters by id
            lora = LoRARequest(f"adapter-{self.adapters}", self.adapters, str(folder))
            try:
                self._engine(lambda: self.llm.llm_engine.add_lora(lora))  # a bad adapter fails here, before any request
            except EngineFailure:
                raise
            except Exception as exc:
                raise AdapterRejected(f"the engine could not load the adapter: {str(exc)[:300]}") from exc
        try:
            # Shared caches would let whichever adapter runs first pay for everyone's image work.
            self._engine(self.llm.reset_mm_cache)
            self._engine(self.llm.reset_prefix_cache)
            results, until = [], time.monotonic() + self.contract.max_seconds_per_evaluation
            for index, start in enumerate(range(0, len(requests), BATCH)):
                batch = requests[start:start + BATCH]
                if time.monotonic() >= until:  # the evaluation's budget is spent: the rest never starts
                    found = [Result("", 0.0, cut_off=True, timed_out=True) for _ in batch]
                else:
                    found = self._batch(batch, params, lora, until)
                results += [replace(r, batch=index) for r in found]
            return results
        finally:
            if lora is not None:
                try:
                    self._engine(lambda: self.llm.llm_engine.remove_lora(lora.lora_int_id))
                except Exception as exc:  # never hide an error that is already on its way out
                    log.warning("removing %s failed: %s", lora.lora_name, exc)
            if scratch is not None:
                scratch.cleanup()

    def _generate(self, batch: list[Request], params, lora, deadline: float) -> tuple[list, float]:
        """Outputs in request order (None where they were still running at the deadline), and the seconds taken."""
        engine, began = self.llm.llm_engine, time.monotonic()
        ids = self._engine(lambda: self.llm.enqueue_chat([self.messages(r) for r in batch], params,
                                                         use_tqdm=False, lora_request=lora))
        external = [i.rsplit("-", 1)[0] for i in ids]  # outputs carry the id without the engine's suffix
        done = {}
        try:
            while self._engine(engine.has_unfinished_requests):
                for output in self._engine(engine.step):
                    if output.finished:
                        done[output.request_id] = output
                if time.monotonic() > deadline:
                    late = [i for i, e in zip(ids, external) if e not in done]
                    if late:
                        self._engine(lambda late=late: engine.abort_request(late, internal=True))
                    break
        except EngineFailure:
            raise
        except Exception:
            # The caller runs these documents again one at a time. What is still queued from this try must not
            # run beside them, on the same GPU and inside the same time budget.
            left = [i for i, e in zip(ids, external) if e not in done]
            try:
                if left:
                    engine.abort_request(left, internal=True)
            except Exception as exc:
                log.warning("aborting a failed batch's requests failed: %s", str(exc)[:200])
            raise
        return [done.get(e) for e in external], time.monotonic() - began

    def _batch(self, batch: list[Request], params, lora, until: float) -> list[Result]:
        # A full batch's budget, whatever this batch's size: a document's budget must not depend on its place in the
        # list. In proportion to the size, a long answer that a full batch finishes would be cut off in a short last
        # batch. The evaluation's budget still bounds every batch.
        deadline = min(time.monotonic() + self.contract.max_seconds_per_document * BATCH, until)
        try:
            outputs, elapsed = self._generate(batch, params, lora, deadline)
        except (EngineFailure, BenchmarkUnreadable):
            raise
        except Exception:
            # One document the engine rejects (too long, say) aborts the whole batch: run them one at a time,
            # within the same budget.
            return [self._single(r, params, lora, deadline) for r in batch]
        # Documents in a batch share the GPU: each finished one is charged its share of the time by tokens
        # generated; those that ran out of time are charged all of it.
        tokens = [max(1, len(o.outputs[0].token_ids)) if o is not None else 0 for o in outputs]
        total = sum(tokens) or 1
        return [Result(o.outputs[0].text, elapsed * n / total, n, _cut(o), _finish(o)) if o is not None
                else Result("", elapsed, cut_off=True, timed_out=True) for o, n in zip(outputs, tokens)]

    def _single(self, request: Request, params, lora, deadline: float) -> Result:
        if time.monotonic() >= deadline:
            return Result("", 0.0, cut_off=True, timed_out=True)
        try:
            outputs, elapsed = self._generate([request], params, lora, deadline)
        except (EngineFailure, BenchmarkUnreadable):
            raise
        except Exception as exc:  # logged without the document's id: the hidden set's ids stay out of logs
            # Every exception, on purpose. The engine refusing one document (too long a prompt) must cost that
            # document only, and vLLM's own validation errors are not ValueErrors (vllm.exceptions), so the type
            # does not tell a refused document from a hiccup of the machine. Narrowing this needs a GPU to test.
            log.warning("a document could not be run: %s", str(exc)[:200])
            return Result("", 0.0)
        output = outputs[0]
        if output is None:
            return Result("", elapsed, cut_off=True, timed_out=True)
        return Result(output.outputs[0].text, elapsed, len(output.outputs[0].token_ids), _cut(output), _finish(output))


class EchoEngine:
    """Answers from a function instead of a model: for tests and dry runs without a GPU. The function returns
    the answer's text, or a whole Result to stand for an answer that was cut off."""

    def __init__(self, answer: Callable[[Path | None, Request], str | Result]):
        self.answer = answer

    def run(self, adapter_dir: Path | None, requests: list[Request]) -> list[Result]:
        answers = [self.answer(adapter_dir, r) for r in requests]
        return [a if isinstance(a, Result) else Result(a, 0.0) for a in answers]
