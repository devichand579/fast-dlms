"""One-prompt execution of the evaluated proxy-search method."""
from importlib import import_module, resources
import json
import math
import time

from .models.registry import checkpoint_path
from .method.stops import first_stop, wrap_trajectory
from .streaming import TextStream


def finite_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    return value


def render(tokenizer, messages):
    messages = [dict(message) for message in messages]
    prefix = ""
    if messages and messages[-1]["role"] == "assistant":
        prefix = messages.pop()["content"]
    if not messages or any(message.get("role") not in ("system", "user", "assistant")
                           or not isinstance(message.get("content"), str) for message in messages):
        raise ValueError("A nonempty conversation with text messages is required.")
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prefix


def dream_layout(root):
    from .models.checkpoint import checkpoint_name
    layout = json.loads(resources.files("fastdlms.models.dream").joinpath("layout.json").read_text())
    config = json.loads((root / "config.json").read_text())
    expected = {"hidden_size": "HiddenSize", "intermediate_size": "IntermediateSize",
                "num_hidden_layers": "NumLayers", "num_attention_heads": "NumAttnHeads",
                "num_key_value_heads": "NumKVHeads", "vocab_size": "VocabSize",
                "rope_theta": "RopeTheta", "rms_norm_eps": "RMSNormEps", "mask_token_id": "MaskTokenID"}
    if any(config.get(key) != layout["config"][field] for key, field in expected.items()):
        raise ValueError("Dream checkpoint architecture differs from the evaluated model.")
    index = root / "model.safetensors.index.json"
    weight_map = json.loads(index.read_text())["weight_map"]
    if {checkpoint_name(tensor["name"]) for tensor in layout["tensors"]} != set(weight_map):
        raise ValueError("Unexpected Dream checkpoint tensors.")
    layout["model"] = str(index)
    layout["config"]["MaxSeqLen"] = config["max_position_embeddings"]
    return layout


class Engine:
    """Load one model once; every generate call handles one distinct input."""

    def __init__(self, family, bits=4, model_dir=None, on_status=None):
        import mlx.core as mx
        if bits not in (4, 6, 8):
            raise ValueError("Precision must be Q4, Q6 or Q8.")
        self.family, self.bits, self.mx = family, bits, mx
        self.on_status = on_status
        root = checkpoint_path(family, model_dir)
        self.settings = json.loads(resources.files("fastdlms.method").joinpath("profiles.json").read_text())[family]
        if family in ("dream", "llada"):
            self.joint = import_module(f"fastdlms.method.{family}.trajectory")
            self.schedulers = import_module(f"fastdlms.method.{family}.schedulers")
            self.selection = import_module(f"fastdlms.method.{family}.selection")
            self.batching = import_module(f"fastdlms.method.{family}.batching")
            if family == "dream":
                from .models.dream.base import load_tokenizer
                from .models.dream.window import WindowDream
                self.tokenizer = load_tokenizer(root)
                self.tokenizer.chat_template = json.loads((root / "tokenizer_config.json").read_text())["chat_template"]
                self.model = WindowDream(dream_layout(root), bits, "none", host_embedding=True,
                                         weight_source="checkpoint")
            else:
                from .models.llada.model import LLaDADiffusion
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False)
                self.model = LLaDADiffusion(root, bits)
            self.model.defer_head_eval = True
            self.model.head_projection_chunks = 1
            self.model.profile_steps = False
            self.model.candidate_batch_size = 2
            self.mask = 151666 if family == "dream" else 126336
            self.eos = (151643, 151645) if family == "dream" else (126081, 126348)
            if on_status:
                on_status("Warming model")
            warm = self.tokenizer.encode(render(self.tokenizer, [{"role": "user", "content": "Say hello."}]))
            features = self.model.forward(warm + [self.mask] * 32, list(range(len(warm), len(warm) + 32)))
            mx.eval(features)
            del features
        else:
            from .models.nemotron.model import NemotronDiffusion
            from .method.nemotron.generation import tokenizer_at
            from .method.nemotron.search import search
            self.search = search
            self.tokenizer = tokenizer_at(root)
            self.model = NemotronDiffusion(root, bits=bits, residual_float32=True)
            if on_status:
                on_status("Warming model")
            for causal in (True, False):
                features, cache = self.model.features([1] * 32, list(range(32)), causal=causal)
                mx.eval(self.model.linear(features, "output"), cache)
            del features, cache
        mx.synchronize()
        mx.clear_cache()

    def _decode(self, ids, cap, stops, on_prefix=None):
        announced = False

        def selected_text(text):
            nonlocal announced
            if not announced:
                announced = True
                if self.on_status:
                    self.on_status("Generating answer")
            if on_prefix:
                on_prefix(text)

        if self.family == "nemotron":
            def check(tokens):
                text = self.tokenizer.decode(tokens, skip_special_tokens=True)
                selected_text(text)
                return first_stop(text, stops) is not None

            check = check if stops or on_prefix or self.on_status else None
            result = self.search(self.model, ids, cap, 32, .2, "proxy", 42, task_stop_check=check)
            if stops and first_stop(self.tokenizer.decode(result["generated_ids"], skip_special_tokens=True), stops) is not None:
                result.update(stop_reason="resolved_task_stop", task_stop_during_generation=True)
            return result
        joint = self.joint
        options = self.schedulers.PaperOptions(**dict(self.settings["paper_options"], n=cap))
        pool, seeds = self.selection.joint_candidate_pool(options, self.schedulers.NAMES, 2, 42)
        shared = joint.SharedPrefill()
        batcher = self.batching.PrefixBatchEvaluator(2, deduplicate=True)

        def trajectory(model, prompt, option, progress):
            iterator = joint.paper_trajectory(model, prompt, option, progress, shared_prefill=shared)
            return (wrap_trajectory(iterator, progress, len(prompt), self.tokenizer, stops, self.mask, self.eos,
                                    on_prefix=selected_text)
                    if stops or on_prefix or self.on_status else iterator)

        result = self.selection.generate_selected(self.model, ids, options, candidates=8, prefix_steps=4, seed=42,
            trajectory_fn=trajectory, selection_rule="proxy", candidate_options=pool, candidate_seeds=seeds,
            selection_stages=[(4, 2), (17, 1)], selection_budget_unit="steps", prefix_batch_evaluator=batcher)
        result["candidate_prefix_batching"] = batcher.report()
        return result

    def generate(self, prompt, max_tokens=256, stops=(), on_text=None):
        return self.generate_messages([{"role": "user", "content": prompt}], max_tokens, stops, on_text=on_text)

    def generate_messages(self, messages, max_tokens=256, stops=(), on_text=None):
        if max_tokens < 1 or (self.family == "nemotron" and max_tokens < 32):
            raise ValueError("Token budget must be positive; Nemotron requires at least 32 for prefix selection.")
        if any(not isinstance(stop, str) or not stop for stop in stops):
            raise ValueError("Stop strings must be nonempty text.")
        mx = self.mx
        mx.synchronize()
        started = time.perf_counter()
        first_text = None

        def emit(delta):
            nonlocal first_text
            if first_text is None:
                first_text = time.perf_counter() - started
            on_text(delta)

        stream = TextStream(emit, stops) if on_text is not None else None
        if self.on_status:
            self.on_status("Exploring eight candidates")
        ids = self.tokenizer.encode(render(self.tokenizer, messages))
        if len(ids) + max_tokens > self.model.cfg["MaxSeqLen"]:
            raise ValueError("Prompt and generation budget exceed the model context.")
        result = self._decode(ids, max_tokens, tuple(stops), on_prefix=stream.feed if stream else None)
        raw_text = self.tokenizer.decode(result["generated_ids"], skip_special_tokens=True)
        end = first_stop(raw_text, stops)
        text = raw_text if end is None else raw_text[:end]
        count = len(self.tokenizer.encode(text, add_special_tokens=False))
        if stream:
            stream.finish(text)
        mx.synchronize()
        seconds = time.perf_counter() - started
        result.update(family=self.family, bits=self.bits, max_tokens=max_tokens, text=text, raw_text=raw_text,
            output_tokens=count, raw_generated_tokens=len(result["generated_ids"]), seconds=seconds,
            tok_per_sec=count / seconds, actual_tok_per_sec=count / seconds,
            stop_trimmed=end is not None, input_batch_size=1,
            generation_valid=result.get("generation_valid", True))
        result.update(streamed_chunks=stream.chunks if stream else 0,
                      time_to_first_text_seconds=first_text)
        mx.clear_cache()
        return finite_json(result)
