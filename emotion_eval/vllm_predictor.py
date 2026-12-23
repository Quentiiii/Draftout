"""Local, batched vLLM inference with the same image processing as GRPO."""

from .sampling import batch_seed


def engine_settings(args):
    """JSON-serializable settings saved with each evaluation for reproducibility."""
    max_sequences = min(args.batch_size, 128)
    capture_sizes = sorted({1, max_sequences, *(
        size for size in (2, 4, 8, 16, 32, 64, 128) if size <= max_sequences
    )})
    return {
        "dtype": args.dtype,
        "tensor_parallel_size": 1,
        "max_model_len": 1024 + args.max_new_tokens,
        "max_num_seqs": max_sequences,
        "max_num_batched_tokens": 4096,
        "gpu_memory_utilization": 0.35,
        "enforce_eager": False,
        "enable_prefix_caching": False,
        "enable_chunked_prefill": True,
        "limit_mm_per_prompt": {"image": 1, "video": 0},
        "mm_processor_kwargs": {
            "size": {"shortest_edge": args.min_pixels, "longest_edge": args.max_pixels},
        },
        "compilation_config": {
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": capture_sizes,
            "pass_config": {"fuse_allreduce_rms": False},
        },
        "kernel_config": {"enable_flashinfer_autotune": False},
        "seed": args.seed,
    }


class VLLMPredictor:
    def __init__(self, args):
        if args.device not in ("auto", "cuda", "cuda:0"):
            raise ValueError("vLLM uses the first visible GPU; select it with CUDA_VISIBLE_DEVICES.")
        import torch
        from transformers import AutoProcessor
        from vllm import LLM

        if not torch.cuda.is_available():
            raise RuntimeError("vLLM evaluation requires an available CUDA GPU.")
        self.args = args
        self.processor = AutoProcessor.from_pretrained(str(args.model), local_files_only=True)
        self.llm = LLM(model=str(args.model), **engine_settings(args))
        self.last_generation_metadata = []
        print(f"Loaded {args.model} with vLLM on visible GPU 0", flush=True)

    def predict(self, samples, prompt):
        from qwen_vl_utils import fetch_image
        from vllm import SamplingParams

        args = self.args
        # These training recipes contain <image>\n before their prompt text.
        text_prompt = "\n" + prompt if args.prompt_style in ("grpo", "draft_grpo", "emor3") else prompt
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": text_prompt},
        ]}]
        rendered = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        sampling = SamplingParams(
            n=1,
            temperature=args.temperature if args.do_sample else 0.0,
            top_p=args.top_p if args.do_sample else 1.0,
            top_k=(args.top_k or -1) if args.do_sample else -1,
            min_p=args.min_p if args.do_sample else 0.0,
            max_tokens=args.max_new_tokens,
            presence_penalty=args.presence_penalty,
            repetition_penalty=args.repetition_penalty,
            seed=batch_seed(args.seed, samples) if args.do_sample else args.seed,
            skip_special_tokens=True,
        )
        images = []
        try:
            for sample in samples:
                images.append(fetch_image({
                    "image": str(sample.image_path),
                    "min_pixels": args.min_pixels,
                    "max_pixels": args.max_pixels,
                }, image_patch_size=16))
            requests = [
                {"prompt": rendered, "multi_modal_data": {"image": image}}
                for image in images
            ]
            responses = self.llm.generate(requests, sampling_params=sampling, use_tqdm=False)
            if len(responses) != len(samples) or any(len(r.outputs) != 1 for r in responses):
                raise RuntimeError("vLLM did not return exactly one answer per image.")
            self.last_generation_metadata = [{
                "generated_tokens": len(r.outputs[0].token_ids),
                "finish_reason": r.outputs[0].finish_reason,
            } for r in responses]
            return [r.outputs[0].text for r in responses]
        finally:
            for image in images:
                image.close()
