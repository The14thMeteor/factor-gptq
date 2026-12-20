"""Sequential W4A16 export with the optional LLM Compressor integration."""

from pathlib import Path


def quantize_model(
    model,
    tokenizer,
    recipe,
    loader,
    output_dir: str | Path,
    *,
    low_vram: bool = False,
    pin_weights: bool = False,
):
    """Calibrate a causal LM on one example per batch and save compressed weights.

    Load the model on CPU for offload. Set pin_weights to use pinned
    staging with the standard pipeline. Low-VRAM mode also isolates the
    output projection and saves on CPU.
    """
    from llmcompressor import oneshot

    targets = None
    if low_vram:
        from compressed_tensors.offload import remove_dispatch
        from llmcompressor.utils.pytorch.module import get_no_split_params

        if any(p.device.type != "cpu" for p in model.parameters()):
            raise ValueError("Load the model on CPU for low_vram")
        # Keep the vocabulary projection out of the last decoder block's solve.
        blocks = get_no_split_params(model)
        head = model.get_output_embeddings()
        if not isinstance(blocks, str) and head is not model.get_input_embeddings():
            head_name = next((n for n, m in model.named_modules() if m is head), None)
            if head_name:
                targets = [*blocks, head_name]

    oneshot(
        model=model,
        processor=tokenizer,
        recipe=recipe,
        dataset=loader,
        pipeline="sequential",
        num_calibration_samples=len(loader),
        max_seq_length=256,
        shuffle_calibration_samples=False,
        sequential_targets=targets,
        sequential_targets_per_subgraph=1,
        sequential_offload_device="cpu",
        stage_weights_in_pinned_memory=low_vram or pin_weights,
        save_compressed=True,
        output_dir=None if low_vram else str(output_dir),
    )
    if low_vram:
        # Compare tied embeddings and write the checkpoint on the CPU.
        remove_dispatch(model, onload_tensors=False)
        model.save_pretrained(str(output_dir), save_compressed=True)
        tokenizer.save_pretrained(str(output_dir))
