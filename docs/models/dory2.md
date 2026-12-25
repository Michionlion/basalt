# NVIDIA Nemotron Labs Dory2.0 4B

Dory2 is a dense text model with 52 physical layers. The engine executes the 24 middle layers twice, for 76 layer visits. The visits share weights. Each has independent attention cells or its own convolution history and delta state.

## Build a pack

Download the complete [NVFP4 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) or the [BF16 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16). Keep the configuration, tokenizer, generation settings and chat template beside the weight shards. The NVFP4 release also needs `quantization_allocation.json`.

```sh
python3 tools/convert/convert.py --checkpoint CHECKPOINT_DIR --out Dory2.basalt
python3 tools/convert/convert.py --checkpoint CHECKPOINT_DIR --verify Dory2.basalt
```

The mixed pack keeps the release’s NVFP4 codes and tensor scales, tiles the block scales and stores the MXFP8 codes with their per-32 scales. The embedding and any other BF16 matrices stay BF16. The BF16 pack keeps all matrices in BF16. Both packs widen normalization, bias and convolution values to FP32. Verification reads back every section, including the tokenizer, and repeats the tensor conversion.

The matrix kernels expand weights in registers and use BF16 activations for both prompt and decode. They group projections with the same storage format. Recurrent state and convolution history stay in FP32. Restoring a checkpoint and replaying the same suffix reproduces the same logits. Changing the prompt chunk boundaries can give slightly different logits because a scaled matrix product and its residual addition can round together.

## Run

```sh
python3 serve/server.py --model Dory2.basalt --max-context 8192 --temperature 1 --top-p 0.95 --top-k 0
```

The engine uses one card and one text slot. The context limit is 262,144 tokens. The nine full attention visits need 36 KiB of FP16 KV per token, or 9 GiB at the limit, in addition to model weights, recurrent state and workspace. Reduce `--max-context` to fit the available memory.

Thinking is on by default. Set `reasoning_effort` to `high` for regular thinking or `medium` for efficient thinking. A client asking for `low` gets the efficient prompt. Use `none` to disable thinking. The template uses ChatML, XML tool calls and the model’s own history setting. The number of recurrent passes stays constant across reasoning levels.

The model has no drafter, image input or multi-card support. Use `-DBASALT_MODELS=dory2` for a build containing just this architecture.
