# cvector-generator

This example demonstrates how to generate a control vector using gguf models.

Related PRs:
- [Add support for control vectors](https://github.com/ggml-org/llama.cpp/pull/5970)
- (Issue) [Generate control vector using llama.cpp](https://github.com/ggml-org/llama.cpp/issues/6880)
- [Add cvector-generator example](https://github.com/ggml-org/llama.cpp/pull/7514)

## Examples

```sh
# CPU only
./cvector-generator -m ./llama-3.Q4_K_M.gguf

# With GPU
./cvector-generator -m ./llama-3.Q4_K_M.gguf -ngl 99

# With advanced options
./cvector-generator -m ./llama-3.Q4_K_M.gguf -ngl 99 --pca-iter 2000 --pca-batch 100

# Using mean value instead of PCA
./cvector-generator -m ./llama-3.Q4_K_M.gguf --method mean

# To see help message
./cvector-generator -h
# Then, have a look at "cvector" section
```

## Tips and tricks

If you have multiple lines per prompt, you can escape the newline character (change it to `\n`). For example:

```
<|im_start|>system\nAct like a person who is extremely happy.<|im_end|>
<|im_start|>system\nYou are in a very good mood today<|im_end|>
```

Example to use output file with `llama-cli`:

(Tips: The control vector works better when apply to layers higher than 10)

```sh
./llama-cli -m ./llama-3.Q4_K_M.gguf -p "<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful assistant<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nSing a song<|im_end|><|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n" --special --control-vector-scaled ./control_vector.gguf 0.8 --control-vector-layer-range 10 31
```

## Projection mode

By default a control vector is added to the hidden states. A file with the metadata `controlvector.mode = "project"` removes its directions instead:

`h -= sum_k s_k * max(h.u_k - level_k, 0) * u_k`

| Metadata | Type | Meaning |
|---|---|---|
| `controlvector.mode` | string | `add` (default) or `project` |
| `controlvector.one_sided` | bool | only remove what is above the level (the `max` above), default false |
| `controlvector.strength` | f32 | multiplies all the directions, default 1. The scale of `--control-vector-scaled` multiplies it too |

| Tensors (F32) | Shape | Where |
|---|---|---|
| `direction.N`, `level.N` | `[n_embd, K]`, `[K]` | after layer N |
| `attn_out.N`, `attn_out_level.N` | `[n_embd, K]`, `[K]` | the attention output of layer N, before it is added to the residual stream |
| `ffn_out.N`, `ffn_out_level.N` | `[n_embd, K]`, `[K]` | the feed-forward output of layer N, before it is added to the residual stream |

- N counts the layers from 0. The levels are optional (0 if missing).
- A direction is stored as strength times unit vector, it is not normalized. A level is the component along the unit vector that is left in place.
- The attention and feed-forward outputs need support in the model's graph (currently Qwen4), other models refuse the file.

`llama-server` uses the control vector for every request, except for the ones with `"control_vector": false`.
