# VaultBox branch

This branch is llama.cpp with support for the SenseNova Loop architecture, used by the
[Arca](https://huggingface.co/VaultBox/Arca-9B-GGUF) models from [VaultBox](https://vaultbox.ai).

It is upstream llama.cpp plus:

- **SenseNova Loop support** from the upstream pull request
  [ggml-org/llama.cpp#32588](https://github.com/ggml-org/llama.cpp/pull/32588) by its authors (text generation, image input,
  MTP head), as of its Dec 13 head.
- **Speculative decoding for this architecture:** recurrent-state rollback, so MTP and DFlash2 drafts can be verified and
  rejected tokens rolled back.
- **DFlash2 final-norm feature:** a DFlash2 helper model can read the final normalized hidden state as a target feature
  (`target_feature_sources: final_postnorm`), with the matching option in the GGUF converter.
- **A faster stream mixer:** the 2x2 Sinkhorn normalization in closed form, keeping only the two independent weights so the
  stream merge does less work. Decode is 12.5% faster at Q8_0 and 20% faster at 4-bit (RTX 5000 Ada), with output equal to
  the iterated version within floating-point noise.

The rollback and mixer changes are offered back in [blueswhen/llama.cpp#2](https://github.com/blueswhen/llama.cpp/pull/2), on the
branch of #32588. Everything else is unchanged, and the branch is kept close to upstream so the changes can go back into it.

## Build

Same as llama.cpp, for example with CUDA:

```bash
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
```

## Run Arca

```bash
llama-server -m Arca-9B-Q4.gguf --mmproj mmproj-Arca-9B-Q5_K.gguf -ngl 99 -c 98304 -fa on \
  -ctk q4_0 -ctv q4_0 --jinja --spec-type draft-mtp --spec-draft-n-max 2
```

`master` mirrors upstream llama.cpp.
