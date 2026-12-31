# Muse Glimmer 1.5 on Megatron-Bridge: BF16 checkpoint conversion

Lossless BF16 import and export of `meta-models/Muse-Glimmer-1.5-30B`, and a Megatron forward that follows the checkpoint's arithmetic. The Miles trainer uses this branch to reach zero KL against SGLang. There is no PR for this work.

Megatron-Bridge is archived, so this branch is frozen. The same fixes are on the [Megatron-LM branch](https://github.com/bzhng-development/Megatron-LM/tree/glimmer/zero-kl-work), where the Bridge code moved. This branch can be dropped once Miles uses a Megatron-LM with those fixes.

## Changes

| Component | Before | This branch |
| --- | --- | --- |
| Final RMSNorm gain | Stored as `gain - 1` and restored in BF16, which changed 1,163 of 6,656 values | Stored as is |
| Query scale | Folded into the attention softmax scale | Multiplied into the query after QK RMSNorm and before RoPE |
| Logit scale and soft cap | Model dtype (BF16) | FP32 |
| Vision patch order (`use_ij_pos_encoding`) | Ignored on import and dropped on export | Kept in both directions |

The first three apply only to checkpoints with `use_ij_pos_encoding: true`, as in Glimmer 1.5. Older Glimmer checkpoints keep the previous path.

NVFP4 and MXFP8 need no changes here. Miles quantizes the BF16 weights in its own forward.

## Environment

| Component | Version |
| --- | --- |
| Docker image | `radixark/miles:dev-202612311231` |
| Image digest | `sha256:c6039da3211f20743ac41834b31a2b37050011749c0076daaf46acc6dc37e828` |
| Megatron-Bridge | `7ec93daf3a741398b2b74901e3bfab01bd210b44` |
| Megatron-LM | `935fd60fc6234ab98c92437e20f91296e3be5e6a`, NVIDIA's version, as the submodule |

```bash setup
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/Megatron-Bridge.git bridge
git -C bridge checkout --detach 7ec93daf3a741398b2b74901e3bfab01bd210b44
git -C bridge submodule update --init --depth 1 3rdparty/Megatron-LM
export PYTHONPATH="$PWD/bridge/src:$PWD/bridge/3rdparty/Megatron-LM"
```

The trainer recipe and KL results are in the [Miles branch](https://github.com/bzhng-development/miles/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md). Serving is in the [SGLang branch](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md).

## Tests

```bash test
cd bridge
/opt/sglang/bin/python3 -m pytest -q tests/unit_tests/models/muse_glimmer/test_muse_glimmer.py
```

24 tests pass on CPU and 2 need a GPU. All 26 pass on B300.

## Limits

- Text and still images only. Video inputs are untested.
- One B300 host only.
