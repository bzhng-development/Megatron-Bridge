# Muse Glimmer 1.5 in Megatron-Bridge

This branch makes Megatron-Bridge load and export `meta-models/Muse-Glimmer-1.5-30B` in BF16 without changing weights, and makes the decoder and vision tower follow the checkpoint's arithmetic. Miles trains with it. There is no PR for this work.

Megatron-Bridge is archived, so this branch stays as it is. The same fixes are on the [Megatron-LM branch](https://github.com/bzhng-development/Megatron-LM/tree/glimmer/zero-kl-work), where the Bridge code moved. Once Miles uses a Megatron-LM version that contains them, this branch is no longer needed.

## Changes

- Keep the final RMSNorm gain as stored. Subtracting one and adding it back in BF16 changed 1,163 of its 6,656 values.
- Apply the query gain after normalization and before RoPE. Scale and soft-cap the logits in FP32.
- Keep the vision patch order flag on import and export. Older configs without the flag keep the previous order.

## Use it

Miles expects this revision and its Megatron-LM submodule on `PYTHONPATH`:

```bash setup
git clone --filter=blob:none --no-checkout https://github.com/bzhng-development/Megatron-Bridge.git bridge
git -C bridge checkout --detach 7ec93daf3a741398b2b74901e3bfab01bd210b44
git -C bridge submodule update --init --depth 1 3rdparty/Megatron-LM
export PYTHONPATH="$PWD/bridge/src:$PWD/bridge/3rdparty/Megatron-LM"
```

The submodule is NVIDIA's Megatron-LM at `935fd60fc6234ab98c92437e20f91296e3be5e6a`. The full trainer recipe and results are in the [Miles branch](https://github.com/bzhng-development/miles/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md). The serving side is in the [SGLang branch](https://github.com/bzhng-development/sglang/blob/glimmer/zero-kl-work/MUSE_GLIMMER_1_5.md).

## Tests

Run in the image `radixark/miles@sha256:7326cfb11559ab62ee79cd66cf8a3ddfaa022b824c885a91902e181937ca518d` with the `PYTHONPATH` above:

```bash test
cd bridge
/opt/sglang/bin/python3 -m pytest -q tests/unit_tests/models/muse_glimmer/test_muse_glimmer.py
```

24 passed and 2 were skipped, without using a GPU.

## Limits

- Covers text and still images. Video inputs were not tested.
- Checked on one B300 host.
