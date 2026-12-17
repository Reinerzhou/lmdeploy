# Speculative Decoding

Speculative decoding is an optimization technique that introcude a lightweight draft model to propose multiple next tokens and then, the main model verify and choose the longest matched tokens in a forward pass. Compared with standard auto-regressive decoding, this methold lets the system generate multiple tokens at once.

:::{note}
This is an experimental feature in lmdeploy.
:::

On the PyTorch CUDA backend, `GenerationConfig.random_seed` (or `seed` in the OpenAI API) controls draft acceptance, rejected-token recovery, and bonus-token sampling. Random numbers are tied to each request's seed and token position, independently of other requests. Repeating the same seed reproduces sampling when logits and draft tokens are identical; changes in batching, hardware, or model computation can still change the output. Enabling speculative decoding does not guarantee the same token sequence as ordinary autoregressive decoding with the same seed.

For input scoring (`logprob_start_len >= 0`), run without speculative decoding.

## Examples

Here are some examples.

### Eagle 3

#### Prepare

Install [flash-atten3 ](https://github.com/Dao-AILab/flash-attention?tab=readme-ov-file#flashattention-3-beta-release)

```shell
git clone --depth=1 https://github.com/Dao-AILab/flash-attention.git
cd flash-attention/hopper
python setup.py install
```

#### pipeline

```python
from lmdeploy import PytorchEngineConfig, pipeline
from lmdeploy.messages import SpeculativeConfig


if __name__ == '__main__':

    model_path = 'meta-llama/Llama-3.1-8B-Instruct'
    spec_cfg = SpeculativeConfig(
        method='eagle3',
        num_speculative_tokens=3,
        model='yuhuili/EAGLE3-LLaMA3.1-Instruct-8B',
    )
    pipe = pipeline(model_path, backend_config=PytorchEngineConfig(max_batch_size=128), speculative_config=spec_cfg)
    response = pipe(['Hi, pls intro yourself', 'Shanghai is'])
    print(response)

```

#### serving

```shell
lmdeploy serve api_server \
meta-llama/Llama-3.1-8B-Instruct \
--backend pytorch \
--server-port 24545 \
--speculative-draft-model yuhuili/EAGLE3-LLaMA3.1-Instruct-8B \
--speculative-algorithm eagle3 \
--speculative-num-draft-tokens 3 \
--max-batch-size 128
```

### Deepseek MTP

#### Prepare

Install [FlashMLA](https://github.com/deepseek-ai/FlashMLA?tab=readme-ov-file#installation)

```shell
git clone https://github.com/deepseek-ai/FlashMLA.git flash-mla
cd flash-mla
git submodule update --init --recursive
pip install -v .
```

#### pipeline

```python
from lmdeploy import PytorchEngineConfig, pipeline
from lmdeploy.messages import SpeculativeConfig


if __name__ == '__main__':

    model_path = 'deepseek-ai/DeepSeek-V3'
    spec_cfg = SpeculativeConfig(
        method='deepseek_mtp',
        num_speculative_tokens=3,
    )
    pipe = pipeline(model_path,
                    backend_config=PytorchEngineConfig(tp=16, max_batch_size=128),
                    speculative_config=spec_cfg)
    response = pipe(['Hi, pls intro yourself', 'Shanghai is'])
    print(response)

```

#### serving

```shell
lmdeploy serve api_server \
deepseek-ai/DeepSeek-V3 \
--backend pytorch \
--server-port 24545 \
--tp 16 \
--speculative-algorithm deepseek_mtp \
--speculative-num-draft-tokens 3 \
--max-batch-size 128
```

### DFlash

DFlash supports DP/EP parallel inference.

For DFlash, the block size is the complete draft query/target verification
window. It includes one current target token, so a block size of 8 proposes
seven new draft tokens. The block size must not exceed the maximum declared by
the draft checkpoint.

#### pipeline

```python
from lmdeploy import PytorchEngineConfig, pipeline
from lmdeploy.messages import SpeculativeConfig

spec_cfg = SpeculativeConfig(
    method='dflash',
    model='z-lab/Qwen3.5-35B-A3B-DFlash',
    dflash_block_size=8,
)
pipe = pipeline(
    'Qwen/Qwen3.5-35B-A3B',
    backend_config=PytorchEngineConfig(tp=2),
    speculative_config=spec_cfg,
)
```

#### serving

```shell
lmdeploy serve api_server \
Qwen/Qwen3.5-35B-A3B \
--backend pytorch \
--tp 2 \
--speculative-algorithm dflash \
--speculative-draft-model z-lab/Qwen3.5-35B-A3B-DFlash \
--speculative-dflash-block-size 8
```

When a DFlash block size is provided, it overrides
`--speculative-num-draft-tokens` by setting the number of newly proposed
tokens to `block_size - 1`.

### DSpark

DSpark uses a parallel DFlash-style draft backbone followed by a lightweight
left-to-right Markov correction. By default, the proposal and verification
windows are fixed. Draft proposals are deterministic, while target
verification supports both greedy and non-greedy sampling through the common
rejection sampler. Qwen3.5 and GLM-5.3-Flash use separate DSpark draft checkpoints.
For GLM-5.3-Flash, set the target to `zai-org/GLM-5.3-Flash` and the draft to
`RedHatAI/GLM-5.3-Flash-speculator.dspark` with up to 8 speculative tokens.

```python
from lmdeploy import PytorchEngineConfig, pipeline
from lmdeploy.messages import SpeculativeConfig

def main():
    model = 'Qwen/Qwen3.5-35B-A3B'
    pipe = pipeline(
        model,
        backend_config=PytorchEngineConfig(tp=2),
        speculative_config=SpeculativeConfig(
            method='dspark',
            model='jinzex/Qwen3.5-35B-A3B-DSpark',
            num_speculative_tokens=3,
        ),
    )


if __name__ == '__main__':
    main()
```

```shell
lmdeploy serve api_server Qwen/Qwen3.5-35B-A3B \
  --backend pytorch \
  --tp 2 \
  --speculative-algorithm dspark \
  --speculative-draft-model jinzex/Qwen3.5-35B-A3B-DSpark \
  --speculative-num-draft-tokens 3
```

#### Dynamic DSpark for GLM-5.3-Flash

Use both flags below to let the engine choose the draft and verification
lengths without a batch-size schedule. The example leaves prefix caching
and Mooncake Store disabled.

```shell
lmdeploy serve api_server zai-org/GLM-5.3-Flash \
  --backend pytorch --tp 4 --dtype auto \
  --speculative-algorithm dspark \
  --speculative-draft-model RedHatAI/GLM-5.3-Flash-speculator.dspark \
  --speculative-num-draft-tokens 8 \
  --speculative-auto-k --enable-adaptive-verification
```

Auto K measures committed tokens per millisecond at similar batch sizes
and periodically probes other draft lengths. Eight is an upper bound.
With both options enabled, TP4 starts new requests with the full draft
window. A small prefill batch can then join a larger decode batch without
limiting the other requests to a short initial draft.
Adaptive verification uses the draft checkpoint's confidence head and
warmup timings to decide how many of the previous proposals to verify.
A zero-length verification still produces a target token. A zero-length
proposal still writes committed context to the draft cache.

For DSpark with DP=EP=1 you can optionally pass `--speculative-auto-k-profile '[[1,8],[32,5],[64,3]]'`.
Replace these illustrative `[batch, K]` pairs with results measured on the same model, hardware and workload.
The nearest point initializes each active decode bucket. The scheduler groups 64 valid observations into
16 blocks of four. It tests widths in descending order, trying the other verification mode at the current K.
Two consecutive challenger blocks must each beat the fourth-fastest baseline block and improve overall
committed tokens per row per millisecond by more than 3%. A trial lasts at most 16 dispatches in its bucket.
Each step can commit at most K+1 tokens per row. The scheduler ends a trial early if the remaining
steps could not win even with full acceptance and zero additional time.
After changing K or verification mode, the scheduler checks four fresh blocks. It restores the previous mode
if their median rate no longer beats the old average by more than 3%, or if 16 consecutive
dispatches return no usable timing. Repeated unsuccessful trials space the next probes
one to four baseline windows apart. When the baseline rate moves outside its previous
range, the scheduler resumes probing early.

Prefetched batches may contain completed requests. The scheduler counts only live rows,
including the first stop token, and keeps the timing only if the live rows still fall in
the original batch bucket.
Full verification skips per-row synchronization for uniform drafts and for mixed drafts when every
row covers the selected K. Shorter or unknown mixed prefixes still use adaptive verification. Omitting the profile retains online
exploration and per-step adaptive verification.

TP can run separate CUDA graphs for groups of requests with different
verification lengths. With attention TP=1 and DP=EP (e.g. DP8/EP8), the
workers aggregate expected token counts in the DP metadata exchange and
choose a common verification length and a common next draft length.
Idle ranks participate in the same collectives. Extra graph shapes cost
startup time and GPU memory. Keep warmup enabled. Dynamic mode excludes
P/D disaggregation, KV transfer, microbatch overlap, DCP and ReplaySSM.

#### DSpark caching

DSpark enables CUDA Graph by default and supports DP/EP parallel inference.
Qwen3.5 with a `Qwen3DSparkModel` draft also supports local prefix caching, including with DP/EP.

Local DSpark prefix caching reuses aligned prefill checkpoints only. Enable it with
`enable_prefix_caching=True` (or `--enable-prefix-caching`) and use
`prefix_cache_state_budget` to reserve additional checkpoint capacity.

DSpark supports Mooncake Store with EP > 1 when the target and draft KV-head
replication factors match. To reuse periodic decode checkpoints, set the same
`prefill_save_alignment` and nonzero `prefix_cache_decode_state_interval` on the
Store producer and consumer. A read-only consumer does not need local prefix caching.

GLM-5.3-Flash uses the separate `RedHatAI/GLM-5.3-Flash-speculator.dspark` draft (up to 8 proposals).
Local prefix caching reuses each attention TP rank's own aligned prefill checkpoints; it does not require TP=1.
Mooncake Store still requires matching target and draft KV-head replication factors. With this model pair,
attention TP4 and TP8 have different replication factors: use local prefix caching without Store.
Attention TP1, including DP/EP, supports both. Disable decode checkpoints when using local prefix caching or Mooncake Store with this target.

For this checkpoint, `PytorchEngineConfig(hf_overrides={"fp32_lm_head": True})` enables FP32 output
projection for both the target and the draft. The draft keeps its own checkpoint head; no additional
`SpeculativeConfig` option is needed. The draft backbone and the vanilla Markov head's W1 embedding keep their original
precision. Its W2 output projection and the resulting Markov bias use FP32.

Loading the native FP8 target alone leaves the published BF16 draft unchanged. With explicit online
`model_format="fp8"`, only the draft backbone's attention and MLP projections are quantized (35 matrices
across five layers); its auxiliary `fc` projection stays BF16. Already-quantized draft checkpoints use
their own weight and scale layout.

The GLM draft requires paged CUDA FA3 for its block-anchored causal sliding window: all rows of a proposal
block share one history cutoff, while each row can see only its causal prefix inside the block.
To reuse identical checkpoints across mount paths, set the same `model_name` and versioned `cache_prefix` in
the producer and consumer `kv_connector_extra_config`, for example `{"model_name":"glm53-flash","cache_prefix":"target-r1-dspark-r1"}`. This is the connector's `model_name`,
not the HTTP model name; its default is the basename of the resolved target path. Change the prefix when either
checkpoint changes. The target/draft configurations and cache layouts must also match.

### DFlash2 (PyTorch, experimental)

DFlash2 uses the same `method='dflash'` / `--speculative-algorithm dflash`
interface. Checkpoint architecture `DFlash2DraftModel` selects block-local
convolutions and a conditional candidate selector; `DFlashDraftModel` retains
the original implementation. Block size includes the anchor: 8 means 7 draft tokens.

Choose the matching target/draft pair; the two GLM-5.3 variants are not interchangeable:

| Target                  | DFlash2 draft                  | Parallelism                                 | Prefix reuse                                 |
| ----------------------- | ------------------------------ | ------------------------------------------- | -------------------------------------------- |
| `zai-org/GLM-5.3`       | `incoai/GLM-5.3-DFlash2`       | TP; no DP/EP                                | Not supported                                |
| `zai-org/GLM-5.3-Flash` | `incoai/GLM-5.3-Flash-DFlash2` | TP, DP2/EP4/TP2, DP4/EP4/TP1 or DP4/EP8/TP2 | Local and Mooncake Store prefill checkpoints |

#### Dynamic DFlash2 drafting and verification

**Standalone Adaptive Verification** keeps the draft block fixed. For an indexed
Flash target and its paired DFlash2 inference export with block size 8, use

```shell
lmdeploy serve api_server "$TARGET" \
  --backend pytorch --dtype auto --tp 4 --max-batch-size 128 \
  --speculative-algorithm dflash --speculative-draft-model "$DRAFT" \
  --speculative-num-draft-tokens 7 --enable-adaptive-verification
```

Auto K defaults to off. No calibration file is needed. Omit
`--enable-adaptive-verification` to verify the full draft. Standalone AV also
supports DP2/EP4/TP2, DP4/EP4/TP1 and DP4/EP8/TP2 with replica-local dense MLP TP.
The online estimator uses the maximum
probability of each conditional shortlist. Warmup measures draft and target
costs. Each replica budgets from prior predictions and distributes slots using
the latest predictions. A row can verify zero to seven candidates plus its
anchor. For example, prefixes of 7, 5 and 3 use 18 real queries in one target
forward. DP replicas can refill unused slots after graph capacity is synchronized.
The indexed KDA recurrence uses a rectangular workspace internally with state
writes disabled for unverified positions.

**Optional Auto K with Adaptive Verification**

TP deployments can use Auto K and Adaptive Verification together with DFlash2.
This example uses a `DFlash2DraftModel` inference directory with block size 8,
so each block can propose up to seven tokens. Use the paired inference config and
weights for your target. The indices in `dflash_config.target_layer_ids` are zero-based.

```shell
lmdeploy serve api_server "$TARGET" \
  --backend pytorch --dtype auto --tp 4 --max-batch-size 128 \
  --speculative-algorithm dflash --speculative-draft-model "$DRAFT" \
  --speculative-num-draft-tokens 7 \
  --speculative-auto-k --enable-adaptive-verification \
  --speculative-auto-k-profile '[[1,7],[32,7],[64,5],[128,3]]'
```

The example points set starting lengths and determine which draft shapes to warm up.
The scheduler chooses an initial length based on active decode rows and compares
measured committed tokens per row per millisecond. DFlash2 obtains candidates from
the shared target output head and scores each position conditional on its predecessor,
starting with the anchor. Adaptive verification can trim the proposal to a prefix and
retain the corresponding conditional distributions. That prefix can be shorter than
the smallest proposal length. Remove the last two lines of dynamic options to run
fixed K=7. Keep DCP=1.

For a compact FP8 Flash target and a BF16 DFlash2 draft on one eight-GPU node,
you can also use four replicas with attention TP2 and EP8. Set
`LMDEPLOY_DP_MASTER_ADDR=127.0.0.1` and `LMDEPLOY_DP_MASTER_PORT=9300`.
Replace `--tp 4 --max-batch-size 128` with
`--dp 4 --tp 2 --ep 8 --max-batch-size 32 --distributed-executor-backend ray`.
Use a router to distribute requests across the four API ports. The batch sizes
in a profile such as `[[1,7],[8,7],[16,5],[32,7]]` count local decode requests
per replica. Tune these initial lengths on the actual deployment.

With Auto K enabled, each attention group contributes one vote.
The busiest decoding replica chooses
the draft length and verification mode. Every replica uses the same verification
width, limited by the shortest valid prefix across active replicas. Short prompt
refills can share a forward step to reduce interruptions to decode graph replay.
This may increase first-token latency. Other DP layouts support fixed K only.

#### GLM-5.3

Use **zai-org/GLM-5.3** revision
`e0b07fd2751b42d5efa199cc02c2b271deadc516` and **incoai/GLM-5.3-DFlash2**
revision `425aa615ce320caac34400208b30808c8f14f76c`. Use pinned local snapshots.
The target has native block-128 FP8 weights with BF16 embeddings/head and dynamic
activation quantization; the draft remains BF16. Target format/HF overrides are
not propagated into the external draft. In particular, their RoPE theta values
remain 8,000,000 and 1,000,000 respectively.

```shell
lmdeploy serve api_server /path/to/pinned/GLM-5.3 \
  --backend pytorch --tp 8 --dtype bfloat16 \
  --speculative-algorithm dflash \
  --speculative-draft-model /path/to/pinned/GLM-5.3-DFlash2 \
  --speculative-dflash-block-size 8 \
  --session-len 8192 --max-batch-size 8 --max-prefill-token-num 1024 \
  --cache-max-entry-count 0.65
```

Eight H200-class GPUs are the initial full-model qualification topology, **not
an unconditional capacity or speed guarantee**. Check available memory and
qualify the chosen context/concurrency envelope. Draft non-causal sliding
attention requires FA3; GLM target attention remains MLA/DSA. Eager mode is
available via `--eager-mode`. Runtime block sizes 2 through the checkpoint's
maximum are accepted. Sampled verification uses the actual conditional draft
probabilities, including target mass outside the selector's top-K.

For this non-Flash pair, exclusions are DP/EP, prefix caching, Mooncake Store,
quantized KV/draft/head, PD,
grammar/custom or history-dependent logit processing, non-default repetition
penalty, `min_new_tokens`, level-2 sleep and live weight replacement. Level-1
sleep clears request state and uses pageable CPU offload for this pair to avoid
pinned-allocation rounding. Qualify the **container** host-memory limit, not only
host-wide free memory: the TP8 pair requires about 730 GiB of exact weight/buffer
storage across ranks, plus process and transient headroom. Level-1 sleep is not
a promise to release every GPU allocation. Temperature, top-p and target top-k
do not change checkpoint selector K.

The pinned GLM template always starts `<think>` and supports `reasoning_effort`
`low`, `high`, or `max` (default). It does **not** implement `enable_thinking=false`.
Do not label that ignored option a non-thinking accuracy run. No VLM or 1M-context
support claim follows from this text-model integration. Full-model correctness,
GSM8K accuracy/acceptance and acceleration require separate measured evidence.

#### GLM-5.3-Flash

Use **zai-org/GLM-5.3-Flash** revision
`3f1971b7b5f7a528c9c4ef6212c8785298a8c24a` with
**incoai/GLM-5.3-Flash-DFlash2** revision
`bf582e4eacc1810f76656d1811693ff6c6737d2a`. Keep the native FP8 target,
BF16 activations and BF16 draft. Flash accepts text and image inputs.
For example, serve the pinned pair with local prefix caching:

```shell
lmdeploy serve api_server /path/to/pinned/GLM-5.3-Flash \
  --backend pytorch --tp 4 --dtype bfloat16 \
  --speculative-algorithm dflash \
  --speculative-draft-model /path/to/pinned/GLM-5.3-Flash-DFlash2 \
  --speculative-dflash-block-size 4 \
  --enable-prefix-caching --prefix-cache-state-budget 8 \
  --prefill-save-alignment 1024 \
  --session-len 32768 --max-batch-size 8 --max-prefill-token-num 1024
```

Local prefix caching and `MooncakeStoreConnector` can be enabled independently
or together. Local reuse requires a positive `prefix_cache_state_budget`.
Keep `prefix_cache_decode_state_interval=0` and leave
`prefix_cache_decode_save_first=False`. For Store, set an explicit
`kv_connector_extra_config.cache_prefix` identifying both model revisions and
the weight generation; producers and consumers must use matching identities.
Store requires one KV-head replica (`kv_head_replica_num=1`).
The default path and Store require a `prefill_save_alignment` that is a multiple of 1024.
For local caching without Store, `--prefix-match-unit 128 --prefill-save-alignment 128`
allows supported steps on the 128-token grid. The match unit limits lookup
positions. A hit also requires an exact published state checkpoint and the
corresponding target and draft KV. The engine saves selected prefill checkpoints.
Compact Store automatically separates `store_routed_experts` ON/OFF namespaces.
Upgrading from publication-v1 starts with a cold remote cache; old objects are
not deleted or repaired, and producers and consumers should run the same protocol version.

For DP/EP, use DP2/EP4/TP2, DP4/EP4/TP1 or DP4/EP8/TP2 and keep dense MLP TP equal
to attention TP (`mlp_tp_size=2`, `1` or `2`, respectively). DCP must remain 1. PCG, prefill
microbatching, EPLB, ReplaySSM, quantized KV/draft/head, PD and live weight
replacement are not supported. The sampling-policy and level-2 sleep restrictions
above also apply to Flash; do not send a level-2 sleep request to this service.

## Guided Decoding with Speculative Decoding

Speculative decoding (MTP) can be combined with [structured output](./structed_output.md) so that the draft tokens proposed by the spec model also respect the grammar constraints (e.g. JSON schema, regex). This significantly improves the acceptance rate compared to running spec decoding without grammar masks.

:::{note}
This feature is supported for spec methods that inherit from `DeepseekMTP`, including `deepseek_mtp`, `qwen3_5_mtp`, and `eagle3`. Only the PyTorch backend is supported.
:::

### How it works

The grammar mask is applied at two stages:

1. **Draft model** — forked grammar matchers are used to mask each draft position serially. Each position's mask depends on the token accepted at the previous position, ensuring the draft model proposes grammatically valid tokens.
2. **Target model verification** — position-serial grammar masking is applied to the target model's logits. After rejection sampling, only the accepted tokens are fed back to the original (un-forked) grammar matchers, keeping them in sync for the next step.

When the draft model uses a different vocabulary from the target model (e.g. Eagle 3 with a compressed draft vocabulary), the target-vocab bitmask produced by xgrammar is translated to a draft-vocab bitmask via an efficient scatter-add kernel before being applied to the draft logits.

### pipeline

```python
from lmdeploy import PytorchEngineConfig, pipeline
from lmdeploy.messages import GenerationConfig, SpeculativeConfig

model_path = 'deepseek-ai/DeepSeek-V3'
spec_cfg = SpeculativeConfig(method='deepseek_mtp', num_speculative_tokens=3)
pipe = pipeline(
    model_path,
    backend_config=PytorchEngineConfig(tp=16, max_batch_size=128),
    speculative_config=spec_cfg,
)

schema = {
    'type': 'object',
    'properties': {
        'name': {'type': 'string'},
        'age': {'type': 'integer'},
    },
    'required': ['name', 'age'],
}
gen_config = GenerationConfig(
    response_format=dict(type='json_schema', json_schema=dict(name='person', schema=schema)),
    max_new_tokens=256,
)

if __name__ == '__main__':

  response = pipe(['Introduce yourself as JSON.'], gen_config=gen_config)
  print(response)
```

### api_server

```shell
lmdeploy serve api_server \
deepseek-ai/DeepSeek-V3 \
--backend pytorch \
--server-port 24545 \
--tp 16 \
--speculative-algorithm deepseek_mtp \
--speculative-num-draft-tokens 3 \
--max-batch-size 128
```

The client can then use `response_format` as described in the [structured output](./structed_output.md) documentation:

```python
from openai import OpenAI

schema = {
    'type': 'object',
    'properties': {
        'name': {'type': 'string'},
        'age': {'type': 'integer'},
    },
    'required': ['name', 'age'],
}
response_format = dict(type='json_schema', json_schema=dict(name='person', schema=schema))

if __name__ == '__main__':

  client = OpenAI(api_key='YOUR_API_KEY', base_url='http://0.0.0.0:24545/v1')
  model_name = client.models.list().data[0].id
  response = client.chat.completions.create(
      model=model_name,
      messages=[{'role': 'user', 'content': 'Introduce yourself as JSON.'}],
      response_format=response_format,
  )
  print(response)
```
