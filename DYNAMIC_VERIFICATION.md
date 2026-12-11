# MTP 和 DSpark 动态投机解码

LMDeploy PyTorch Engine 可在每次 forward 前根据该批请求数选择投机长度 K。
低并发可以多生成候选，高并发可以缩短 draft 和 target 的计算。不同模型、量化方式和
并行配置的最优 K 需要分别测量。

## Dynamic SD 和 Adaptive Verification

| 想控制的工作       | 配置                                             | 运行时行为                                                  |
| ------------------ | ------------------------------------------------ | ----------------------------------------------------------- |
| 按批量控制 draft   | `num_speculative_tokens_per_batch_size`          | 根据本轮请求数选择下一轮的草稿数                            |
| 按请求控制 target  | `enable_adaptive_verification=True`              | 每条请求独立选择本轮验证前缀，draft 默认生成到上限          |
| 同时控制两侧       | 同时设置以上两项                                 | target 在已有候选内选择前缀，draft 根据当前批量生成新的候选 |
| 两侧都自动且免填表 | `auto_k=True, enable_adaptive_verification=True` | 根据实测吞吐学习批级草稿长度，按请求选择验证长度            |

例如，开启 Qwen3.5 MTP、前缀缓存和两项自动策略：

```python
from lmdeploy import PytorchEngineConfig, pipeline
from lmdeploy.messages import SpeculativeConfig

pipe = pipeline(
    '/models/qwen3.5',
    backend_config=PytorchEngineConfig(enable_prefix_caching=True, prefix_cache_state_budget=2),
    speculative_config=SpeculativeConfig(
        method='qwen3_5_mtp', num_speculative_tokens=3, auto_k=True, enable_adaptive_verification=True,
    ),
)
```

需要复现指定的并发策略时，使用与 vLLM 同名的范围表。以下只演示参数语义：

```bash
lmdeploy serve api_server /models/target --backend pytorch --language-model-only \
  --speculative-algorithm dspark --speculative-draft-model /models/dspark \
  --speculative-num-draft-tokens 3 \
  --num-speculative-tokens-per-batch-size '[[1,4,3],[8,16,1],[17,64,0]]' \
  --enable-adaptive-verification
```

范围按起点排序，首段从 1 开始。空档及末段以后沿用前一段的 K，超过上限时截到上限。
例如表中 5～7 个请求仍生成 3 个草稿。如果上一轮已生成 3 个，随后批量增至 17，
Dynamic SD 单独开启时仍可验证在手的 3 个候选，同时下一轮生成 0 个。
联用 Adaptive Verification 时，本轮可按请求选择验证其中 0～3 个。

### 候选选择和执行

- DSpark 优先使用 checkpoint 声明并加载的置信度头。无置信度头的 DSpark 和
  MTP 使用候选在 draft logits 中的对数胜算，在线拟合共享斜率和逐位置截距。
  只用已接受的前缀及首个实际拒绝位置学习，未验证后缀不提供标签。
- 把每个请求的逐位置接受概率连乘，按前缀存活概率分配预算。在可能的预算中，
  选择预计提交 token 数除以实测代价最大的一个。K=0 的请求仍执行一个 target token。
  目标采样、拒绝恢复、停止条件及 logprobs 继续使用现有实现。
- 启动时以 CUDA event 测量模型的 target、draft 及相关投影或上下文写入。
  同批请求按实际验证长度分组，使用现有等长图执行。代价模型累加各组开销，
  TP leader 决定长度并广播。合批和重排保留每行的候选、置信度和 compact 状态。
- vLLM 在一个可变长度的紧凑批次中验证，LMDeploy 可能执行多个图，并在主机上计算预算。
  LMDeploy 调度器仍按上限预留空间。预热采用短上下文，各种上下文长度的实际延迟、
  组间 launch 和同步开销需要 GPU 工作负载测量。

参见 [vLLM Dynamic SD](https://docs.vllm.ai/en/latest/features/speculative_decoding/dynamic_speculative_decoding/)
和 [vLLM Adaptive Verification](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/)。

## 单独使用免填表的批级自动 K

`auto_k=True` 同时控制 MTP 或 DSpark 的生成和验证。服务端按当前 forward 的请求数
分别学习 K，使用已提交的 token 数与 target、采样、draft 在 GPU 流上的耗时估算吞吐。
以下示例开启 Qwen3.5 MTP 和本地前缀缓存。

```python
from lmdeploy import PytorchEngineConfig, pipeline
from lmdeploy.messages import SpeculativeConfig

pipe = pipeline(
    '/models/qwen3.5',
    backend_config=PytorchEngineConfig(enable_prefix_caching=True, prefix_cache_state_budget=2),
    speculative_config=SpeculativeConfig(method='qwen3_5_mtp', num_speculative_tokens=3, auto_k=True),
)
```

DSpark 的服务入口使用同一开关。target 与 draft 须满足下文的缓存条件。

```bash
lmdeploy serve api_server /models/target --backend pytorch --language-model-only \
  --enable-prefix-caching --prefix-cache-state-budget 2 \
  --speculative-algorithm dspark --speculative-draft-model /models/dspark \
  --speculative-num-draft-tokens 3 --speculative-auto-k
```

- 每个 batch size 从 K=0 开始，依次尝试 1、2、4 等二次幂以及配置上限。
  上限为 3 时尝试 0、1、2、3。每个 K 先收集两次有效观测，再按平滑吞吐选 K，
  并周期性复测其他 K。短请求或很少重复的 batch size 可能在探索结束前就已完成。
- 所有 TP rank 收到调度器发出的同一个 K。Prefill 可以产出草稿，只有在手草稿宽度
  与本轮 K 相同的 decode 步才计时。拒绝的候选和停止位置后的 token 不计入收益。
  计时随现有输出一起回传。
- 启用逐请求验证时，自动 K 只调节下一轮的草稿预算，按该预算归集实际提交数与延迟。
  指定范围表与自动草稿策略互斥。省略动态选项仍使用固定 K。

## 兼容的批级双列表配置

下例对 1～4 个请求生成并验证最多 3 个候选，对 5～8 个请求使用 2 个，9 个及以上使用 0 个。
末档的 K 覆盖所有更大的 batch。这里的阈值仅作为语法示例。

```python
from lmdeploy.messages import SpeculativeConfig

speculative_config = SpeculativeConfig(
    method='qwen3_5_mtp',
    num_speculative_tokens=3,
    draft_batch_sizes=[(4, 3), (8, 2), (16, 0)],
)
```

把该对象传给 `pipeline(..., speculative_config=speculative_config)`。
内置 MTP 使用 target 自带的 draft 权重；可选方法还有 `deepseek_mtp` 和 `hy3_mtp`。
DSpark 需要与 target 匹配的外置 checkpoint。例如：

```bash
lmdeploy serve api_server /models/target --backend pytorch --language-model-only \
  --speculative-algorithm dspark --speculative-draft-model /models/dspark \
  --speculative-num-draft-tokens 3 \
  --speculative-draft-batch-sizes '[[4,3],[8,2],[16,0]]'
```

| 配置                            | draft    | target 验证 |
| ------------------------------- | -------- | ----------- |
| 只设 `num_speculative_tokens`   | 固定 K   | 固定 K      |
| 加 `auto_k=True`                | 自动选择 | 共用自动 K  |
| 只加 `verification_batch_sizes` | 固定 K   | 查验证表    |
| 只加 `draft_batch_sizes`        | 查生成表 | 查同一张表  |
| 两张表都加                      | 查生成表 | 查验证表    |

两张表均使用递增的正整数 batch 上界，K 为 `0..num_speculative_tokens` 的整数。
两表并用时，可用 `--speculative-verification-batch-sizes` 单独指定验证预算。
跨轮可用的候选数构成验证上限。

## 跨轮执行

- **MTP** 按预算执行自回归预测。K=0 时仍将已提交的 target 上下文写入 MTP KV，
  跳过候选采样及后续 draft 调用。并发回落后可以直接恢复预测。
- **DSpark** 始终物化 target 上下文 KV。K>0 时，anchor 参与预测的 checkpoint 执行
  K 行查询，独立 anchor 的 checkpoint 执行 K+1 行；两类都执行 K 次 Markov 预测。
  K=0 跳过整次查询。非因果草稿的候选可随查询块长度改变，target 逐位决定接受与替换。
- **旧版双列表验证** 每轮取当前验证预算与在手候选数的较小值。若两个批次带着不同长度的草稿合并，
  首轮只能验证所有行都有的前缀。本轮结束后，两者使用同一批次的新 draft 预算。
  K=0 仅评估 anchor，使用目标模型原有的 logits 处理与采样路径产生一个 token。
- **状态和统计** 调度器和紧凑 SSM 状态按最大窗口预留。验证端只读取真实候选，
  按已提交 token 数推进长度、随机偏移和 SSM 状态。接受率分母统计实际送验的候选。
  target、MTP 首次前向和 DSpark 查询分别按各自运行宽度预热 CUDA Graph。

## 适用范围与验证

动态配置面向 CUDA 的文本生成。支持单卡和普通 TP 配置，要求 DP=EP=DCP=1，
并关闭 ReplaySSM、microbatch、routed-expert 输出及外部 KV 传输。
这里的策略按同一批内统一 K 执行。所用模型仍需满足对应 MTP 或 DSpark 的原有支持条件。

可设置 `PytorchEngineConfig(enable_prefix_caching=True)` 与动态 K 配合。
动态预算沿用模型原有的本地 prefix cache 能力，不扩大模型的缓存支持范围。
MTP 保留 next-token 缓存身份检查；DSpark 的本地缓存仍要求受支持的 compact
Qwen3.5/GLM-5.3 target 与无独立状态的 Qwen3DSparkModel draft，并使用对齐的
prefill checkpoint。混合模型必须同时恢复 KV 和对应的 SSM 状态，不能只复用 KV。
具体模型、滑动窗口和 checkpoint 选项仍由原有校验决定。

Prefix cache 复用完全相同前缀的 KV，主要减少重复 prefill 和 TTFT；动态 K 调节
decode 的计算量，两者可以配合。测量时固定缓存开关，并分别记录冷缓存、热缓存、
缓存命中 token 数和公共前缀长度；不能把缓存预热差异计为动态 K 的收益。

CPU 回归入口如下。覆盖策略、真实张量形状、K=0 恢复、跨批候选、拒绝采样、状态推进、
两种 anchor 布局、缓存命中后的变宽解码，以及两进程 Gloo 的 TP 主从张量广播。
缓存测试检查调度与 token/位置元数据，不验证 GPU 状态恢复的数值正确性。
Gloo 测试只验证广播协议。

```bash
python -m pytest -q tests/pytorch/spec_decode
```

H200 上的模型准确率、NCCL 通信、CUDA Graph 回放和性能仍待实测。标定时应在相同权重、
提示词、采样配置和并发下对比无投机、固定 K 和动态 K 的输出、接受率、吞吐与 TPOT。

参考 [vLLM 的批级动态投机解码](https://github.com/vllm-project/vllm/blob/main/docs/features/speculative_decoding/dynamic_speculative_decoding.md)
和 [AR proposer 动态步数](https://github.com/vllm-project/vllm/pull/57053)。
