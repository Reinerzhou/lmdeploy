# Speculative Decoding

投机解码是一种优化技术，它通过引入轻量级草稿模型来预测多个后续token，再由主模型在前向推理过程中验证并选择匹配度最高的长token序列。与标准的自回归解码相比，这种方法可使系统一次性生成多个token。

:::{note}
请注意，这是lmdeploy中的实验性功能。
:::

在 PyTorch CUDA 后端，`GenerationConfig.random_seed`（或 OpenAI API 的 `seed`）控制 draft 接受判定、拒绝后的重采样和 bonus token 采样。随机数由每个请求的 seed 和 token 位置确定，不受其他请求影响。logits 和 draft tokens 相同时，同 seed 可复现采样结果；batch、硬件或模型计算变化仍可能改变输出。开启投机解码不保证与相同 seed 的普通自回归解码逐 token 一致。

如需对输入打分（`logprob_start_len >= 0`），请关闭投机解码。

## 示例

请参考如下使用示例。

### Eagle 3

#### 安装依赖

安装 [flash-atten3 ](https://github.com/Dao-AILab/flash-attention?tab=readme-ov-file#flashattention-3-beta-release)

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

#### 安装依赖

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

DFlash 支持 DP/EP 并行推理。

对于 DFlash，block size 表示完整的草稿查询/目标验证窗口，其中包含一个当前
目标 token。因此 block size 为 8 时会提出 7 个新的草稿 token。运行时 block
size 不能超过草稿模型 checkpoint 中声明的最大值。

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

设置 DFlash block size 后，它会覆盖 `--speculative-num-draft-tokens`，
并将新提出的 token 数设置为 `block_size - 1`。

### DSpark

DSpark 使用 DFlash 风格的并行草稿骨干网络，并通过轻量的从左到右 Markov
校正引入块内依赖。默认使用固定的草稿和验证窗口。草稿 token 采用确定性
生成，目标验证则通过通用拒绝采样器同时支持贪心和非贪心采样。Qwen3.5 使用独立的
DSpark 草稿 checkpoint。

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

#### GLM-5.3-Flash 动态投机解码

同时开启以下两个选项，无需配置 batch 与 K 的映射表。示例保持本地前缀缓存和
Mooncake Store 关闭。

```shell
lmdeploy serve api_server zai-org/GLM-5.3-Flash \
  --backend pytorch --tp 4 --dtype auto \
  --speculative-algorithm dspark \
  --speculative-draft-model RedHatAI/GLM-5.3-Flash-speculator.dspark \
  --speculative-num-draft-tokens 8 \
  --speculative-auto-k --enable-adaptive-verification
```

Auto K 根据相近批量下每毫秒提交的 token 数选择下一轮草稿长度，并定期探索
其他长度。8 是草稿上限。两个选项同时开启时，TP4 为新请求生成完整的首轮草稿，
避免小批量预填充限制合批后其他请求的验证长度。
Adaptive Verification 利用草稿模型的置信度头和预热耗时，
选择本轮要验证的候选前缀。验证长度为 0 时仍生成一个目标 token，草稿长度为 0 时
仍将已提交的上下文写入草稿缓存。

在 DP=EP=1 的 DSpark 服务上，可额外传入 `--speculative-auto-k-profile '[[1,8],[32,5],[64,3]]'`。
示例中的 `[批量, K]` 仅表示格式。请使用同一模型、硬件和请求设置下各并发的实测结果。
调度器按活跃解码批量选择最近的初值。每 64 个有效样本分成 16 组，
用每行每毫秒提交量评估当前策略。按 K 从大到小轮流试探，遇到当前 K 时试另一种
验证方式。候选必须连续两组都比原策略总体速率高出 3% 以上，且超过原策略中
第四快的一组才切换。每组 4 个有效样本，试探在该批量组内最多调度 16 次。
每步每行最多提交 K+1 个 token。如果剩余步即使耗时为零且全部接受也无法胜出，
调度器就提前结束本次试探。
切换 K 或验证方式后，再看 4 组新样本。如果这 4 组的速率中位数没有比切换前的平均速率
高出 3% 以上，或连续 16 次调度没有有效计时，就恢复原策略。试探连续失败时，
后续试探间隔从 1 个基准窗口逐步增加到 4 个。基准速率超出原有波动范围时，
调度器会提前恢复试探。

如果预取的批次中有已结束的请求，只统计仍在生成的行，计入本轮的首个停止 token。
剩余行数仍属于原来的批量组时才保留计时。
整窗模式下，等长草稿或每行均能覆盖当前 K 的混合草稿可省去按行选择长度的同步。
混合草稿存在短行或最短有效长度未知时，仍走自适应验证。
每行都能覆盖所选 K、整窗验证和新草稿长度都等于 K 时，合批也能贡献有效计时。
基准阶段连续 16 次调度没有匹配反馈时，补一次最长草稿以恢复公共前缀。
预填充不消耗解码试探次数。
未传入该参数时仍使用原有的在线探索和逐轮自适应验证。

TP 模式可以按请求的验证长度分组执行 CUDA Graph。注意力 TP=1 且 DP=EP
（例如 DP8/EP8）时，各 rank 通过已有的 DP 元数据通信汇总预期提交量，统一
本轮验证长度和下一轮草稿长度。空闲 rank 也参与通信。更多图形状会增加启动时间
和显存占用。请保留预热，动态模式暂不支持 P/D 分离、KV 传输、微批重叠、
DCP 和 ReplaySSM。

#### DSpark 缓存

DSpark 默认启用 CUDA Graph，支持 DP/EP 并行推理。
Qwen3.5 搭配 `Qwen3DSparkModel` 草稿模型时，还支持本地前缀缓存，
可与 DP/EP 组合使用。

DSpark 的本地前缀缓存仅复用对齐的 prefill checkpoint。设置
`enable_prefix_caching=True`（或 `--enable-prefix-caching`）可启用，并通过
`prefix_cache_state_budget` 预留额外的 checkpoint 容量。

DSpark 支持在 EP > 1 时使用 Mooncake Store，要求主模型与草稿模型的 KV head
复制倍数一致。要复用周期性 decode checkpoint，请在 Store 的生产端和消费端设置
相同的 `prefill_save_alignment` 和非零的 `prefix_cache_decode_state_interval`。
只读消费端无需启用本地前缀缓存。

GLM-5.3-Flash 使用独立草稿模型 `RedHatAI/GLM-5.3-Flash-speculator.dspark`（每轮最多 8 个提议）。
本地前缀缓存由每个 attention TP rank 复用自己的对齐 prefill checkpoint，不要求 TP=1。
Mooncake Store 仍要求主模型与草稿模型的 KV head 复制倍数相同。这组模型在 attention TP4、TP8 下复制倍数不同，请只开本地缓存，不开 Store。
attention TP1（含 DP/EP）可同时开启两者。该模型启用本地前缀缓存或 Mooncake Store 时，请关闭 decode checkpoint。

对于该 checkpoint，`PytorchEngineConfig(hf_overrides={"fp32_lm_head": True})` 同时启用主模型和草稿模型的 FP32 输出投影。
草稿仍使用自身 checkpoint 的输出头，无需为 `SpeculativeConfig` 额外设置精度；草稿主干和 vanilla Markov head 的 W1 嵌入保持原精度，W2 输出投影及其产生的 Markov 偏置使用 FP32。

仅加载原生 FP8 主模型时，发布的 BF16 草稿保持 BF16。显式设置 `model_format="fp8"` 在线量化时，
草稿仅量化五层 attention 和 MLP 的 35 个投影矩阵，辅助投影 `fc` 保持 BF16。
加载已量化的草稿 checkpoint 时，仍使用 checkpoint 自己的权重与 scale 布局。

GLM 草稿的因果滑窗当前需要 CUDA paged FA3：同一提议块的各行共享历史左界，各行只能看到块内的因果前缀。
跨挂载路径复用相同 checkpoint 时，在生产端和消费端的 `kv_connector_extra_config` 中设置相同的两项，
例如 `{"model_name":"glm53-flash","cache_prefix":"target-r1-dspark-r1"}`。这里的 `model_name` 是 connector 的名称，
不是 HTTP 模型名；默认取目标模型真实路径的最后一级目录名。任一权重变更时都要更换 prefix，目标和草稿模型的配置及缓存布局也必须匹配。

## 投机解码与结构化输出

投机解码（MTP）可以与[结构化输出](./structed_output.md)结合使用，使草稿模型提出的 token 也遵循语法约束（如 JSON Schema、正则表达式），从而显著提高接受率。

:::{note}
该功能支持继承自 `DeepseekMTP` 的投机方法，包括 `deepseek_mtp`、`qwen3_5_mtp` 和 `eagle3`。仅支持 PyTorch 后端。
:::

### 工作原理

语法掩码在两个阶段分别施加：

1. **草稿模型** — 使用 fork 出的语法匹配器，逐位置串行施加掩码。每个位置的掩码依赖于前一位置接受的 token，确保草稿模型提出符合语法的 token。
2. **主模型验证** — 对主模型的 logits 进行逐位置串行的语法掩码处理。拒绝采样后，仅将接受的 token 反馈给原始（未 fork 的）语法匹配器，使其为下一步保持正确的状态。

当草稿模型使用与主模型不同的词表时（例如 Eagle 3 使用压缩的草稿词表），xgrammar 生成的目标词表位掩码会通过高效的 scatter-add 内核转换为草稿词表位掩码，然后再应用于草稿 logits。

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

  response = pipe(['请用 JSON 格式做自我介绍。'], gen_config=gen_config)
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

客户端可以按照[结构化输出](./structed_output.md)文档中的方式使用 `response_format`：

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
      messages=[{'role': 'user', 'content': '请用 JSON 格式做自我介绍。'}],
      response_format=response_format,
  )
  print(response)
```

### DFlash2（PyTorch，实验性）

公开接口仍为 `method='dflash'` / `--speculative-algorithm dflash`。
`DFlash2DraftModel` checkpoint 启用块内动态卷积和条件候选选择器；
`DFlashDraftModel` 保持原实现。block size 包含 anchor，8 表示 7 个 draft token。

请选择对应的 target/draft 配对；两个 GLM-5.3 版本不能混用：

| Target                  | DFlash2 draft                  | 并行方式                                    | Prefix 复用                              |
| ----------------------- | ------------------------------ | ------------------------------------------- | ---------------------------------------- |
| `zai-org/GLM-5.3`       | `incoai/GLM-5.3-DFlash2`       | TP；不支持 DP/EP                            | 不支持                                   |
| `zai-org/GLM-5.3-Flash` | `incoai/GLM-5.3-Flash-DFlash2` | TP、DP2/EP4/TP2、DP4/EP4/TP1 或 DP4/EP8/TP2 | 本地及 Mooncake Store prefill checkpoint |

#### DFlash2 动态草稿与验证

**仅开启自适应验证**时，草稿块保持固定。使用支持 compact 状态的 Flash
主模型和匹配的 DFlash2 推理目录，块大小为 8 时每轮生成 7 个候选。

```shell
lmdeploy serve api_server "$TARGET" \
  --backend pytorch --dtype auto --tp 4 --max-batch-size 128 \
  --speculative-algorithm dflash --speculative-draft-model "$DRAFT" \
  --speculative-num-draft-tokens 7 --enable-adaptive-verification
```

Auto K 默认关闭，此路径无需校准表。移除 `--enable-adaptive-verification`
即可固定验证全部候选。仅 AV 也支持 DP2/EP4/TP2、DP4/EP4/TP1 和
DP4/EP8/TP2，dense MLP TP 限于各注意力副本内。
选择器在每个已知前缀下计算候选分布的最大概率，在线估计各位置的条件接受率。
预热时测量草稿和目标模型成本。副本根据历史预测确定预算，再用本轮预测在
请求之间分配验证位置。每行验证 0 至 7 个候选，另加一个锚点。
同轮验证 7、5、3 个候选时，目标模型一次前向处理 18 个有效位置。
图回放允许补齐。DP 同步图容量后，各副本可用剩余位置补充候选。
现有 KDA 递归调用内部保留矩形缓冲，未验证位置的状态写入已禁用。

**可选的 Auto K 联合模式**

在 TP 服务上，DFlash2 支持同时使用 Auto K 和 Adaptive Verification。
例如，下面的草稿推理目录采用 `DFlash2DraftModel`，块大小为 8，
每次最多提议 7 个 token。目录中的 `dflash_config.target_layer_ids`
使用从 0 开始的主模型层号。使用和主模型配套的推理配置与权重。

```shell
lmdeploy serve api_server "$TARGET" \
  --backend pytorch --dtype auto --tp 4 --max-batch-size 128 \
  --speculative-algorithm dflash --speculative-draft-model "$DRAFT" \
  --speculative-num-draft-tokens 7 \
  --speculative-auto-k --enable-adaptive-verification \
  --speculative-auto-k-profile '[[1,7],[32,7],[64,5],[128,3]]'
```

示例中的点只决定初始长度和要预热的草稿长度。调度器按活跃解码行数选择起点，
使用实测的每行单位时间提交量比较不同长度。DFlash2 用主模型输出头生成候选，
再根据锚点和前一个 token 计算条件概率。自适应验证可以只验证草稿的前缀，
并保留该前缀对应的条件分布。验证长度可以小于最短的草稿候选长度。
将最后两行动态选项一起移除即可使用固定 K=7。DCP 保持为 1。

使用 compact 状态的 FP8 Flash 主模型和 BF16 DFlash2 草稿时，
也可在单机 8 卡上运行 DP4、注意力 TP2 和 EP8。
设置 `LMDEPLOY_DP_MASTER_ADDR=127.0.0.1` 和 `LMDEPLOY_DP_MASTER_PORT=9300`。
把上例的 `--tp 4 --max-batch-size 128` 改为
`--dp 4 --tp 2 --ep 8 --max-batch-size 32 --distributed-executor-backend ray`，
通过路由器将请求分发到 4 个服务端口。配置示例 `[[1,7],[8,7],[16,5],[32,7]]`
中的批量指单个副本的活跃解码行数，初始长度应按实际部署校准。

显式启用 Auto K 时，每个注意力组只提供一份反馈。
解码行数最多的副本决定草稿长度和验证模式。
各副本采用同一验证长度，上限为所有活跃副本中最短的有效前缀。
短请求可在相同轮次进入预填充，减少对解码图回放的打断，但可能增加首包延迟。
其余已支持的 DP 布局仅支持固定 K。

#### GLM-5.3

使用 `zai-org/GLM-5.3`（revision
`e0b07fd2751b42d5efa199cc02c2b271deadc516`）与 `incoai/GLM-5.3-DFlash2`
（revision `425aa615ce320caac34400208b30808c8f14f76c`），请使用固定的本地 snapshot。
Target 为原生 block-128 FP8，动态 activation 量化，embedding/head 为 BF16；draft 为 BF16。
Target 的 model format / HF overrides 不会污染外部 draft；两者 RoPE theta 分别为
8,000,000 和 1,000,000。

```shell
lmdeploy serve api_server /path/to/pinned/GLM-5.3 \
  --backend pytorch --tp 8 --dtype bfloat16 \
  --speculative-algorithm dflash \
  --speculative-draft-model /path/to/pinned/GLM-5.3-DFlash2 \
  --speculative-dflash-block-size 8 \
  --session-len 8192 --max-batch-size 8 --max-prefill-token-num 1024 \
  --cache-max-entry-count 0.65
```

8 张 H200 是初始全模型验证拓扑，并非无条件的容量/加速保证。需测量可用显存和实际
context/concurrency 上限。Draft 的非因果滑窗 attention 要求 FA3，target 仍为 MLA/DSA。
`--eager-mode` 可关闭图执行。允许 runtime block 从 2 到 checkpoint 最大值。
采样验证使用实际条件 proposal q，而非把采样 draft 当作贪心 point mass。

此非 Flash 配对不支持 DP/EP、prefix caching、Mooncake Store、KV/draft/head 量化、PD、
grammar、自定义/依赖历史的
logit processor、非默认 repetition penalty、`min_new_tokens`、level-2 sleep 和在线换权重。
Level-1 sleep 清理请求状态，本配对使用 pageable CPU offload，避免 pinned 分配取整带来的
内存膨胀。必须核算**容器** host-memory 上限，而非仅查看整机空闲内存：TP8 全部 rank
的权重/buffer 精确大小合计约 730 GiB，此外还需进程与临时内存余量。
Level-1 sleep 不保证释放每一项 GPU 分配。
Temperature/top-p/target top-k 不会改变 checkpoint 的 selector K。

固定 GLM 模板总以 `<think>` 开始，支持 `reasoning_effort=low/high/max`（默认 max），
不支持 `enable_thinking=false`；不能把被忽略的参数称为非思考模式验证。
本特性不承诺 VLM 或 1M context；全模型正确性、GSM8K 准确率/接受率与性能须分别实测。

#### GLM-5.3-Flash

使用 `zai-org/GLM-5.3-Flash`（revision
`3f1971b7b5f7a528c9c4ef6212c8785298a8c24a`）与
`incoai/GLM-5.3-Flash-DFlash2`（revision
`bf582e4eacc1810f76656d1811693ff6c6737d2a`）。保持原生 FP8 target、
BF16 activation 和 BF16 draft。Flash 可接收文本和图片输入。
以下示例启用本地 prefix caching：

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

本地 prefix caching 与 `MooncakeStoreConnector` 可以独立或同时启用。
本地复用需要正数的 `prefix_cache_state_budget`。当前只支持 prefill checkpoint，保持
`prefix_cache_decode_state_interval=0`、`prefix_cache_decode_save_first=False`。
使用 Store 时，显式设置 `kv_connector_extra_config.cache_prefix`，标识 target/draft
revision 与权重代次，producer 和 consumer 的身份配置必须一致。
Store 要求 `kv_head_replica_num=1`。
默认路径和 Store 要求 `prefill_save_alignment` 为 1024 的整数倍。
只用本地缓存时，可以传 `--prefix-match-unit 128 --prefill-save-alignment 128`。
匹配只查询 128-token 网格上的位置，实际命中还需要对应位置已发布的状态
检查点以及匹配的 target 和 draft KV。引擎只保存选中的 prefill 检查点。
Compact Store 会自动隔离 `store_routed_experts` ON/OFF 的命名空间。
从 publication-v1 升级后，远端缓存从冷态重新建立；旧对象不会被删除或修复，
producer 和 consumer 应使用相同协议版本。

DP/EP 使用 DP2/EP4/TP2、DP4/EP4/TP1 或 DP4/EP8/TP2，dense MLP TP 必须等于 attention TP
（`mlp_tp_size` 分别为 2、1 或 2）。DCP 保持为 1。不支持 PCG、prefill microbatch、
EPLB、ReplaySSM、KV/draft/head 量化、PD 和在线换权重。
上文的采样策略及 level-2 sleep 限制也适用于 Flash；不要向该服务发送 level-2 sleep 请求。
