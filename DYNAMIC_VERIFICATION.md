# DSpark 批级动态验证长度

基于 2026-12-08 的 `InternLM/lmdeploy/main`：`d51a673ca7dc325fd522b795e0673173f1e1a47b`。

这是默认关闭的单 GPU 实验实现。当前环境仅有 CPU；CUDA 图回放、模型精度和性能收益需要在 H200 上验收。

新增 `SpeculativeConfig.verification_batch_sizes`，按**本轮实际活跃 batch 数**选择统一的验证 K。
例如 `[(4, 3), (8, 2), (16, 1)]` 表示 batch≤4 验证 3 个草稿，5～8 验证 2 个，9 及以上验证 1 个。
边界必须递增，K 必须在 `[1, num_speculative_tokens]` 内。末档覆盖更大的 batch；阈值只是配置示例，尚未经过性能标定。

执行链路：

1. DSpark 仍生成固定 Kmax 个候选，调度预分配、持久输入和 SSM bank 容量保持 Kmax。
2. 目标 forward 前，裁剪每行输入到 `1 + Kverify`，同步更新位置、长度和 SSM 输出 ID 表；不修改全局 K。
3. rejection sampling、采样参数展开和 grammar matcher 使用实际验证宽度。没有验证的草稿后缀不计入拒绝数。
4. 使用 `实际输入长度 − 本轮拒绝数` 推进 KV 历史、随机偏移和 SSM 当前状态；下一轮恢复完整候选窗口。
5. 复用主线包含 `query_len` 的图 key，启动时预热配置内所有验证长度与已有 batch / state variant 的组合。

首版支持单 GPU CUDA DSpark、批内统一 K、正常文本生成；默认关闭。
明确拒绝 TP/DP/EP 多卡、prefix cache、ReplaySSM、microbatch、routed-expert 输出和外部 KV 传输。
这里实现的是批级动态验证，不包含 confidence head、逐请求 AV 或可变长度的草稿生成。

主要代码：

- [verification.py](lmdeploy/pytorch/spec_decode/verification.py)：策略与执行输入裁剪。
- [agent.py](lmdeploy/pytorch/engine/model_agent/agent.py)：forward 接入、多宽度预热。
- [spec_agent.py](lmdeploy/pytorch/spec_decode/spec_agent.py)：采样及 grammar 长度。
- [model_inputs.py](lmdeploy/pytorch/model_inputs.py)、[step_inputs.py](lmdeploy/pytorch/strategies/ar_spec/step_inputs.py)：状态推进与候选窗口恢复。

## 使用方式

Python 配置：

```python
from lmdeploy import GenerationConfig, PytorchEngineConfig, pipeline
from lmdeploy.messages import SpeculativeConfig

engine = PytorchEngineConfig(tp=1, dp=1, ep=1, max_batch_size=16,
                              max_prefill_token_num=2048, language_model_only=True)
spec = SpeculativeConfig(method='dspark', model='/models/dspark', num_speculative_tokens=3,
                         verification_batch_sizes=[(4, 3), (8, 2), (16, 1)])
pipe = pipeline('/models/target', backend_config=engine, speculative_config=spec)
print(pipe(['请介绍 KV cache。'], gen_config=GenerationConfig(do_sample=False, max_new_tokens=128)))
pipe.close()
```

服务端参数：

```bash
lmdeploy serve api_server /models/target --backend pytorch \
  --tp 1 --dp 1 --ep 1 --max-batch-size 16 --max-prefill-token-num 2048 \
  --language-model-only \
  --speculative-algorithm dspark --speculative-draft-model /models/dspark \
  --speculative-num-draft-tokens 3 \
  --speculative-verification-batch-sizes '[[4,3],[8,2],[16,1]]'
```

移除 `verification_batch_sizes` / 对应 CLI 参数即可恢复固定验证 K。
建议在安装了该分支及主线 CUDA 依赖的 H200 环境，从 Qwen3.5-35B-A3B 和兼容 DSpark checkpoint 开始。

## 验证

自检后的独立版本已在 Python 3.12 / PyTorch 2.12.1 CPU 环境通过相关回归：**697 passed、34 skipped**。修改文件通过 Ruff、编译检查和 `git diff --check`。当前环境无 NVIDIA GPU。

新增测试入口：

```bash
python -m pytest tests/pytorch/spec_decode/test_verification.py -q
```

测试覆盖 CLI、配置边界、`3→1→2→3` 切换、全接受/全拒绝、历史与随机偏移、SSM 状态 ID、
候选合并/重排和多宽度预热。既有 rejection sampling 测试新增固定生成 K=3、实际验证 K=1/2/3 的组合。
CUDA 环境还会运行真实 compact-state kernel 的长度切换用例；无 GPU 时跳过。

自检修正了共用 prefill→decode 转换中的 KV 总长度统计：应按新 decode 窗口增加长度，不能继续使用
旧 prefill 窗口。否则 1-token 提示词在 Kmax=3、验证 K=1 时，总长度可能被裁剪到 0（正确值是 3）。
新增用例通过实际 `merge_prefill` 路径，覆盖短提示词、不同长度的 batch、已有历史和 K=1/2/3。

完整模型 greedy 对齐、持续请求与取消、长上下文、吞吐和延迟尚待 GPU 验证。
