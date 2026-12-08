# 预热后 KV 定容与 CUDA VMM

基于 2026-12-08 的 `InternLM/lmdeploy/main`：`d51a673ca7dc325fd522b795e0673173f1e1a47b`。

这是默认关闭的单 GPU 实验实现。当前环境仅有 CPU；CUDA 图回放、模型精度和性能收益需要在 H200 上验收。

新增 `PytorchEngineConfig.kv_cache_vmm=True`，只改变 KV 分配及启动定容路径；SSM 池继续沿用主线固定配额。

启动链路：

1. 沿用主线 cache plan、state 配额和 runtime 估算，先计算 VA 容量上界。
2. 用 CUDA Driver VMM 为每层预留固定跨度；只映射 dummy/null block 所需的物理页。
3. 构造容量固定的 PyTorch views。图捕获看到的地址、shape、stride 和 `num_blocks` 上界此后不变。
4. 完成原有预热，再同步 GPU、释放可释放的 PyTorch 缓存，读取物理可用显存和 PyTorch 峰值。
5. 按实际页粒度及逐层取整成本，求 target / draft 共同可用的最大逻辑 block 数，补映射并清零新页；等待清零完成后才交给其他 CUDA stream 使用。
6. 所有分配成功后才更新调度容量。`Executor.init()` 返回之后创建 scheduler，因此不会向请求公布未映射尾部。

三个容量分别记录：`kv_cache_vmm_reserved_blocks` 是固定的虚拟上界，
`VMMCacheAllocation.committed_blocks` 是已提交逻辑容量，
调度可用量为 `num_gpu_blocks - num_reserved_gpu_blocks`。启动日志同时给出物理映射字节数及显存账本。

预算采用保守策略：

```text
headroom = max(主线 runtime 估算, 观测到的 PyTorch 瞬时峰值) + safety_margin
KV_budget = (Driver free + 已映射 VMM bytes - headroom) × cache_max_entry_count
```

默认额外余量为 256 MiB。VMM 显存不在 PyTorch allocator 统计内，单独计数；已有 CUDA Graph / state 等常驻开销
已经体现在 Driver free 中。仍保留 runtime 估算，是因为现有预热不覆盖所有真实服务峰值，不能将一次预热当作完整压测。
这版完成分配和定容机制，**不承诺比主线有更多 KV 容量、更高吞吐或更短总启动时间**；业务收益需要 H200 数据。

首版边界：

- 仅单 GPU CUDA `uni` executor，以及非空 `PackedBlockCacheLayout`。其他 layout 明确报错，不自动改布局。
- target 与 draft 如果都符合布局要求，使用同一个预算求共同容量；默认建议先分别验收，再组合开启。
- 不支持 CPU swap、prefix cache、Mooncake / PD、MemDecode、empty-init、sleep/wake 和权重热更新。
  公开 `AsyncEngine.sleep/wakeup` 在修改休眠状态、终止会话或调用后端之前拒绝请求；HTTP `/sleep`、
  `/wakeup` 返回 400，原有会话与推理服务继续可用。后端和 worker 同时保留入口保护。
- `LMDEPLOY_SKIP_WARMUP=1` 与 VMM 不兼容。ready 后不扩缩容、不 remap，也不提供显存超卖。
- 显式设置 `num_gpu_blocks` 时，保留要求的精确容量；若预热后不足，启动失败，不悄悄降低容量。
- 单次增长失败会回滚该次新映射，保留旧映射；target / draft 任一失败均不会发布最终容量。
  回滚前等待已提交的清零操作结束；若同步失败，仍保留映射和 handle 的所有权以供清理，启动失败。
  不在已经捕获图的进程中静默切换 allocator。修正配置或关闭 VMM 后重新启动。
- PyTorch 外部 storage 的 owner 保持 VA 映射生命周期；释放前等待 GPU 工作完成。未映射尾部不能被整体清零、导出或读取。

主要代码：

- [vmm.py](lmdeploy/pytorch/engine/cache_engine/vmm.py)：CUDA Driver 绑定、页映射事务、固定布局、精确成本。
- [cache_engine/engine.py](lmdeploy/pytorch/engine/cache_engine/engine.py)：可选 allocator 接入；逐层连续 pool 复用现有复制 kernel。
- [executor/base.py](lmdeploy/pytorch/engine/executor/base.py)、[uni_executor.py](lmdeploy/pytorch/engine/executor/uni_executor.py)：两阶段定容及最终容量发布。
- [async_engine.py](lmdeploy/serve/core/async_engine.py)：在公开服务状态改变之前拦截未支持的休眠/唤醒操作。
- [engine.py](lmdeploy/pytorch/engine/engine.py)：后端生命周期及权重更新保护。

## 使用方式

Python 配置：

```python
from lmdeploy import GenerationConfig, PytorchEngineConfig, pipeline

engine = PytorchEngineConfig(tp=1, dp=1, ep=1, max_batch_size=16,
                              max_prefill_token_num=2048, language_model_only=True,
                              kv_cache_vmm=True, kv_cache_vmm_safety_margin=256 * 1024**2)
pipe = pipeline('/models/target', backend_config=engine)
print(pipe(['请介绍 KV cache。'], gen_config=GenerationConfig(do_sample=False, max_new_tokens=128)))
pipe.close()
```

服务端参数：

```bash
lmdeploy serve api_server /models/target --backend pytorch \
  --tp 1 --dp 1 --ep 1 --max-batch-size 16 --max-prefill-token-num 2048 \
  --language-model-only --kv-cache-vmm --kv-cache-vmm-safety-margin 268435456
```

移除 `--kv-cache-vmm` 即恢复原有分配路径。建议先在 Qwen3.5-35B-A3B 单张 H200 上验证，
模型、算子和 CUDA 依赖安装要求与主线相同。

## 验证

自检后的独立版本已在 Python 3.12 / PyTorch 2.12.1 CPU 环境通过相关回归：**697 passed、34 skipped**。修改文件通过 Ruff、编译检查和 `git diff --check`。当前环境无 NVIDIA GPU。

新增测试入口：

```bash
python -m pytest tests/pytorch/engine/test_cache_engine/test_vmm.py -q
python -m pytest tests/test_lmdeploy/serve/core/test_async_engine_sleep.py -q
```

CPU 测试覆盖配置与 CLI、CUDA ABI、页取整、地址/stride 固定、映射失败回滚、target/draft 共同容量、
提交失败不发布调度容量。CUDA 环境还会捕获一个读取 KV 的图，再增长物理映射，
验证原有值保留且图可读取新映射中的值；无 GPU 时该用例跳过。

补充的服务回归通过真实管理路由和 `EngineSleepingMiddleware`，验证两种 sleep level、重复拒绝、
各类 wakeup tag 均不会污染状态、丢失会话或让推理返回 503，同时验证非 VMM 的正常休眠/唤醒。
内存回归还覆盖清零完成顺序、同步失败后所有权保留，以及关闭后的重复释放和禁止再次增长。

完整模型端到端精度、压力下显存余量、OOM、启动耗时及吞吐/延迟仍待 H200 验证。
