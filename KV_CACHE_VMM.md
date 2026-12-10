# LMDeploy PyTorch Engine 的 CUDA VMM 与预热后 KV 定容

在单张 NVIDIA GPU 上，模型加载后的空闲显存还要供 CUDA Graph、工作区和 KV 使用。
开启 `kv_cache_vmm` 后，引擎先为 KV 预留虚拟地址，完成 warmup 和图捕获后再按实际
空闲显存映射物理页。这样，捕获的图和模型保留的张量视图可以继续使用原地址。
当前为默认关闭的实验功能。实现基于 LMDeploy 主线 `d51a673c`。

## 启用

```bash
lmdeploy serve api_server /models/target --backend pytorch --tp 1 \
  --max-batch-size 16 --max-prefill-token-num 2048 --kv-cache-vmm
```

Python 入口为 `PytorchEngineConfig(kv_cache_vmm=True)`。
`kv_cache_vmm_safety_margin` 按字节计，默认 256 MiB。CLI 对应
`--kv-cache-vmm-safety-margin`。

## 定容规则

1. 加载模型，沿用 worker 已生成的 block-cache plan、SSM 配额和运行时显存估算，
   得到 KV 的虚拟容量上界。每个缓存池先映射预热所需的 dummy block。
2. 在 PyTorch 的 `meta` 设备上取得主线布局的 shape、dtype、stride、storage offset
   和存储共享关系，再用 VMM 内存构造相同的视图。每行仍连续，相邻行共用的边界页只映射一次。
3. 同步预热，释放 PyTorch allocator 中可释放的缓存，读取 CUDA Driver 空闲字节数。
   预留运行空间后，按所有池的实际映射成本求 target 和 draft 共同的逻辑 block 数。
4. 映射并清零新增页，等待清零完成。所有池成功后才向 scheduler 发布容量。
   若后续池失败，回滚本次已经完成的池。同步失败会中止启动并保留映射所有权供清理。

```text
headroom = max(主线 runtime 估算, 预热期间 PyTorch 峰值分配量 − 预热结束时分配量) + safety_margin
可用物理预算 = Driver free + 已映射的 VMM 字节数 − headroom
自动模式预算 = 可用物理预算 × cache_max_entry_count
```

自动模式在预估容量达不到 16 块时，选择仍能支持非空会话的最大候选 prefill。
非滑窗模型默认至少需要 3 块，分别用于系统保留、解码预留和会话数据。
若一个可用块就能容纳整个滑窗，默认 2 块即可。预热前估算与预热后定容使用同一下限。
显式设置 `num_gpu_blocks` 时，预热前的 prefill 估算忽略自动分配比例，
预热后按指定块数的实际页成本检查可用物理预算。容量不足会中止启动。
启动日志中的 `reserved` 是虚拟上界，`mapped` 是实际映射量，
`usable` 是扣除系统保留块后可调度的块数。服务运行期间保持该容量。

## 适用范围

支持单 GPU CUDA `uni` executor 下的 packed、按 consumer 分行、独立连续池及组合布局。
布局来自主线的 `BlockCachePlan`，SSM 状态沿用原分配器。V4 压缩 KV 和索引缓存使用
独立连续池，MTP 或路由专家也可以在同一计划里带有独立的辅助池。

当前要求启用 warmup，并关闭 CPU swap、prefix caching、外部 KV 传输、MemDecode 和
empty-init。模型权重和 KV 在服务期间保持驻留。管理接口会在变更服务状态前拒绝
sleep/wakeup。权重更新请求返回 HTTP 400，IPC 就绪查询返回 `ready=false` 和原因。
外部注册接口会在导出 VMM 地址前拒绝请求。

## 验证

```bash
python -m pytest -q tests/pytorch/engine/test_cache_engine/test_vmm.py
python -m pytest -q tests/test_lmdeploy/serve/core/test_async_engine_sleep.py
```

CPU 用例使用模拟 CUDA Driver 和真实 PyTorch 张量，覆盖跨行页去重、显式与自动容量、
多池回滚、V4 压缩器产出的缓存规格以及管理接口。CUDA 用例分别为 packed 和混合布局
捕获读取 KV 的图，扩容后重放并检查新旧页内容。完整模型的精度、显存余量、吞吐和延迟
仍待 NVIDIA 真机验证。

上游参考采用相同的预热后提交思路，后续修复还涉及物理页对齐和已提交区间的注册。
[vLLM 实现](https://github.com/vllm-project/vllm/pull/56492) ·
[页对齐](https://github.com/vllm-project/vllm/pull/65225) ·
[Mooncake 注册](https://github.com/vllm-project/vllm/pull/65331)
