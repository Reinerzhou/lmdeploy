# Copyright (c) OpenMMLab. All rights reserved.
import ctypes
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.config import CacheConfig, DistConfig, MiscConfig
from lmdeploy.pytorch.engine.cache_engine.layout import PackedBlockCacheLayout
from lmdeploy.pytorch.engine.cache_engine.plan import BlockCachePlan
from lmdeploy.pytorch.engine.cache_engine.schema import CacheDesc, CacheTensorSpec
from lmdeploy.pytorch.engine.cache_engine.vmm import (
    VirtualRows,
    VMMCacheAllocation,
    allocate_vmm,
    commit_capacity,
    fit_capacity,
    validate_vmm_config,
)


class FakeDriver:
    granularity = 64

    def __init__(self):
        self.handles, self.mappings, self.reservations = {}, {}, {}
        self.next_address = 4096
        self.next_handle = 1
        self.failure = None
        self.count = 0
        self.pending_zeros = set()

    def inject(self, operation):
        if self.failure == operation:
            self.count += 1
            if self.count == 2:
                raise RuntimeError('injected allocation failure')

    def reserve(self, size):
        address = self.next_address
        self.next_address += size
        self.reservations[address] = size
        return address

    def free(self, address, size):
        assert not any(address <= start < address + size for start in self.mappings)
        assert self.reservations.pop(address) == size

    def create(self, size):
        self.inject('create')
        handle = self.next_handle
        self.next_handle += 1
        self.handles[handle] = size
        return handle

    def release(self, handle):
        self.handles.pop(handle)

    def map(self, address, size, handle):
        self.inject('map')
        assert address % self.granularity == size % self.granularity == 0
        assert self.handles[handle] == size
        assert all(address + size <= start or address >= start + length
                   for start, (length, _) in self.mappings.items())
        self.mappings[address] = (size, handle)

    def access_and_zero(self, address, size):
        self.inject('access')
        assert self.mappings[address][0] == size
        self.pending_zeros.add(address)

    def unmap(self, address, size):
        assert address not in self.pending_zeros, 'unmapping before initialization completed'
        assert self.mappings.pop(address)[0] == size

    def synchronize(self):
        self.pending_zeros.clear()


def test_driver_abi_matches_cuda_headers():
    from lmdeploy.pytorch.engine.cache_engine.vmm import _AccessDesc, _AllocationProp, _Location
    assert ctypes.sizeof(_Location) == 8
    assert ctypes.sizeof(_AccessDesc) == 12
    assert ctypes.sizeof(_AllocationProp) == 32
    assert _AllocationProp.win32HandleMetaData.offset == 16
    assert _AllocationProp.allocFlags.offset == 24


def test_public_vmm_config_reaches_cache_builder():
    from argparse import ArgumentParser

    from lmdeploy.cli.utils import ArgumentHelper
    from lmdeploy.messages import PytorchEngineConfig
    from lmdeploy.pytorch.engine.config_builder import ConfigBuilder
    parser = ArgumentParser()
    ArgumentHelper.kv_cache_vmm(parser)
    args = parser.parse_args(['--kv-cache-vmm', '--kv-cache-vmm-safety-margin', '1048576'])
    config = PytorchEngineConfig(max_batch_size=8, **vars(args))
    cache = ConfigBuilder.build_cache_config(config)
    assert cache.kv_cache_vmm and cache.kv_cache_vmm_safety_margin == 1048576


def test_vmm_preserves_existing_positional_config_arguments():
    from inspect import signature

    from lmdeploy.messages import PytorchEngineConfig
    for config, after_ratio in [(CacheConfig, 'max_prefill_token_num'), (PytorchEngineConfig, 'prefill_interval')]:
        params = signature(config).parameters
        positionals = [name for name, param in params.items() if param.kind == param.POSITIONAL_OR_KEYWORD]
        assert positionals[positionals.index('cache_max_entry_count') + 1] == after_ratio
        assert 'kv_cache_vmm' not in positionals and 'kv_cache_vmm_safety_margin' not in positionals
    assert CacheConfig(1, 64, 0, 16, 64, 1, -1, 0.8, 2048).max_prefill_token_num == 2048


def test_growth_maps_only_new_row_prefixes():
    driver = FakeDriver()
    rows = VirtualRows(driver, 3, 1, 170)
    assert rows.row_stride == 170 and rows.reserved_bytes == 512
    rows.grow(17)
    assert rows.committed_bytes == 192
    assert not driver.pending_zeros
    original = dict(driver.mappings)
    rows.grow(18)  # No additional physical page is needed.
    assert driver.mappings == original
    rows.grow(100)
    assert rows.committed_bytes == 448
    assert all(driver.mappings[key] == value for key, value in original.items())
    with pytest.raises(ValueError):
        rows.grow(171)
    rows.close()
    rows.close()  # Idempotent teardown.
    assert not driver.reservations
    assert rows.committed_bytes == 0
    with pytest.raises(RuntimeError, match='closed'):
        rows.grow(150)


@pytest.mark.parametrize('tags', [None, [], ['weights'], ['kv_cache']])
def test_vmm_wakeup_rejected_before_backend_or_worker_side_effects(tags):
    from lmdeploy.pytorch.engine.engine import Engine
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent
    engine = object.__new__(Engine)
    engine.cache_config = SimpleNamespace(kv_cache_vmm=True)
    engine.executor = Mock()
    engine._sleeping_tags = set()
    with pytest.raises(NotImplementedError, match='KV VMM'):
        engine.wakeup(tags)
    engine.executor.wakeup.assert_not_called()
    assert not engine._sleeping_tags
    worker = object.__new__(BaseModelAgent)
    worker.cache_config = engine.cache_config
    worker.memdecode_agent = None
    worker.build_cache_engine = Mock()
    with pytest.raises(NotImplementedError, match='KV VMM'):
        worker.wakeup(tags)
    worker.build_cache_engine.assert_not_called()


@pytest.mark.parametrize('operation', ['create', 'map', 'access'])
def test_failed_growth_rolls_back_new_mappings_only(operation):
    driver = FakeDriver()
    rows = VirtualRows(driver, 3, 1, 192)
    rows.grow(32)
    old_mappings, old_handles = dict(driver.mappings), dict(driver.handles)
    driver.failure = operation
    with pytest.raises(RuntimeError, match='injected'):
        rows.grow(100)
    assert rows.committed_bytes == 192
    assert driver.mappings == old_mappings and driver.handles == old_handles
    driver.failure = None
    rows.grow(100)
    assert rows.committed_bytes == 384
    rows.close()


def test_failed_synchronization_retains_mapping_ownership_for_cleanup(monkeypatch):
    driver = FakeDriver()
    rows = VirtualRows(driver, 3, 1, 192)
    rows.grow(32)
    synchronize = driver.synchronize
    monkeypatch.setattr(driver, 'synchronize', Mock(side_effect=RuntimeError('synchronization failed')))
    with pytest.raises(RuntimeError, match='synchronization failed'):
        rows.grow(100)
    # Capacity was never published, but all handles remain owned for teardown.
    assert rows.committed_bytes == 192
    assert {mapping.handle for mapping in rows.mappings} == set(driver.handles)
    with pytest.raises(RuntimeError, match='partially released'):
        rows.grow(32)
    monkeypatch.setattr(driver, 'synchronize', synchronize)
    rows.close()
    assert not driver.handles and not driver.mappings and not driver.reservations


@pytest.mark.parametrize('operation', ['map', 'unmap'])
def test_release_failure_can_be_cleaned_up_on_retry(monkeypatch, operation):
    driver = FakeDriver()
    rows = VirtualRows(driver, 2, 1, 192)
    rows.grow(32)
    release = driver.release

    def fail_release(_):
        raise RuntimeError('release failed')

    monkeypatch.setattr(driver, 'release', fail_release)
    if operation == 'map':
        driver.failure = 'map'
        with pytest.raises(RuntimeError, match='release failed'):
            rows.grow(100)
    else:
        with pytest.raises(RuntimeError, match='release failed'):
            rows.close()
    monkeypatch.setattr(driver, 'release', release)
    rows.close()
    assert not driver.handles and not driver.mappings and not driver.reservations


def test_vmm_synchronizes_owning_device(monkeypatch):
    from lmdeploy.pytorch.engine.cache_engine.vmm import CudaVMMDriver
    driver = object.__new__(CudaVMMDriver)
    driver.device = 2
    monkeypatch.setattr(driver, '_call', Mock())
    synchronize = Mock()
    monkeypatch.setattr(torch.cuda, 'synchronize', synchronize)
    driver.synchronize()
    synchronize.assert_called_once_with(2)


@pytest.mark.parametrize(('blocks', 'fraction', 'free', 'vocab', 'expected_tokens'), [
    (8, 0.01, 1024, 1, 64),    # An explicit target fits despite the low automatic-sizing fraction.
    (100, 0.01, 2048, 1, 64),  # A large request is checked against the measured post-warmup budget.
    (0, 0.8, 800, 1, 64),      # A valid small cache cannot reach the preferred 16 blocks even at one token.
    (0, 0.8, 2400, 20, 16),    # The largest prefill estimate is too large; a smaller one fits.
])
def test_vmm_prefill_sizing_before_warmup(blocks, fraction, free, vocab, expected_tokens):
    from lmdeploy.pytorch.engine.executor.base import ExecutorBase, _WorkerCachePlanSizes

    executor = object.__new__(ExecutorBase)
    executor.cache_config = CacheConfig(1, 64, 0, blocks, cache_max_entry_count=fraction,
                                        max_prefill_token_num=64, kv_cache_vmm=True)
    executor.model_config = SimpleNamespace(mla_index_topk=None, enable_replayssm=False, vocab_size=vocab)
    free_after_runtime = executor._reserve_runtime_mem([free], [_WorkerCachePlanSizes(target=64)], None)
    assert executor.cache_config.max_prefill_token_num == expected_tokens
    assert free_after_runtime == [free - (expected_tokens + 2) * vocab * 2]


def make_plan():
    specs = (CacheTensorSpec('key', CacheDesc([2, 3], torch.float16, alignment=16)),
             CacheTensorSpec('value', CacheDesc([2, 2], torch.float32, alignment=16)))
    return BlockCachePlan(specs, PackedBlockCacheLayout(specs, 3), 2)


@pytest.fixture
def cpu_vmm(monkeypatch):
    from lmdeploy.pytorch.engine.cache_engine import vmm
    driver = FakeDriver()
    driver.granularity = 256
    monkeypatch.setattr(vmm, 'CudaVMMDriver', lambda _: driver)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch, 'as_tensor',
                        lambda owner, **_: torch.empty(owner.rows.reserved_bytes, dtype=torch.uint8))
    return driver


def make_mixed_plan():
    from lmdeploy.pytorch.backends.cuda.cache import CudaCacheBackend
    aux = CacheTensorSpec('aux', CacheDesc([3], torch.float32), consumer_rows=(0, 1), per_row_contiguous=True)
    specs = (*make_plan().tensor_specs, aux)
    return BlockCachePlan(specs, CudaCacheBackend.build_block_layout(specs, num_layers=3), 2)


def test_partial_initialization_releases_all_pools(cpu_vmm, monkeypatch):
    as_tensor = torch.as_tensor

    def fail_second_pool(owner, **kwargs):
        if len(cpu_vmm.reservations) == 2:
            raise RuntimeError('injected storage import failure')
        return as_tensor(owner, **kwargs)

    monkeypatch.setattr(torch, 'as_tensor', fail_second_pool)
    with pytest.raises(RuntimeError, match='injected storage import'):
        allocate_vmm(make_mixed_plan(), 7, 1)
    assert not cpu_vmm.reservations and not cpu_vmm.mappings and not cpu_vmm.handles


def test_packed_views_keep_capacity_and_strides(cpu_vmm):
    from lmdeploy.pytorch.backends.cuda.cache import CudaBlockCacheCopy
    allocation = allocate_vmm(make_plan(), 5, 1)
    views = allocation.allocation.tensor_views
    signatures = [(tensor.data_ptr(), tensor.shape, tensor.stride()) for tensor in views]
    assert views[0].shape == (3, 10, 2, 3)
    assert views[1].shape == (3, 10, 2, 2)
    assert all(pool.tensor.is_contiguous() for pool in allocation.allocation.pools)
    # The existing CUDA-copy builder accepts the original plan pools, no new kernel needed.
    CudaBlockCacheCopy(allocation.allocation, num_logical_blocks=5, pages_per_block=2)
    assert allocation.committed_bytes == 3 * 256
    commit_capacity([allocation], 5)
    assert allocation.committed_bytes == 4 * 256
    assert signatures == [(tensor.data_ptr(), tensor.shape, tensor.stride()) for tensor in views]
    allocation.storages[0].close()


@pytest.mark.parametrize(('row_count', 'bytes_per_block', 'capacity'), [
    (5, 3, 3), (4, 7, 21), (3, 65, 7), (1, 13, 25), (3, 16, 12),
])
def test_growth_matches_union_of_pages(row_count, bytes_per_block, capacity):
    driver = FakeDriver()
    rows = VirtualRows(driver, row_count, bytes_per_block, capacity)
    page = driver.granularity
    for blocks in range(1, capacity + 1):
        expected_pages = {
            (row * bytes_per_block * capacity + byte) // page
            for row in range(row_count) for byte in range(blocks * bytes_per_block)
        }
        rows.grow(blocks)
        actual_pages = {
            (start - rows.address + offset) // page
            for start, (size, _) in driver.mappings.items() for offset in range(0, size, page)
        }
        assert actual_pages == expected_pages
        assert rows.cost(blocks) == rows.committed_bytes == len(expected_pages) * page
    rows.close()


@pytest.mark.parametrize('kernel_block_size', [256, 128])
def test_v4_composite_cache_matches_plan_after_growth(cpu_vmm, kernel_block_size):
    from lmdeploy.pytorch.backends.cuda.v4_compressor import TritonV4CompressorImpl, _get_v4_packed_index_cache_views
    from lmdeploy.pytorch.engine.cache_engine.engine import CacheEngine
    from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
    from lmdeploy.pytorch.engine.cache_engine.schema import BlockCacheRequest

    config = CacheConfig(1, 256, 0, 7, kernel_block_size=kernel_block_size,
                         kv_cache_vmm=True, kv_cache_vmm_reserved_blocks=7)
    model = SimpleNamespace(use_standard_kv_cache=False, num_layers=3)
    indexer = TritonV4CompressorImpl(4, False, 64, is_indexer=True)
    compressor = TritonV4CompressorImpl(128, False, 64)

    def requests(ctx):
        row_request = BlockCacheRequest('aux', (5,), torch.int16)
        return (*indexer.get_block_cache_requests(ctx.geometry), *compressor.get_block_cache_requests(ctx.geometry),
                *indexer.get_block_cache_requests(ctx.geometry), row_request)

    plan = build_block_cache_plan(model, config, 1, requests, routed_experts_shape=(3, 2))
    engine = object.__new__(CacheEngine)
    engine.cache_config = config
    engine.block_cache_plan = plan
    engine.allocate_gpu_cache()
    engine.allocate_cpu_cache()
    engine._build_swap_pairs()
    engine._build_block_copy()
    reference = plan.allocate(7, device='cpu')
    allocation = engine.vmm_allocation

    def metadata(tensor):
        return tensor.shape, tensor.stride(), tensor.dtype, tensor.storage_offset()

    for pool, expected in zip(allocation.allocation.pools, reference.pools, strict=True):
        assert (metadata(pool.tensor), pool.entry_axis, pool.transfer_ranges) == (
            metadata(expected.tensor), expected.entry_axis, expected.transfer_ranges)
    for tensor, expected in zip(allocation.allocation.tensor_views, reference.tensor_views, strict=True):
        assert metadata(tensor) == metadata(expected)

    index = engine.block_caches.row(indexer.block_cache_name, 1)
    values, scales = _get_v4_packed_index_cache_views(index, 64)
    assert index.is_contiguous() and values.data_ptr() == index.data_ptr()
    scales[0].fill_(3)
    addresses = [tensor.data_ptr() for tensor in allocation.allocation.tensor_views]
    before = allocation.committed_bytes
    commit_capacity([allocation], 5)
    config.num_gpu_blocks = 5
    assert before < allocation.committed_bytes == allocation.cost(5)
    assert addresses == [tensor.data_ptr() for tensor in allocation.allocation.tensor_views]
    assert scales[0].eq(3).all()
    assert engine.routed_experts_cache.shape == (5, 256, 3, 2)
    assert engine.routed_experts_cache.data_ptr() == allocation.allocation.pools[-1].tensor.data_ptr()
    assert allocation.committed_bytes == sum(size for size, _ in cpu_vmm.mappings.values())


def test_vmm_pools_cannot_be_registered_externally(cpu_vmm):
    from lmdeploy.pytorch.engine.cache_engine.engine import CacheEngine
    engine = object.__new__(CacheEngine)
    engine.cache_config = CacheConfig(1, 64, 0, 7, kv_cache_vmm=True, kv_cache_vmm_reserved_blocks=7)
    engine.block_cache_plan = make_plan()
    engine.allocate_gpu_cache()
    with pytest.raises(NotImplementedError, match='registration'):
        _ = engine.connector_kv_caches
    with pytest.raises(NotImplementedError, match='registration'):
        engine.p2p_initialize(None)


def test_common_capacity_accounts_for_target_draft_rounding():
    target = VMMCacheAllocation(None, (VirtualRows(FakeDriver(), 3, 20, 32),))
    draft = VMMCacheAllocation(None, (VirtualRows(FakeDriver(), 2, 10, 64),))
    # N=6 costs 3*128 + 2*64 = 512; N=7 costs 3*192 + 2*128 = 832.
    assert fit_capacity([target, draft], 700, 30, 2) == 6
    with pytest.raises(RuntimeError, match='minimum'):
        fit_capacity([target, draft], 100, 30, 2)
    with pytest.raises(RuntimeError, match='minimum'):
        fit_capacity([target, draft], 10000, 2, 3)
    target.storages[0].close()
    draft.storages[0].close()


@pytest.mark.parametrize('overrides', [dict(device_type='ascend'), dict(num_cpu_blocks=1),
                                        dict(enable_prefix_caching=True), dict(kv_cache_vmm_safety_margin=-1)])
def test_vmm_rejects_unsupported_configuration(overrides):
    args = dict(max_batches=8, block_size=64, num_cpu_blocks=0, num_gpu_blocks=0, kv_cache_vmm=True)
    cache = CacheConfig(**(args | overrides))
    with pytest.raises(ValueError):
        validate_vmm_config(cache, DistConfig(), MiscConfig(), 'uni')


@pytest.mark.parametrize(('failure', 'explicit', 'expected'), [
    (False, 0, 9), (True, 0, 0), (False, 12, 12), (False, 30, 0),
])
def test_finalize_publishes_only_after_all_commits(monkeypatch, failure, explicit, expected):
    from lmdeploy.pytorch.engine.executor.uni_executor import UniExecutor
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (1000, 2000))
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 300)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda: 200)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda: 200)
    configs = [CacheConfig(8, 64, 0, 30, kv_cache_vmm=True, kv_cache_vmm_reserved_blocks=30,
                           kv_cache_vmm_safety_margin=0, num_reserved_gpu_blocks=1) for _ in range(2)]
    target = VMMCacheAllocation(None, (VirtualRows(FakeDriver(), 3, 20, 32),))
    draft = VMMCacheAllocation(None, (VirtualRows(FakeDriver(), 2, 10, 64),))
    commit_capacity([target, draft], 1)
    engine, draft_engine = [SimpleNamespace(cache_config=config, vmm_allocation=allocation)
                            for config, allocation in zip(configs, (target, draft))]
    executor = object.__new__(UniExecutor)
    executor.cache_config = configs[0]
    executor.model_agent = SimpleNamespace(cache_engine=engine, spec_agent=SimpleNamespace(cache_engine=draft_engine))
    executor._vmm_runtime_headroom = 200
    executor._vmm_explicit_capacity = explicit
    if explicit:
        configs[0].kv_cache_vmm_reserved_blocks = explicit
    if failure:
        draft.storages[0].driver.failure = 'create'
    if not expected:
        with pytest.raises(RuntimeError, match='injected' if failure else 'Explicit num_gpu_blocks'):
            executor.finalize_vmm_capacity()
        assert [config.num_gpu_blocks for config in configs] == [30, 30]
        assert target.storages[0].committed_blocks == draft.storages[0].committed_blocks == 1
        assert target.committed_bytes == 192 and draft.committed_bytes == 128
    else:
        executor.finalize_vmm_capacity()
        assert [config.num_gpu_blocks for config in configs] == [expected, expected]
        assert configs[0].kv_cache_vmm_reserved_blocks == (explicit or 30)
    target.storages[0].close()
    draft.storages[0].close()


@pytest.mark.parametrize(('explicit', 'initial', 'final', 'reserved', 'window', 'error', 'session_len'), [
    (0, 2, 2, 1, -1, 'runtime', None),        # Initial prefill budget is too small.
    (2, 8, 2, 1, -1, 'reservation', None),    # Explicit virtual capacity is too small.
    (0, 8, 2, 1, -1, 'minimum', None),        # Only the measured budget is too small.
    (0, 8, 3, 1, -1, None, 64),
    (0, 8, 3, 2, -1, 'minimum', None),
    (0, 8, 4, 2, -1, None, 64),
    (0, 2, 2, 1, 64, None, 1024),            # One available block holds the whole window.
    (0, 8, 2, 1, 65, 'minimum', None),
])
def test_vmm_capacity_supports_nonempty_session(monkeypatch, explicit, initial, final, reserved, window,
                                                error, session_len):
    from lmdeploy.pytorch.engine.engine import Engine
    from lmdeploy.pytorch.engine.executor.uni_executor import UniExecutor

    block_bytes = 64
    config = CacheConfig(1, 64, 0, explicit, max_prefill_token_num=1, window_size=window,
                         num_reserved_gpu_blocks=reserved, cache_max_entry_count=0.5,
                         kv_cache_vmm=True, kv_cache_vmm_safety_margin=0)
    executor = object.__new__(UniExecutor)
    executor.cache_config = config
    executor.model_config = SimpleNamespace(update_cache_config_func=None, use_flash_mla=True, states_shapes=[],
                                            enable_replayssm=False, vocab_size=1)
    executor.misc_config = MiscConfig()
    executor.specdecode_config = None
    agent = executor.model_agent = Mock()
    agent.build_cache_plans.return_value = (block_bytes,)
    # The one-token prefill reserves six runtime bytes. Half the remainder goes to KV.
    agent.get_free_mem.return_value = 6 + 2 * initial * block_bytes
    if error in ('runtime', 'reservation'):
        with pytest.raises(RuntimeError, match=error):
            executor.update_configs()
        agent.set_cache_config.assert_not_called()
        return

    executor.update_configs()
    ceiling = config.kv_cache_vmm_reserved_blocks
    rows = VirtualRows(FakeDriver(), 1, block_bytes, ceiling)
    rows.grow(reserved)
    agent.cache_engine = SimpleNamespace(cache_config=config, vmm_allocation=VMMCacheAllocation(None, (rows,)))
    agent.spec_agent.cache_engine = None
    free = executor._vmm_runtime_headroom + 2 * final * block_bytes - rows.committed_bytes
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (free, 4096))
    for name in ('synchronize', 'empty_cache', 'max_memory_allocated', 'memory_allocated', 'memory_reserved'):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)

    if error:
        with pytest.raises(RuntimeError, match=error):
            executor.finalize_vmm_capacity()
        assert config.num_gpu_blocks == ceiling
        assert rows.committed_blocks == reserved
    else:
        executor.finalize_vmm_capacity()
        assert config.num_gpu_blocks == rows.committed_blocks == final
        engine = SimpleNamespace(cache_config=config, scheduler_config=SimpleNamespace(max_session_len=1024))
        assert Engine._get_max_session_len(engine) == session_len
    rows.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA VMM and CUDA Graphs')
@pytest.mark.parametrize('plan_factory', [make_plan, make_mixed_plan])
def test_cuda_graph_survives_physical_growth(plan_factory):
    from lmdeploy.pytorch.engine.cache_engine.vmm import CudaVMMDriver
    capacity = CudaVMMDriver(torch.cuda.current_device()).granularity // 24 * 2 + 1
    allocation = allocate_vmm(plan_factory(), capacity, 1)
    caches = allocation.allocation.tensor_views
    signatures = [(cache.data_ptr(), cache.stride()) for cache in caches]
    for cache in caches:
        cache[:, 0].fill_(7)
    index = torch.zeros(1, dtype=torch.long, device='cuda')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            results = [cache.index_select(1, index) for cache in caches]
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        results = [cache.index_select(1, index) for cache in caches]
    torch.cuda.synchronize()
    committed_before = allocation.committed_bytes
    commit_capacity([allocation], capacity)
    assert allocation.committed_bytes > committed_before
    assert signatures == [(cache.data_ptr(), cache.stride()) for cache in caches]
    for cache in caches:
        assert torch.all(cache[:, 0] == 7)
        assert torch.all(cache[:, -1] == 0)
        cache[:, -1].fill_(11)
    index.fill_(caches[0].shape[1] - 1)
    graph.replay()
    torch.cuda.synchronize()
    assert all(torch.all(result == 11) for result in results)
