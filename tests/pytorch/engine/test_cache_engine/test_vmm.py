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
    allocate_packed_vmm,
    fit_capacity,
    validate_vmm_config,
)


class FakeDriver:
    granularity = 64

    def __init__(self):
        self.handles, self.mappings, self.reservations = {}, {}, {}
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
        self.reservations[4096] = size
        return 4096

    def free(self, address, size):
        assert not self.mappings and not self.handles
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


def test_growth_maps_only_new_row_prefixes():
    driver = FakeDriver()
    rows = VirtualRows(driver, 3, 170)
    assert rows.row_stride == 192 and rows.reserved_bytes == 576
    rows.grow(17)
    assert rows.committed_bytes == 192
    assert not driver.pending_zeros
    original = dict(driver.mappings)
    rows.grow(40)  # No additional physical page is needed.
    assert driver.mappings == original
    rows.grow(100)
    assert rows.committed_bytes == 384
    assert all(driver.mappings[key] == value for key, value in original.items())
    with pytest.raises(ValueError):
        rows.grow(193)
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
    rows = VirtualRows(driver, 3, 192)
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
    rows = VirtualRows(driver, 3, 192)
    rows.grow(32)
    synchronize = driver.synchronize
    monkeypatch.setattr(driver, 'synchronize', Mock(side_effect=RuntimeError('synchronization failed')))
    with pytest.raises(RuntimeError, match='synchronization failed'):
        rows.grow(100)
    # Capacity was never published, but all handles remain owned for teardown.
    assert rows.committed_bytes == 192
    assert {handle for _, _, handle in rows.mappings} == set(driver.handles)
    monkeypatch.setattr(driver, 'synchronize', synchronize)
    rows.close()
    assert not driver.handles and not driver.mappings and not driver.reservations


def make_plan():
    specs = (CacheTensorSpec('key', CacheDesc([2, 3], torch.float16, alignment=16)),
             CacheTensorSpec('value', CacheDesc([2, 2], torch.float32, alignment=16)))
    return BlockCachePlan(specs, PackedBlockCacheLayout(specs, 3), 2)


def test_packed_views_keep_capacity_and_strides(monkeypatch):
    from lmdeploy.pytorch.backends.cuda.cache import CudaBlockCacheCopy
    from lmdeploy.pytorch.engine.cache_engine import vmm
    driver = FakeDriver()
    driver.granularity = 256
    monkeypatch.setattr(vmm, 'CudaVMMDriver', lambda _: driver)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch, 'as_tensor',
                        lambda owner, **_: torch.empty(owner.rows.reserved_bytes, dtype=torch.uint8))
    allocation = allocate_packed_vmm(make_plan(), 5, 1)
    views = allocation.allocation.tensor_views
    signatures = [(tensor.data_ptr(), tensor.shape, tensor.stride()) for tensor in views]
    assert views[0].shape == (3, 10, 2, 3)
    assert views[1].shape == (3, 10, 2, 2)
    assert all(pool.tensor.is_contiguous() for pool in allocation.allocation.pools)
    # The existing CUDA-copy builder accepts row pools, no new kernel needed.
    CudaBlockCacheCopy(allocation.allocation, num_logical_blocks=5, pages_per_block=2)
    assert allocation.storage.committed_bytes == 3 * 256
    allocation.commit(5)
    assert allocation.storage.committed_bytes == 3 * 512
    assert signatures == [(tensor.data_ptr(), tensor.shape, tensor.stride()) for tensor in views]
    allocation.storage.close()


def test_common_capacity_accounts_for_target_draft_rounding():
    target = VMMCacheAllocation(None, VirtualRows(FakeDriver(), 3, 640), 20, 32, 1)
    draft = VMMCacheAllocation(None, VirtualRows(FakeDriver(), 2, 640), 10, 64, 1)
    # N=6 costs 3*128 + 2*64 = 512; N=7 costs 3*192 + 2*128 = 832.
    assert fit_capacity([target, draft], 700, 30, 2) == 6
    with pytest.raises(RuntimeError, match='minimum'):
        fit_capacity([target, draft], 100, 30, 2)
    target.storage.close()
    draft.storage.close()


@pytest.mark.parametrize('overrides', [dict(device_type='ascend'), dict(num_cpu_blocks=1),
                                        dict(enable_prefix_caching=True), dict(kv_cache_vmm_safety_margin=-1)])
def test_vmm_rejects_unsupported_configuration(overrides):
    args = dict(max_batches=8, block_size=64, num_cpu_blocks=0, num_gpu_blocks=0, kv_cache_vmm=True)
    cache = CacheConfig(**(args | overrides))
    with pytest.raises(ValueError):
        validate_vmm_config(cache, DistConfig(), MiscConfig(), 'uni')


@pytest.mark.parametrize('failure', [False, True])
def test_finalize_publishes_only_after_all_commits(monkeypatch, failure):
    from lmdeploy.pytorch.engine.executor.uni_executor import UniExecutor
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: None)
    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda: (1000, 2000))
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 300)
    monkeypatch.setattr(torch.cuda, 'memory_allocated', lambda: 200)
    monkeypatch.setattr(torch.cuda, 'memory_reserved', lambda: 200)
    configs = [CacheConfig(8, 64, 0, 30, kv_cache_vmm=True, kv_cache_vmm_reserved_blocks=30,
                           kv_cache_vmm_safety_margin=0, num_reserved_gpu_blocks=1) for _ in range(2)]
    target = VMMCacheAllocation(None, VirtualRows(FakeDriver(), 3, 640), 20, 30, 1)
    draft = VMMCacheAllocation(None, VirtualRows(FakeDriver(), 2, 640), 10, 30, 1)
    for allocation in (target, draft):
        allocation.storage.grow(allocation.block_bytes_per_row)
    engine, draft_engine = [SimpleNamespace(cache_config=config, vmm_allocation=allocation)
                            for config, allocation in zip(configs, (target, draft))]
    executor = object.__new__(UniExecutor)
    executor.cache_config = configs[0]
    executor.model_agent = SimpleNamespace(cache_engine=engine, spec_agent=SimpleNamespace(cache_engine=draft_engine))
    executor._vmm_runtime_headroom = 200
    executor._vmm_explicit_capacity = 0
    if failure:
        draft.storage.driver.failure = 'create'
        with pytest.raises(RuntimeError, match='injected'):
            executor.finalize_vmm_capacity()
        assert [config.num_gpu_blocks for config in configs] == [30, 30]
    else:
        executor.finalize_vmm_capacity()
        assert [config.num_gpu_blocks for config in configs] == [9, 9]
        assert all(config.kv_cache_vmm_reserved_blocks == 30 for config in configs)
    target.storage.close()
    draft.storage.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA VMM and CUDA Graphs')
def test_cuda_graph_survives_physical_growth():
    from lmdeploy.pytorch.engine.cache_engine.vmm import CudaVMMDriver
    capacity = CudaVMMDriver(torch.cuda.current_device()).granularity // 64 * 2
    allocation = allocate_packed_vmm(make_plan(), capacity, 1)
    cache = allocation.allocation.tensor_views[0]
    pointer, strides = cache.data_ptr(), cache.stride()
    cache[:, 0].fill_(7)
    index = torch.zeros(1, dtype=torch.long, device='cuda')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            result = cache.index_select(1, index)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = cache.index_select(1, index)
    torch.cuda.synchronize()
    committed_before = allocation.storage.committed_bytes
    allocation.commit(capacity)
    assert allocation.storage.committed_bytes > committed_before
    assert cache.data_ptr() == pointer and cache.stride() == strides
    assert torch.all(cache[:, 0] == 7)
    assert torch.all(cache[:, -1] == 0)
    cache[:, -1].fill_(11)
    index.fill_(cache.shape[1] - 1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all(result == 11)
