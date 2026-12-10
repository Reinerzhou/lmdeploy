# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA VMM cache storage with immutable virtual row strides.

Only mapped prefixes may be accessed. PyTorch sees reservation-sized views; the scheduler is given the committed logical
capacity only after warmup. No compute kernels or PyTorch allocator replacement are involved.
"""
import ctypes as ct
from contextlib import ExitStack
from dataclasses import dataclass, replace

import torch

from .layout import CacheAllocation


def round_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class _Location(ct.Structure):
    _fields_ = [('type', ct.c_int), ('id', ct.c_int)]


class _AllocationFlags(ct.Structure):
    _fields_ = [('compressionType', ct.c_ubyte), ('gpuDirectRDMACapable', ct.c_ubyte),
                ('usage', ct.c_ushort), ('reserved', ct.c_ubyte * 4)]


class _AllocationProp(ct.Structure):
    _fields_ = [('type', ct.c_int), ('requestedHandleTypes', ct.c_int), ('location', _Location),
                ('win32HandleMetaData', ct.c_void_p), ('allocFlags', _AllocationFlags)]


class _AccessDesc(ct.Structure):
    _fields_ = [('location', _Location), ('flags', ct.c_int)]


class CudaVMMDriver:
    """Small, checked CUDA Driver API binding, loaded only when enabled."""

    def __init__(self, device: int):
        self.device = device
        self.lib = ct.CDLL('libcuda.so.1')
        ptr, size, handle = ct.c_uint64, ct.c_size_t, ct.c_ulonglong
        signatures = {
            'cuMemGetAllocationGranularity': [ct.POINTER(size), ct.POINTER(_AllocationProp), ct.c_int],
            'cuMemAddressReserve': [ct.POINTER(ptr), size, size, ptr, ct.c_ulonglong],
            'cuMemAddressFree': [ptr, size],
            'cuMemCreate': [ct.POINTER(handle), size, ct.POINTER(_AllocationProp), ct.c_ulonglong],
            'cuMemRelease': [handle],
            'cuMemMap': [ptr, size, size, handle, ct.c_ulonglong],
            'cuMemUnmap': [ptr, size],
            'cuMemSetAccess': [ptr, size, ct.POINTER(_AccessDesc), size],
            'cuMemsetD8_v2': [ptr, ct.c_ubyte, size],
        }
        for name, args in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, ct.c_int
        self.prop = _AllocationProp(type=1, location=_Location(type=1, id=device))
        self.access = _AccessDesc(location=self.prop.location, flags=3)
        granularity = size()
        self._call('cuMemGetAllocationGranularity', ct.byref(granularity), ct.byref(self.prop), 0)
        self.granularity = granularity.value

    def _call(self, name, *args):
        result = getattr(self.lib, name)(*args)
        if result:
            raise RuntimeError(f'{name} failed with CUDA driver error {result}; KV VMM startup aborted.')

    def reserve(self, size):
        address = ct.c_uint64()
        self._call('cuMemAddressReserve', ct.byref(address), size, self.granularity, 0, 0)
        return address.value

    def free(self, address, size):
        self._call('cuMemAddressFree', address, size)

    def create(self, size):
        handle = ct.c_ulonglong()
        self._call('cuMemCreate', ct.byref(handle), size, ct.byref(self.prop), 0)
        return handle.value

    def release(self, handle):
        self._call('cuMemRelease', handle)

    def map(self, address, size, handle):
        self._call('cuMemMap', address, size, 0, handle, 0)

    def access_and_zero(self, address, size):
        self._call('cuMemSetAccess', address, size, ct.byref(self.access), 1)
        # Never zero a reservation-sized tensor: its tail is intentionally unmapped.
        self._call('cuMemsetD8_v2', address, 0, size)

    def unmap(self, address, size):
        self._call('cuMemUnmap', address, size)

    def synchronize(self):
        # The last tensor view may be destroyed by a different host thread.
        torch.cuda.synchronize(self.device)


@dataclass
class _Mapping:
    address: int
    size: int
    handle: int
    mapped: bool = False


class VirtualRows:
    """Own a reservation and transactional, page-aligned row mappings.

    The CUDA-array-interface owner retains this object for the complete tensor storage lifetime, including model views
    retained by CUDA Graphs.
    """

    def __init__(self, driver, rows: int, bytes_per_block: int, capacity: int):
        if min(rows, bytes_per_block, capacity) < 1:
            raise ValueError('KV VMM requires positive storage dimensions.')
        self.driver = driver
        self.bytes_per_block = bytes_per_block
        self.capacity = capacity
        self.row_stride = bytes_per_block * capacity
        page = driver.granularity
        self.reserved_bytes = round_up(rows * self.row_stride, page)
        # A page crossing two rows belongs to the later row. Its prefix needs
        # the page even for one block. This preserves the plan's dense strides.
        self.row_starts = tuple(i * self.row_stride for i in range(rows))
        self.page_starts = tuple(start // page * page for start in self.row_starts)
        self.page_limits = (*self.page_starts[1:], self.reserved_bytes)
        self.committed_blocks = 0
        self.mappings: list[_Mapping] = []
        self._cleanup_only = False
        self.address = driver.reserve(self.reserved_bytes)

    def _page_ends(self, blocks: int):
        if not blocks:
            return self.page_starts
        prefix = blocks * self.bytes_per_block
        return tuple(min(limit, round_up(start + prefix, self.driver.granularity))
                     for start, limit in zip(self.row_starts, self.page_limits))

    def cost(self, blocks: int) -> int:
        return sum(self._page_ends(blocks)) - sum(self.page_starts)

    @property
    def committed_bytes(self):
        return self.cost(self.committed_blocks)

    def grow(self, blocks: int):
        if self._cleanup_only:
            raise RuntimeError('Cannot grow a closed or partially released KV VMM reservation.')
        if not self.committed_blocks <= blocks <= self.capacity:
            raise ValueError('VMM growth must remain inside the reserved row capacity.')
        old_ends = self._page_ends(self.committed_blocks)
        previous_mappings = len(self.mappings)
        try:
            for start, end in zip(old_ends, self._page_ends(blocks)):
                if start == end:
                    continue
                address, size = self.address + start, end - start
                mapping = _Mapping(address, size, self.driver.create(size))
                self.mappings.append(mapping)
                self.driver.map(address, size, mapping.handle)
                mapping.mapped = True
                self.driver.access_and_zero(address, size)
            if len(self.mappings) != previous_mappings:
                self.driver.synchronize()
        except BaseException:
            self.rollback(previous_mappings, self.committed_blocks)
            raise
        self.committed_blocks = blocks

    def rollback(self, previous_mappings: int, blocks: int):
        try:
            if any(mapping.mapped for mapping in self.mappings[previous_mappings:]):
                self.driver.synchronize()
            while len(self.mappings) > previous_mappings:
                mapping = self.mappings[-1]
                if mapping.mapped:
                    self.driver.unmap(mapping.address, mapping.size)
                    mapping.mapped = False
                self.driver.release(mapping.handle)
                self.mappings.pop()
        except BaseException:
            # Preserve the remaining handles for close(). Prefix metadata is
            # no longer sufficient to decide which addresses may be grown.
            self._cleanup_only = True
            raise
        self.committed_blocks = blocks

    def close(self):
        """Release only after all tensor users and GPU work have finished."""
        self._cleanup_only = True
        if self.address:
            self.rollback(0, 0)
            self.driver.free(self.address, self.reserved_bytes)
            self.address = 0

    def __del__(self):
        # Driver/context teardown can precede Python teardown. Explicit startup
        # failures propagate; destructor exceptions cannot safely be recovered.
        if getattr(self, 'address', 0):
            try:
                self.close()
            except Exception:
                pass


class _ArrayOwner:
    def __init__(self, rows):
        self.rows = rows
        self.__cuda_array_interface__ = dict(
            shape=(rows.reserved_bytes,), strides=None, typestr='|u1',
            data=(rows.address, False), version=3)


@dataclass
class VMMCacheAllocation:
    allocation: CacheAllocation
    storages: tuple[VirtualRows, ...]

    @property
    def committed_bytes(self) -> int:
        return sum(storage.committed_bytes for storage in self.storages)

    def cost(self, blocks: int) -> int:
        return sum(storage.cost(blocks) for storage in self.storages)


def commit_capacity(allocations, blocks: int):
    """Grow every pool of the target and draft as one startup transaction."""
    with ExitStack() as rollback:
        for allocation in allocations:
            for storage in allocation.storages:
                checkpoint = len(storage.mappings), storage.committed_blocks
                storage.grow(blocks)
                rollback.callback(storage.rollback, *checkpoint)
        rollback.pop_all()


def allocate_vmm(plan, capacity: int, initial_blocks: int) -> VMMCacheAllocation:
    """Back the cache plan's owning pools with VMM and preserve all aliases."""
    if not 1 <= initial_blocks <= capacity:
        raise ValueError('Initial KV VMM blocks must fit the reserved capacity.')
    template = plan.allocate(capacity, device='meta')
    if not template.nbytes:
        raise ValueError('KV VMM requires a non-empty block-cache plan.')
    device = torch.cuda.current_device()
    driver = CudaVMMDriver(device)
    buffers = {}
    storages = []
    with ExitStack() as cleanup:
        for pool in template.pools:
            tensor = pool.tensor
            if (pool.entry_axis != 1 or tensor.size(1) != capacity * plan.kernel_blocks_per_logical_block
                    or not tensor.is_contiguous() or tensor.storage_offset()
                    or tensor.untyped_storage().nbytes() != pool.nbytes):
                raise ValueError('KV VMM requires dense owning pools with kernel pages on axis 1.')
            if pool.nbytes:
                bytes_per_block = pool.nbytes // (tensor.size(0) * capacity)
                storage = VirtualRows(driver, tensor.size(0), bytes_per_block, capacity)
                cleanup.callback(storage.close)
                storage.grow(initial_blocks)
                buffer = torch.as_tensor(_ArrayOwner(storage), device=f'cuda:{device}')
                storages.append(storage)
            else:
                buffer = torch.empty(0, dtype=torch.uint8, device=f'cuda:{device}')
            buffers[tensor.untyped_storage()] = buffer

        def materialize(view: torch.Tensor):
            buffer = buffers[view.untyped_storage()]
            # set_ uses element offsets/strides of the destination dtype and
            # shares the buffer's storage (including its CUDA array owner).
            return buffer.new_empty(0, dtype=view.dtype).set_(
                buffer.untyped_storage(), view.storage_offset(), view.shape, view.stride())

        allocation = CacheAllocation(
            pools=tuple(replace(pool, tensor=materialize(pool.tensor)) for pool in template.pools),
            tensor_views=tuple(materialize(view) for view in template.tensor_views),
        )
        cleanup.pop_all()
    return VMMCacheAllocation(allocation, tuple(storages))


def fit_capacity(allocations, budget: int, maximum: int, minimum: int) -> int:
    """Largest common target/draft capacity, including per-row page
    rounding."""
    def cost(blocks):
        return sum(allocation.cost(blocks) for allocation in allocations)

    if maximum < minimum or cost(minimum) > budget:
        raise RuntimeError(f'Cannot fit the minimum KV VMM capacity of {minimum} blocks after warmup.')
    low, high = minimum, maximum
    while low < high:
        middle = (low + high + 1) // 2
        if cost(middle) <= budget:
            low = middle
        else:
            high = middle - 1
    return low


def validate_vmm_config(cache, dist, misc, executor_backend):
    """Reject unsupported ownership/lifecycle combinations before loading."""
    if not cache.kv_cache_vmm:
        return
    from lmdeploy.pytorch.disagg.config import EngineRole
    if (cache.device_type != 'cuda' or dist.world_size != 1 or dist.dp != 1 or dist.tp != 1 or dist.ep != 1
            or executor_backend != 'uni' or cache.num_cpu_blocks != 0
            or cache.kv_transfer_config is not None or cache.role != EngineRole.Hybrid
            or cache.enable_prefix_caching or misc.memdecode_config is not None or misc.empty_init):
        raise ValueError('KV VMM requires the single-GPU CUDA uni executor without CPU swap, prefix caching, '
                         'KV transfer, MemDecode, or empty_init.')
    if cache.kv_cache_vmm_safety_margin < 0:
        raise ValueError('kv_cache_vmm_safety_margin must be non-negative.')
    from lmdeploy.pytorch.envs import skip_warmup
    if skip_warmup:
        raise ValueError('KV VMM requires warmup; unset LMDEPLOY_SKIP_WARMUP.')
