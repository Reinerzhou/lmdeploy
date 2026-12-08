# Copyright (c) OpenMMLab. All rights reserved.
"""CUDA VMM cache storage with immutable virtual row strides.

Only mapped prefixes may be accessed. PyTorch sees reservation-sized views;
the scheduler is given the committed logical capacity only after warmup.
No compute kernels or PyTorch allocator replacement are involved.
"""
import ctypes as ct
from dataclasses import dataclass

import torch

from .layout import CacheAllocation, CachePool, PackedBlockCacheLayout, _packed_transfer_ranges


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
            'cuCtxSynchronize': [],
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
        self._call('cuCtxSynchronize')


class VirtualRows:
    """Own a reservation and transactional, page-aligned row mappings.

    The CUDA-array-interface owner retains this object for the complete tensor
    storage lifetime, including model views retained by CUDA Graphs.
    """

    def __init__(self, driver, rows: int, row_bytes: int):
        if rows <= 0 or row_bytes <= 0:
            raise ValueError('KV VMM requires positive row count and row capacity.')
        self.driver = driver
        self.rows = rows
        self.row_stride = round_up(row_bytes, driver.granularity)
        self.reserved_bytes = rows * self.row_stride
        self.mapped_per_row = 0
        self.mappings = []
        self.address = driver.reserve(self.reserved_bytes)

    @property
    def committed_bytes(self):
        return self.rows * self.mapped_per_row

    def grow(self, row_bytes: int):
        if not self.address:
            raise RuntimeError('Cannot grow a closed KV VMM reservation.')
        size = round_up(row_bytes, self.driver.granularity)
        if not self.mapped_per_row <= size <= self.row_stride:
            raise ValueError('VMM growth must remain inside the reserved row capacity.')
        delta = size - self.mapped_per_row
        if not delta:
            return
        previous_mappings = len(self.mappings)
        try:
            for row in range(self.rows):
                address = self.address + row * self.row_stride + self.mapped_per_row
                handle = self.driver.create(delta)
                try:
                    self.driver.map(address, delta, handle)
                except BaseException:
                    self.driver.release(handle)
                    raise
                # Keep ownership even if initialization or rollback fails.
                self.mappings.append((address, delta, handle))
                self.driver.access_and_zero(address, delta)
            # CUDA memset may return before device initialization completes.
            # Consumers can use nonblocking streams, so finish before publishing.
            self.driver.synchronize()
        except BaseException:
            if len(self.mappings) > previous_mappings:
                self.driver.synchronize()
            while len(self.mappings) > previous_mappings:
                address, length, handle = self.mappings[-1]
                self.driver.unmap(address, length)
                self.driver.release(handle)
                self.mappings.pop()
            raise
        self.mapped_per_row = size

    def close(self):
        """Release only after all tensor users and GPU work have finished."""
        if self.address and self.mappings:
            self.driver.synchronize()
        while self.mappings:
            address, size, handle = self.mappings[-1]
            self.driver.unmap(address, size)
            self.driver.release(handle)
            self.mappings.pop()
        if self.address:
            self.driver.free(self.address, self.reserved_bytes)
            self.address = 0
            self.mapped_per_row = 0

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
    storage: VirtualRows
    block_bytes_per_row: int
    capacity: int
    committed_blocks: int

    def cost(self, blocks: int) -> int:
        return self.storage.rows * round_up(blocks * self.block_bytes_per_row, self.storage.driver.granularity)

    def commit(self, blocks: int):
        if not self.committed_blocks <= blocks <= self.capacity:
            raise ValueError('Invalid KV VMM logical block capacity.')
        self.storage.grow(blocks * self.block_bytes_per_row)
        self.committed_blocks = blocks


def allocate_packed_vmm(plan, capacity: int, initial_blocks: int) -> VMMCacheAllocation:
    """Allocate a packed cache; static SSM pools remain PyTorch-owned."""
    layout = plan.layout
    if not isinstance(layout, PackedBlockCacheLayout) or not layout.tensor_specs or layout.num_layers < 1:
        raise ValueError('KV VMM currently requires a non-empty PackedBlockCacheLayout.')
    if not 1 <= initial_blocks <= capacity:
        raise ValueError('Initial KV VMM blocks must fit the reserved capacity.')
    device = torch.cuda.current_device()
    driver = CudaVMMDriver(device)
    pool_size = sum(spec.desc.aligned_size for spec in layout.tensor_specs)
    block_bytes = pool_size * plan.kernel_blocks_per_logical_block
    storage = VirtualRows(driver, layout.num_layers, capacity * block_bytes)
    storage.grow(initial_blocks * block_bytes)
    raw = torch.as_tensor(_ArrayOwner(storage), device=f'cuda:{device}')
    num_pages = capacity * plan.kernel_blocks_per_logical_block
    pool = raw.as_strided((layout.num_layers, num_pages, pool_size), (storage.row_stride, pool_size, 1))
    views, offset = [], 0
    for spec in layout.tensor_specs:
        desc = spec.desc
        cache = pool[:, :, offset:offset + desc.size].view(desc.dtype)
        views.append(cache.view(layout.num_layers, num_pages, *desc.shape))
        offset += desc.aligned_size
    allocation = CacheAllocation(
        # Each row is contiguous even when granularity adds padding between
        # rows. Existing CUDA block-copy kernels can operate on these pools.
        pools=tuple(CachePool(row, entry_axis=0, transfer_ranges=_packed_transfer_ranges(layout.tensor_specs))
                    for row in pool.unbind(0)),
        tensor_views=tuple(views))
    return VMMCacheAllocation(allocation, storage, block_bytes, capacity, initial_blocks)


def fit_capacity(allocations, budget: int, maximum: int, minimum: int) -> int:
    """Largest common target/draft capacity, including per-row page rounding."""
    def cost(blocks):
        return sum(allocation.cost(blocks) for allocation in allocations)

    if cost(minimum) > budget:
        raise RuntimeError('Insufficient GPU memory for the minimum KV VMM capacity after warmup.')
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
