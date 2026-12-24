#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# CANN-mem-based pytorch pluggable allocator to implement sleep mode.
#
import contextlib
import dataclasses
import fcntl
import gc
import os
import socket
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

import torch
from acl.rt import memcpy  # type: ignore # noqa: F401
from vllm.logger import logger

import vllm_ascend.envs as envs

_SLEEP_BACKUP_CHUNK_BYTES = 32 * 1024 * 1024
_SLEEP_BACKUP_FILE_TAG = "_VLLM_ASCEND_FILE_BACKUP_"
_SLEEP_BACKUP_IO_SLOTS = 2
_AUTO_ALL_NVME_MIN_FREE_BYTES = 450 * 1024**3
_AUTO_SPLIT_MIN_FREE_BYTES = 240 * 1024**3
_AUTO_SPLIT_SAFETY_FLOOR_BYTES = 120 * 1024**3
_AUTO_SPLIT_NVME_CARDS = 5


def find_loaded_library(lib_name) -> str | None:
    """
    According to according to https://man7.org/linux/man-pages/man5/proc_pid_maps.5.html,
    the file `/proc/self/maps` contains the memory maps of the process, which includes the
    shared libraries loaded by the process. We can use this file to find the path of the
    a loaded library.
    """  # noqa
    found_line = None
    with open("/proc/self/maps") as f:
        for line in f:
            if lib_name in line:
                found_line = line
                break
    if found_line is None:
        # the library is not loaded in the current process
        return None
    # if lib_name is libcudart, we need to match a line with:
    # address /path/to/libcudart-hash.so.11.0
    start = found_line.index("/")
    path = found_line[start:].strip()
    filename = path.split("/")[-1]
    assert filename.rpartition(".so")[0].startswith(lib_name), f"Unexpected filename: {filename} for library {lib_name}"
    return path


camem_available = False
try:
    from vllm_ascend.vllm_ascend_C import (  # type: ignore # noqa: F401
        init_module,
        python_create_and_map,
        python_unmap_and_release,
    )

    lib_name = find_loaded_library("vllm_ascend_C")
    camem_available = True
except ImportError as e:
    logger.warning("Failed to import vllm_ascend_C:%s. Sleep mode will be disabled. ", e)
    init_module = None
    python_create_and_map = None
    python_unmap_and_release = None
    lib_name = None
    libcudart = None

# py_device, py_alignedSize, py_d_mem, py_p_memHandle
HandleType = tuple[int, int, int, int]


@dataclasses.dataclass
class AllocationData:
    handle: HandleType
    tag: str
    cpu_backup_tensor: torch.Tensor | tuple[str, str, int] | None = None


def _unlink_quiet(path: str) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


def _fadvise_quiet(fd: int, offset: int, length: int, advice_name: str) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, advice_name):
        with contextlib.suppress(OSError):
            os.posix_fadvise(fd, offset, length, getattr(os, advice_name))


@contextmanager
def _backup_io_slot(backup_dir: str):
    """Bound concurrent NVMe sleep/wake writers per host to avoid page-cache/IO saturation."""
    slot = os.getpid() % _SLEEP_BACKUP_IO_SLOTS
    lock_path = os.path.join(backup_dir, f".io_slot_{slot}.lock")
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _local_card_idx() -> int:
    try:
        if hasattr(torch, "npu") and torch.npu.is_initialized():
            return int(torch.npu.current_device()) % 8
    except Exception:
        pass
    vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip()
    if vis and "," not in vis and vis.isdigit():
        return int(vis) % 8
    for env_key in ("LOCAL_RANK", "VLLM_LOCAL_RANK", "RANK"):
        val = os.environ.get(env_key)
        if val is not None and val.isdigit():
            return int(val) % 8
    return os.getpid() % 8


def create_and_map(allocation_handle: HandleType) -> None:
    python_create_and_map(*allocation_handle)


def unmap_and_release(allocation_handle: HandleType) -> None:
    python_unmap_and_release(*allocation_handle)


def get_pluggable_allocator(
    python_malloc_fn: Callable[[tuple[int, int, int, int]], None],
    python_free_func: Callable[[int], tuple[int, int, int, int]],
) -> torch.npu.memory.NPUPluggableAllocator:
    init_module(python_malloc_fn, python_free_func)
    new_alloc = torch.npu.memory.NPUPluggableAllocator(lib_name, "my_malloc", "my_free")
    return new_alloc


@contextmanager
def use_memory_pool_with_allocator(
    python_malloc_fn: Callable[[tuple[int, int, int, int]], None],
    python_free_func: Callable[[int], tuple[int, int, int, int]],
):
    new_alloc = get_pluggable_allocator(python_malloc_fn, python_free_func)
    mem_pool = torch.npu.memory.MemPool(new_alloc._allocator)
    with torch.npu.memory.use_mem_pool(mem_pool):
        yield mem_pool, new_alloc


class CaMemAllocator:
    """
    A singleton class that manages a memory pool for CANN tensors.
    The memory in this pool can be offloaded or discarded when the
    allocator sleeps.
    Inside the `use_memory_pool(tag)` context, all tensors created will
    be allocated in the memory pool, and has the same tag as the
    tag passed to the context.
    When we call `sleep`, all tensors with the specified tag will be
    offloaded to CPU memory, and the rest of the tensors will be discarded.
    When we call `wake_up`, all tensors that are previously offloaded
    will be loaded back to GPU memory, and the rest of the tensors will
    have empty memory.
    Why it needs to be a singleton?
    When allocated tensors are garbage collected, PyTorch will call
    the free callback, which will call the `python_free_callback` method.
    The C-extension uses a global variable to store the function of an
    instance of this class. If we create multiple instances of this class,
    the global variable will be overwritten and the free callback will
    not work as expected.
    """

    instance = None
    default_tag: str = "default"
    # Allocations with this tag stay mapped across sleep/wake cycles.
    sleep_persistent_tag: str = "sleep_persistent"

    @staticmethod
    def get_instance() -> "CaMemAllocator":
        """
        CaMemAllocator is a singleton class.
        We cannot call the constructor directly.
        Call this method to get the instance.
        """
        if CaMemAllocator.instance is None:
            CaMemAllocator.instance = CaMemAllocator()
        return CaMemAllocator.instance

    def __init__(self):
        conf = os.environ.get("PYTORCH_NPU_ALLOC_CONF", "")
        assert "expandable_segments:True" not in conf, (
            "Expandable segments are not compatible with memory pool. "
            "Please track https://github.com/pytorch/pytorch/issues/147851 "
            "for the latest updates."
        )

        self.pointer_to_data: dict[int, AllocationData] = {}
        self.current_tag: str = CaMemAllocator.default_tag
        self.allocator_and_pools: dict[str, Any] = {}
        self._sleep_backup_auto_mode: str | None = None

    def _resolve_sleep_backup_dir(self) -> tuple[str, str]:
        """Resolve backup directory and mode from registered vllm_ascend.envs settings."""
        raw = envs.VLLM_ASCEND_SLEEP_BACKUP_DIR
        if not raw:
            return "", "RAM"
        if raw.upper() != "AUTO":
            return raw, "EXPLICIT"

        local_dir = envs.VLLM_ASCEND_SLEEP_BACKUP_LOCAL_DIR or os.path.join(
            os.sep, "var", "tmp", f"vllm-ascend-camem-backup-{os.getuid()}"
        )
        os.makedirs(local_dir, mode=0o700, exist_ok=True)
        if self._sleep_backup_auto_mode is None:
            st = os.statvfs(local_dir)
            avail = st.f_bavail * st.f_frsize
            if avail >= _AUTO_ALL_NVME_MIN_FREE_BYTES:
                self._sleep_backup_auto_mode = "ALL_NVME"
            elif avail >= _AUTO_SPLIT_MIN_FREE_BYTES:
                self._sleep_backup_auto_mode = "SPLIT_NVME_RAM"
            else:
                self._sleep_backup_auto_mode = "FALLBACK"

        if self._sleep_backup_auto_mode == "ALL_NVME":
            return local_dir, "ALL_NVME"
        if self._sleep_backup_auto_mode == "SPLIT_NVME_RAM":
            if _local_card_idx() < _AUTO_SPLIT_NVME_CARDS:
                st_now = os.statvfs(local_dir)
                if st_now.f_bavail * st_now.f_frsize >= _AUTO_SPLIT_SAFETY_FLOOR_BYTES:
                    return local_dir, "SPLIT_NVME_RAM"
            return "", "SPLIT_NVME_RAM"

        fallback_root = envs.VLLM_ASCEND_SLEEP_BACKUP_FALLBACK_DIR
        if fallback_root:
            fallback_dir = os.path.join(fallback_root, socket.gethostname())
            os.makedirs(fallback_dir, exist_ok=True)
            return fallback_dir, "FALLBACK_DIR"
        return "", "FALLBACK_RAM"

    def python_malloc_callback(self, allocation_handle: HandleType) -> None:
        """
        Internal method to store the allocation data
        when memory is allocated in the memory pool."""
        py_d_mem = allocation_handle[2]
        self.pointer_to_data[py_d_mem] = AllocationData(allocation_handle, self.current_tag)
        return

    def python_free_callback(self, ptr: int) -> HandleType:
        """
        Internal method to look up the allocation data
        when memory is freed in the memory pool."""
        data = self.pointer_to_data.pop(ptr)
        if isinstance(data.cpu_backup_tensor, tuple) and data.cpu_backup_tensor[0] == _SLEEP_BACKUP_FILE_TAG:
            _unlink_quiet(data.cpu_backup_tensor[1])
            data.cpu_backup_tensor = None
        elif data.cpu_backup_tensor is not None:
            data.cpu_backup_tensor = None
        return data.handle

    def sleep(self, offload_tags: tuple[str, ...] | str | None = None) -> None:
        """
        Put the allocator in sleep mode.
        All data in the memory allocation with the specified tag will be
        offloaded to CPU memory (or chunked file backup when configured),
        and others will be discarded.
        :param offload_tags: The tags of the memory allocation that will be
            offloaded. The rest of the memory allocation will be discarded.
        """
        if offload_tags is None:
            # by default, allocated tensors are offloaded
            # when the allocator sleeps
            offload_tags = (CaMemAllocator.default_tag,)
        elif isinstance(offload_tags, str):
            offload_tags = (offload_tags,)

        assert isinstance(offload_tags, tuple)

        backup_dir, backup_mode = self._resolve_sleep_backup_dir()
        pin_memory = envs.VLLM_ASCEND_SLEEP_BACKUP_PIN_MEMORY
        offload_count = sum(1 for data in self.pointer_to_data.values() if data.tag in offload_tags)
        logger.info(
            "CaMem sleep (mode=%s dir=%s pin=%s): offloading %s/%s allocations (tags=%s)",
            backup_mode,
            backup_dir or "RAM",
            pin_memory,
            offload_count,
            len(self.pointer_to_data),
            offload_tags,
        )

        stage: torch.Tensor | None = None
        pid = os.getpid()
        if backup_dir:
            os.makedirs(backup_dir, exist_ok=True)

        ACL_MEMCPY_DEVICE_TO_HOST = 2
        io_ctx = _backup_io_slot(backup_dir) if backup_dir else contextlib.nullcontext()
        try:
            with io_ctx:
                for ptr, data in self.pointer_to_data.items():
                    if data.tag == CaMemAllocator.sleep_persistent_tag:
                        # This memory is not offloaded or released during sleep.
                        continue
                    handle = data.handle
                    if data.tag in offload_tags:
                        size_in_bytes = int(handle[1])
                        if backup_dir:
                            if stage is None:
                                stage = torch.empty(
                                    _SLEEP_BACKUP_CHUNK_BYTES, dtype=torch.uint8, device="cpu", pin_memory=False
                                )
                            fpath = os.path.join(backup_dir, f"pid{pid}_{ptr:x}_{size_in_bytes}.bin")
                            with open(fpath, "wb", buffering=0) as f:
                                fd = f.fileno()
                                offset = 0
                                while offset < size_in_bytes:
                                    n = min(_SLEEP_BACKUP_CHUNK_BYTES, size_in_bytes - offset)
                                    view = stage[:n]
                                    cpu_ptr = view.data_ptr()
                                    rc = memcpy(cpu_ptr, cpu_ptr + n * 2, ptr + offset, n, ACL_MEMCPY_DEVICE_TO_HOST)
                                    if rc not in (0, None):
                                        raise RuntimeError(f"acl.rt.memcpy D2H failed with code {rc}")
                                    mv = memoryview(view.numpy())
                                    written = 0
                                    while written < n:
                                        w = f.write(mv[written:])
                                        if not w or w <= 0:
                                            raise OSError(f"Short sleep backup write to {fpath} at offset {offset}")
                                        written += w
                                    os.fdatasync(fd)
                                    _fadvise_quiet(fd, offset, n, "POSIX_FADV_DONTNEED")
                                    offset += n
                                _fadvise_quiet(fd, 0, 0, "POSIX_FADV_DONTNEED")
                            data.cpu_backup_tensor = (_SLEEP_BACKUP_FILE_TAG, fpath, size_in_bytes)
                        else:
                            cpu_backup_tensor = torch.empty(
                                size_in_bytes, dtype=torch.uint8, device="cpu", pin_memory=pin_memory
                            )
                            cpu_ptr = cpu_backup_tensor.data_ptr()
                            dest_max = cpu_ptr + size_in_bytes * 2
                            rc = memcpy(cpu_ptr, dest_max, ptr, size_in_bytes, ACL_MEMCPY_DEVICE_TO_HOST)
                            if rc not in (0, None):
                                raise RuntimeError(f"acl.rt.memcpy D2H failed with code {rc}")
                            data.cpu_backup_tensor = cpu_backup_tensor
                    unmap_and_release(handle)
        finally:
            stage = None

        gc.collect()
        torch.npu.empty_cache()

    def wake_up(self, tags: list[str] | None = None) -> None:
        """
        Wake up the allocator from sleep mode.
        All data that is previously offloaded will be loaded back to NPU
        memory, and the rest of the data will have empty memory."""
        restore_count = sum(1 for data in self.pointer_to_data.values() if tags is None or data.tag in tags)
        logger.info(
            "CaMem wake_up: restoring %s/%s allocations (tags=%s)",
            restore_count,
            len(self.pointer_to_data),
            tags or "all",
        )
        file_dirs = {
            os.path.dirname(d.cpu_backup_tensor[1])
            for d in self.pointer_to_data.values()
            if isinstance(d.cpu_backup_tensor, tuple) and d.cpu_backup_tensor[0] == _SLEEP_BACKUP_FILE_TAG
        }
        io_dir = next(iter(file_dirs)) if file_dirs else ""
        io_ctx = _backup_io_slot(io_dir) if io_dir else contextlib.nullcontext()
        stage: torch.Tensor | None = None
        ACL_MEMCPY_HOST_TO_DEVICE = 1
        try:
            with io_ctx:
                for ptr, data in self.pointer_to_data.items():
                    if data.tag == CaMemAllocator.sleep_persistent_tag:
                        # It was never released in sleep(), so there is nothing to remap.
                        continue
                    if tags is None or data.tag in tags:
                        handle = data.handle
                        create_and_map(handle)
                        backup = data.cpu_backup_tensor
                        if isinstance(backup, tuple) and backup[0] == _SLEEP_BACKUP_FILE_TAG:
                            _, fpath, size_in_bytes = backup
                            if stage is None:
                                stage = torch.empty(
                                    _SLEEP_BACKUP_CHUNK_BYTES, dtype=torch.uint8, device="cpu", pin_memory=False
                                )
                            with open(fpath, "rb", buffering=0) as f:
                                fd = f.fileno()
                                _fadvise_quiet(fd, 0, 0, "POSIX_FADV_RANDOM")
                                offset = 0
                                while offset < size_in_bytes:
                                    n = min(_SLEEP_BACKUP_CHUNK_BYTES, size_in_bytes - offset)
                                    view = stage[:n]
                                    mv = memoryview(view.numpy())
                                    got = 0
                                    while got < n:
                                        r = f.readinto(mv[got:])
                                        if not r or r <= 0:
                                            raise OSError(f"Short sleep backup read from {fpath} at offset {offset}")
                                        got += r
                                    cpu_ptr = view.data_ptr()
                                    rc = memcpy(
                                        ptr + offset, ptr + offset + n * 2, cpu_ptr, n, ACL_MEMCPY_HOST_TO_DEVICE
                                    )
                                    if rc not in (0, None):
                                        raise RuntimeError(f"acl.rt.memcpy H2D failed with code {rc}")
                                    _fadvise_quiet(fd, offset, n, "POSIX_FADV_DONTNEED")
                                    offset += n
                                _fadvise_quiet(fd, 0, 0, "POSIX_FADV_DONTNEED")
                            _unlink_quiet(fpath)
                            data.cpu_backup_tensor = None
                        elif backup is not None:
                            size_in_bytes = backup.numel() * backup.element_size()
                            cpu_ptr = backup.data_ptr()
                            dest_max = ptr + size_in_bytes * 2
                            rc = memcpy(ptr, dest_max, cpu_ptr, size_in_bytes, ACL_MEMCPY_HOST_TO_DEVICE)
                            if rc not in (0, None):
                                raise RuntimeError(f"acl.rt.memcpy H2D failed with code {rc}")
                            data.cpu_backup_tensor = None
        finally:
            stage = None

    @contextmanager
    def use_allocation_tag(self, tag: str):
        """Temporarily override the tag assigned to new allocations."""
        old_tag = self.current_tag
        self.current_tag = tag
        try:
            yield
        finally:
            self.current_tag = old_tag

    @contextmanager
    def use_memory_pool(self, tag: str | None = None):
        """
        A context manager to use the memory pool.
        All memory allocation created inside the context will be allocated
        in the memory pool, and has the specified tag.
        :param tag: The tag of the memory allocation. If None, the default tag
            will be used.
        """
        if tag is None:
            tag = CaMemAllocator.default_tag

        assert isinstance(tag, str)

        old_tag = self.current_tag
        self.current_tag = tag
        with use_memory_pool_with_allocator(self.python_malloc_callback, self.python_free_callback) as data:
            # start to hit another PyTorch bug in PyTorch 2.6,
            # possibly because of gc-related issue w.r.t. the allocator and
            # the memory pool.
            # to avoid the issue, we keep a reference of the data.
            # see https://github.com/pytorch/pytorch/issues/146431 .
            self.allocator_and_pools[tag] = data
            yield
            # PyTorch's bug, calling torch.cuda.empty_cache() will error
            # when using pluggable allocator, see
            # https://github.com/pytorch/pytorch/issues/145168 .
            # if we have some memory allocated and then freed,
            # the memory will not be released.
            # right now it is fine, because we only use this allocator
            # during weight loading and kv cache creation, where we only
            # allocate memory.
            # TODO: we need to find a way to release the memory,
            # i.e. calling torch.cuda.empty_cache()
            self.current_tag = old_tag

    def get_current_usage(self) -> int:
        """
        Get the total number of bytes allocated in the memory pool.
        """
        sum_bytes: int = 0
        for ptr, data in self.pointer_to_data.items():
            handle = data.handle
            sum_bytes += handle[1]
        return sum_bytes
