"""共享权重的 RKNN context 池（ctypes 直调 librknnrt）。

背景：一个 RKNN context 的权重内存约 = 模型大小（336 桶 305MB、768 桶约 800MB）。
三核并行原本要 3 份权重，16GB 板子上很快撞墙（单进程 4 个 context 就打不开）。
librknnrt 的 `rknn_dup_context` 可以让新 context 共享源 context 的权重，只单独分配
运行时 buffer。实测 336 桶：3 个独立 context 需要 1013MB，共享只要 469MB（-54%），
吞吐完全一致（5.98 vs 5.95 rps），输出逐位相同（maxabs=0）。

注意 RKNN_FLAG_SHARE_WEIGHT_MEM(0x20) 走 rknn_init 时必须传 rknn_init_extend
并填 extend.ctx=源 context，否则报 -5；直接 dup 更简单，两条路等价（也都实测过）。

用法:
    pool = BucketPool("decoder_m336.rknn", 336, n=3)
    out = pool[0].run(t, x, tc, sc, g, mask)    # 每个线程固定用 pool[i]
    pool.release()
"""
import ctypes
import os

import numpy as np

LIB = "/usr/lib/librknnrt.so"
RKNN_TENSOR_FLOAT32 = 0
RKNN_TENSOR_FLOAT16 = 1
CORE_MASKS = (0x1, 0x2, 0x4)          # NPU_CORE_0 / _1 / _2
CORE_0_1_2 = 0x7                      # RKNN_NPU_CORE_0_1_2
CORE_ALL = 0xFFFF                     # RKNN_NPU_CORE_ALL（与头文件一致）
CORE_ALL_3 = CORE_0_1_2               # 旧名兼容；多 context 场景请显式用 CORE_MASKS

# ---- C 结构体（严格按 rknn_api.h 2.3.2 的字段顺序）----


class RknnInput(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint32), ("buf", ctypes.c_void_p),
                ("size", ctypes.c_uint32), ("pass_through", ctypes.c_uint8),
                ("type", ctypes.c_int), ("fmt", ctypes.c_int)]


class RknnOutput(ctypes.Structure):
    _fields_ = [("want_float", ctypes.c_uint8), ("is_prealloc", ctypes.c_uint8),
                ("index", ctypes.c_uint32), ("buf", ctypes.c_void_p),
                ("size", ctypes.c_uint32)]


class InOutNum(ctypes.Structure):
    _fields_ = [("n_input", ctypes.c_uint32), ("n_output", ctypes.c_uint32)]


class TensorAttr(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint32), ("n_dims", ctypes.c_uint32),
                ("dims", ctypes.c_uint32 * 16), ("name", ctypes.c_char * 256),
                ("n_elems", ctypes.c_uint32), ("size", ctypes.c_uint32),
                ("fmt", ctypes.c_int), ("type", ctypes.c_int),
                ("qnt_type", ctypes.c_int), ("fl", ctypes.c_int8),
                ("zp", ctypes.c_int32), ("scale", ctypes.c_float),
                ("w_stride", ctypes.c_uint32), ("size_with_stride", ctypes.c_uint32),
                ("pass_through", ctypes.c_uint8), ("h_stride", ctypes.c_uint32)]


def _bind(lib):
    lib.rknn_init.restype = ctypes.c_int
    lib.rknn_init.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p,
                              ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    lib.rknn_dup_context.restype = ctypes.c_int
    lib.rknn_dup_context.argtypes = [ctypes.POINTER(ctypes.c_uint64),
                                     ctypes.POINTER(ctypes.c_uint64)]
    lib.rknn_query.restype = ctypes.c_int
    lib.rknn_query.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    lib.rknn_inputs_set.restype = ctypes.c_int
    lib.rknn_inputs_set.argtypes = [ctypes.c_uint64, ctypes.c_uint32,
                                    ctypes.POINTER(RknnInput)]
    lib.rknn_run.restype = ctypes.c_int
    lib.rknn_run.argtypes = [ctypes.c_uint64, ctypes.c_void_p]
    lib.rknn_outputs_get.restype = ctypes.c_int
    lib.rknn_outputs_get.argtypes = [ctypes.c_uint64, ctypes.c_uint32,
                                     ctypes.POINTER(RknnOutput), ctypes.c_void_p]
    lib.rknn_outputs_release.restype = ctypes.c_int
    lib.rknn_outputs_release.argtypes = [ctypes.c_uint64, ctypes.c_uint32,
                                         ctypes.POINTER(RknnOutput)]
    lib.rknn_set_core_mask.restype = ctypes.c_int
    lib.rknn_set_core_mask.argtypes = [ctypes.c_uint64, ctypes.c_int]
    # 缺这条时 Python int 会被截断成 32 位（实测 0x123456789 -> 0x23456789），
    # 传错值就是野指针 destroy。当前调用侥幸传的是 c_uint64 实例，别依赖这个。
    lib.rknn_destroy.restype = ctypes.c_int
    lib.rknn_destroy.argtypes = [ctypes.c_uint64]
    return lib


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = _bind(ctypes.CDLL(LIB))
    return _lib


class SharedRKNN:
    """一个 RKNN context；primary 为空时自己加载模型，否则从 primary 复制（共享权重）。"""

    _keep = []          # 防止 model buffer 被回收

    def __init__(self, path=None, core_mask=CORE_ALL, primary=None, verbose=False,
                 zero_copy=True, flags=0):
        self.lib = lib()
        self.ctx = ctypes.c_uint64(0)
        self.path = path
        if primary is None:
            assert path, "primary 为空时必须给模型路径"
            if zero_copy:
                # size=0 表示 model 参数是文件路径，运行时自己 mmap，省掉 Python 侧拷贝
                r = self.lib.rknn_init(ctypes.byref(self.ctx),
                                       ctypes.cast(ctypes.c_char_p(path.encode()),
                                                   ctypes.c_void_p), 0, flags, None)
                if r != 0:      # 某些版本不吃这条路径，退回整块读入
                    size = os.path.getsize(path)
                    buf = ctypes.create_string_buffer(size)
                    with open(path, "rb") as f:
                        f.readinto(buf)
                    SharedRKNN._keep.append(buf)
                    self._buf = buf
                    r = self.lib.rknn_init(ctypes.byref(self.ctx), buf, size, flags, None)
            else:
                size = os.path.getsize(path)
                buf = ctypes.create_string_buffer(size)
                with open(path, "rb") as f:
                    if f.readinto(buf) != size:
                        raise IOError(f"读模型不完整: {path}")
                SharedRKNN._keep.append(buf)
                self._buf = buf
                r = self.lib.rknn_init(ctypes.byref(self.ctx), buf, size, flags, None)
            if r != 0:
                raise RuntimeError(f"rknn_init({path}) = {r}")
        else:
            r = self.lib.rknn_dup_context(ctypes.byref(ctypes.c_uint64(primary.ctx.value)),
                                          ctypes.byref(self.ctx))
            if r != 0:
                raise RuntimeError(f"rknn_dup_context = {r}")

        if core_mask is not None:
            r = self.lib.rknn_set_core_mask(self.ctx, core_mask)
            if r != 0:
                # 静默失败会让两个线程落同一个核，吞吐直接腰斩
                raise RuntimeError(f"rknn_set_core_mask(0x{core_mask:x}) = {r}")

        ion = InOutNum()
        self.lib.rknn_query(self.ctx, 0, ctypes.byref(ion), ctypes.sizeof(ion))
        self.n_in, self.n_out = ion.n_input, ion.n_output
        self.in_dims, self.out_dims = [], []
        for i in range(self.n_in):
            a = TensorAttr()
            a.index = i
            self.lib.rknn_query(self.ctx, 1, ctypes.byref(a), ctypes.sizeof(a))
            self.in_dims.append(list(a.dims)[:a.n_dims])
        for j in range(self.n_out):
            a = TensorAttr()
            a.index = j
            self.lib.rknn_query(self.ctx, 2, ctypes.byref(a), ctypes.sizeof(a))
            self.out_dims.append(list(a.dims)[:a.n_dims])

    def run(self, *arrays):
        lib_ = self.lib
        assert len(arrays) == self.n_in, f"需要 {self.n_in} 个输入，给了 {len(arrays)}"
        ins = (RknnInput * self.n_in)()
        keep = []          # 防止 ascontiguousarray 产生的临时数组被提前回收
        for i, a in enumerate(arrays):
            a = np.ascontiguousarray(a, dtype=np.float32)
            keep.append(a)
            ins[i].index = i
            ins[i].buf = a.ctypes.data_as(ctypes.c_void_p)
            ins[i].size = a.nbytes
            ins[i].pass_through = 0
            ins[i].type = RKNN_TENSOR_FLOAT32
            ins[i].fmt = 0
        r = lib_.rknn_inputs_set(self.ctx, self.n_in, ins)
        if r != 0:
            raise RuntimeError(f"rknn_inputs_set = {r}")
        del keep          # 通用 API 此时已把数据拷进 NPU 输入内存
        r = lib_.rknn_run(self.ctx, None)
        if r != 0:
            raise RuntimeError(f"rknn_run = {r}")
        outs = (RknnOutput * self.n_out)()
        for j in range(self.n_out):
            outs[j].index = j
            outs[j].want_float = 1
        r = lib_.rknn_outputs_get(self.ctx, self.n_out, outs, None)
        if r != 0:
            raise RuntimeError(f"rknn_outputs_get = {r}")
        res = []
        for j in range(self.n_out):
            n = outs[j].size // 4
            arr = np.ctypeslib.as_array(
                ctypes.cast(outs[j].buf, ctypes.POINTER(ctypes.c_float)),
                shape=(n,)).copy()
            d = self.out_dims[j]
            if d and int(np.prod(d)) == n:
                arr = arr.reshape(d)
            res.append(arr)
        lib_.rknn_outputs_release(self.ctx, self.n_out, outs)
        return res[0] if self.n_out == 1 else res

    def release(self):
        if not self.ctx.value:          # 幂等：重复 release 不会二次 destroy
            return
        try:
            r = self.lib.rknn_destroy(self.ctx)
            if r != 0:
                print(f"[rknn] destroy = {r} ({self.path})")
        finally:
            self.ctx = ctypes.c_uint64(0)


class BucketPool:
    """一个桶的 N 个 context，共享同一份权重，分别绑到不同 NPU 核。"""

    def __init__(self, path, size, n=3, cores=CORE_MASKS, verbose=True):
        self.path, self.size, self.n = path, size, n
        self.members = [SharedRKNN(path, cores[0] if cores else None)]
        for i in range(1, n):
            self.members.append(SharedRKNN(core_mask=cores[i % len(cores)] if cores else None,
                                           primary=self.members[0]))
        if verbose:
            print(f"[pool] {size} 桶: {n} 个 context 共享权重（1 主 + {n-1} dup）")

    def __getitem__(self, i):
        return self.members[i % self.n]

    def __len__(self):
        return self.n

    def release(self):
        for m in reversed(self.members):   # dup 先释放，主 context 最后
            m.release()
        self.members = []


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS"):
                return int(line.split()[1]) // 1024
    return -1
