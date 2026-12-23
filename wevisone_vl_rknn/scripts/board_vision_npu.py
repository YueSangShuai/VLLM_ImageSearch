#!/usr/bin/env python3
"""板端（RK3588）视觉塔 RKNN NPU 前向（ctypes 直调 librknnrt，无 rknnlite）。
喂 NHWC uint8（与板端 C++ 一致，mean/std=0.5*255 已烘焙进 .rknn 出厂配置），
输出 float32 embedding 存 npy，供主机与 ONNX CPU 仿真对拍。

用法（板上）：python3 board_vision_npu.py <model.rknn> <pixel_nhwc_u8.npy> <out_npy> [lib]
  pixel_nhwc_u8.npy: (1,H,W,3) 或 (H,W,3) uint8
"""
import ctypes, sys
import numpy as np

u32 = ctypes.c_uint32


class RknnInput(ctypes.Structure):
    _fields_ = [("index", u32), ("buf", ctypes.c_void_p), ("size", u32),
                ("pass_through", ctypes.c_uint8), ("type", ctypes.c_int),
                ("fmt", ctypes.c_int)]


class RknnOutput(ctypes.Structure):
    _fields_ = [("want_float", ctypes.c_uint8), ("is_prealloc", ctypes.c_uint8),
                ("index", u32), ("buf", ctypes.c_void_p), ("size", u32)]


class InOutNum(ctypes.Structure):
    _fields_ = [("n_input", u32), ("n_output", u32),
                ("reserved", ctypes.c_uint8 * 60)]


class TensorAttr(ctypes.Structure):
    _fields_ = [("index", u32), ("n_dims", u32),
                ("dims", u32 * 16), ("name", ctypes.c_char * 256),
                ("n_elems", u32), ("size", u32), ("fmt", ctypes.c_int),
                ("type", ctypes.c_int), ("qnt_type", ctypes.c_int),
                ("fl", ctypes.c_int8), ("zp", ctypes.c_int32),
                ("scale", ctypes.c_float), ("w_stride", u32),
                ("size_with_stride", u32), ("pass_through", ctypes.c_uint8),
                ("h_stride", u32)]


def main():
    # deploy/board_pull_npu_emb.sh 按位置传 [lib] 作第 4 参；参不足时给明确用法而非裸 unpack。#62
    if len(sys.argv) < 4:
        raise SystemExit("用法: board_vision_npu.py <model.rknn> <pixel_nhwc_u8.npy> <out_npy> [lib]")
    model, px_path, out_npy = sys.argv[1:4]
    lib = sys.argv[4] if len(sys.argv) > 4 else "/home/web_vllm_rknn/lib/librknnrt.so"

    px = np.load(px_path)
    if px.ndim == 4:
        px = px[0]          # (1,H,W,3) NHWC batch → 去 batch；NCHW 会被下方 C 维校验挡下
    px = np.ascontiguousarray(px, dtype=np.uint8)
    # 只支持 NHWC：末维须为 3 通道。(H,W)/(3,H,W) 等错误布局在此拒绝，避免 h,w,c 解包错位
    # 或把 NCHW 当 NHWC 喂进去（喂进去后尺寸对不上只会得到静默错误的 embedding）。#60/#176
    if px.ndim != 3 or px.shape[2] != 3:
        raise SystemExit(f"输入需 (H,W,3) 或 (1,H,W,3) NHWC uint8，实得 shape={px.shape}"
                         f"（NCHW(3,H,W) 等布局不支持）")

    L = ctypes.CDLL(lib)
    ctx = ctypes.c_void_p()
    blob = open(model, "rb").read()
    buf = ctypes.create_string_buffer(blob, len(blob))
    rc = L.rknn_init(ctypes.byref(ctx), buf, u32(len(blob)), u32(0), None)
    assert rc == 0, f"rknn_init {rc}"

    # 可选第 5 参 core mask（rknn_api.h 枚举：0=AUTO, 7=CORE_0_1_2=bench 进程内同款）。
    # 多核 fp16 累加顺序不同 → emb 数值差异，测 bench vs 探针协议分叉是否与核数有关。
    if len(sys.argv) > 5:
        mask = int(sys.argv[5])
        if mask:
            rc = L.rknn_set_core_mask(ctx, ctypes.c_int(mask))
            assert rc == 0, f"rknn_set_core_mask {rc}"

    outs = None   # try/finally 里判空释放：init 成功后任一路径都要清 ctx/输出缓冲（#177）
    try:
        io = InOutNum()
        assert L.rknn_query(ctx, 0, ctypes.byref(io), ctypes.sizeof(io)) == 0
        print(f"inputs={io.n_input} outputs={io.n_output}")
        for i in range(io.n_input):
            a = TensorAttr(); a.index = i
            L.rknn_query(ctx, 1, ctypes.byref(a), ctypes.sizeof(a))
            print(f"  in[{i}] {a.name.decode()} dims={list(a.dims[:a.n_dims])} type={a.type} fmt={a.fmt}")
        for i in range(io.n_output):
            a = TensorAttr(); a.index = i
            L.rknn_query(ctx, 2, ctypes.byref(a), ctypes.sizeof(a))
            print(f"  out[{i}] {a.name.decode()} dims={list(a.dims[:a.n_dims])} type={a.type}")
        assert io.n_input == 1, f"expect 1 input (grid baked), got {io.n_input}"

        ins = (RknnInput * 1)()
        ins[0].index = 0
        ins[0].buf = px.ctypes.data_as(ctypes.c_void_p)
        ins[0].size = u32(px.nbytes)
        ins[0].pass_through = 0
        ins[0].type = 3          # RKNN_TENSOR_UINT8
        ins[0].fmt = 1           # RKNN_TENSOR_NHWC
        assert L.rknn_inputs_set(ctx, 1, ins) == 0, "inputs_set"
        assert L.rknn_run(ctx, None) == 0, "run"

        outs = (RknnOutput * io.n_output)()
        for j in range(io.n_output):
            outs[j].index = j
            outs[j].want_float = 1
            outs[j].is_prealloc = 0
        assert L.rknn_outputs_get(ctx, io.n_output, outs, None) == 0, "outputs_get"

        results = []
        for j in range(io.n_output):
            arr = np.ctypeslib.as_array(
                (ctypes.c_float * (outs[j].size // 4)).from_address(outs[j].buf)).copy()
            results.append(arr)
            print(f"  out[{j}] size={outs[j].size}B elems={arr.shape}")

        # 契约：本 npy 段数 = 视觉塔输出数(WeVisOne = 1 主 embedding + 3 deepstack = 4)，
        # 下游 bf16_logits_prefix/prec_ab/inject_npu_embed_* 均按 len(arr)==4 / arr[0..3] 解析。
        # n_output 若变动须与所有消费方同改；单输出存裸数组、多输出存 object-array。#61
        np.save(out_npy, results[0] if len(results) == 1 else results,
                allow_pickle=(len(results) > 1))
        print("saved", out_npy)
    finally:
        # 不用 assert 中断即泄漏：outputs_get 之后的 assert/异常也要 release+destroy，
        # 板端 6 图连跑时避免 NPU 缓冲/ctx 泄漏。#177
        if outs is not None:
            L.rknn_outputs_release(ctx, io.n_output, outs)
        L.rknn_destroy(ctx)


if __name__ == "__main__":
    main()
