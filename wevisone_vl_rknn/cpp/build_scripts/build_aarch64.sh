#!/bin/bash
# 【aarch64 交叉编译】wevisone_vl_rknn fork 版：源码=fork 树（refer 服务），外部依赖只读引用——
#   工具链/ORT/前端资产 ← web_vllm_cpp/，rknn/rkllm 头与库 ← web_vllm_rknn/rknn-llm/（均不写入）。
# 产物 output_cpp/：推板到 /home/pi/wevisone_refer/（不是线上 web_vllm_rknn！）。
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"            # wevisone_vl_rknn/cpp/
CPP_ROOT="$(cd "$HERE/.." && pwd)"                  # wevisone_vl_rknn/
FGCLIP="$(cd "$CPP_ROOT/.." && pwd)"                # FG-CLIP/
VLLM="$FGCLIP/web_vllm_cpp"                          # x86 版仓库（工具链/ORT/前端资产来源，只读）
RKLLM_REPO="$FGCLIP/web_vllm_rknn/rknn-llm"          # rknn/rkllm 头与库（只读引用，线上仓不许写）
RKNN_INC="$RKLLM_REPO/examples/multimodal_model_demo/deploy/3rdparty/librknnrt/Linux/librknn_api/include"
RKNN_LIB="$RKLLM_REPO/examples/multimodal_model_demo/deploy/3rdparty/librknnrt/Linux/librknn_api/aarch64"
RKLLM_INC="$RKLLM_REPO/rkllm-runtime/Linux/librkllm_api/include"
RKLLM_LIB="$RKLLM_REPO/rkllm-runtime/Linux/librkllm_api/aarch64"
ORT="$VLLM/third_party/onnxruntime-aarch64"
TCFILE="$VLLM/build_scripts/aarch64/aarch64-linux-gnu.toolchain.cmake"
BUILD="$HERE/build/aarch64"
DEPLOY="$CPP_ROOT/output_cpp"

for p in "$TCFILE" "$ORT/lib/libonnxruntime.so" "$RKNN_LIB/librknnrt.so" "$RKLLM_LIB/librkllmrt.so"; do
    [ -e "$p" ] || { echo "缺依赖：$p"; exit 1; }
done

if [ "${SKIP_CLEAN:-0}" != "1" ]; then
    echo "    清理旧构建：$BUILD"
    rm -rf "$BUILD"
fi

echo "==> 1/2 交叉编译 web_vllm_rknn（aarch64）"
cmake -S "$HERE" -B "$BUILD" \
    -DCMAKE_TOOLCHAIN_FILE="$TCFILE" \
    -DCMAKE_BUILD_TYPE=Release \
    -DRKNN_INC="$RKNN_INC" \
    -DRKNN_LIB_DIR="$RKNN_LIB" \
    -DRKLLM_INC="$RKLLM_INC" \
    -DRKLLM_LIB_DIR="$RKLLM_LIB" \
    -DORT_DIR="$ORT" \
    -DTHIRD_PARTY_DIR="$VLLM/third_party"
cmake --build "$BUILD" -j"$(nproc)"

echo "==> 2/2 组装 output_cpp/"
mkdir -p "$DEPLOY/lib" "$DEPLOY/static/static" "$DEPLOY/models/onnx"
cp -f "$BUILD/web_vllm_rknn" "$DEPLOY/web_vllm_rknn"
cp -f "$BUILD/bench_models" "$DEPLOY/bench_models"
[ -e "$HERE/../output_cpp/run_bench_rk.sh" ] && chmod +x "$HERE/../output_cpp/run_bench_rk.sh" || true
cp -a -f "$RKNN_LIB/librknnrt.so"* "$DEPLOY/lib/"
cp -a -f "$RKLLM_LIB/librkllmrt.so"* "$DEPLOY/lib/"
cp -a -f "$ORT"/lib/*.so* "$DEPLOY/lib/"
cp -a "$VLLM/static/." "$DEPLOY/static/static/"
cp -a "$VLLM/templates/"*.html "$DEPLOY/static/"
# rknn 特有页面（如 debug.html 调试捕获页，依赖本项目的 /api/debug 接口，不进共享模板）
cp -a "$HERE"/static/*.html "$DEPLOY/static/"
# 业务数据：设备上板后用板卡自己的 rules/devices 配置，这里带上作种子。
# -n（no-clobber）：只补不覆盖——曾因无 -n 把刚从板子拉回的线上 tasks/devices.json
# 冲成 x86 种子（2026-11 两次踩坑），种子语义必须 = 缺了才补。
cp -a -n "$VLLM/data/." "$DEPLOY/data/"
# YOLO / BGE：上板先用 ORT-CPU 跑（Phase 1 再转 RKNN）
[ -e "$VLLM/models/onnx/yolov8n-dyn.onnx" ] && cp -a "$VLLM/models/onnx/yolov8n-dyn.onnx" "$DEPLOY/models/onnx/" || true
[ -e "$VLLM/models/onnx/bge-small-zh.onnx" ] && cp -a "$VLLM/models/onnx/bge-small-zh.onnx" "$DEPLOY/models/onnx/" || true
# YOLO：RKNN 版（cpp/models/，由 tools/convert_yolo_rknn.py 生成）
for m in "$HERE"/models/*.rknn; do [ -e "$m" ] && cp -a "$m" "$DEPLOY/models/"; done

file "$DEPLOY/web_vllm_rknn" | grep -q "ARM aarch64" || { echo "产物架构不对！"; exit 1; }

# 依赖自检（qemu 可用时）
if [ -x /usr/bin/qemu-aarch64-static ]; then
    TC="$VLLM/third_party/aarch64-cross/root"
    miss=$(/usr/bin/qemu-aarch64-static -L "$TC" "$TC/lib/ld-linux-aarch64.so.1" \
        --list --library-path "$DEPLOY/lib" "$DEPLOY/web_vllm_rknn" 2>&1 | grep "not found" || true)
    [ -z "$miss" ] || { echo "缺依赖：$miss"; exit 1; }
    echo "    依赖自检通过（qemu ld.so --list）"
fi

echo "==> 完成：$DEPLOY"
