cmake_minimum_required(VERSION 3.18)
project(web_vllm_rknn_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---- 依赖路径（由 build_scripts/ 传入；默认指向仓库内 rknn-llm 与 web_vllm_cpp third_party） ----
# RKNN_INC / RKNN_LIB_DIR  : rknn_api.h 与 librknnrt.so
# RKLLM_INC / RKLLM_LIB_DIR: rkllm.h 与 librkllmrt.so
# ORT_DIR                  : ONNX Runtime 根目录（include/ + lib/，aarch64）
# THIRD_PARTY_DIR          : stb/httplib/json 头（复用 web_vllm_cpp/third_party）
set(RKNN_INC "" CACHE PATH "")
set(RKNN_LIB_DIR "" CACHE PATH "")
set(RKLLM_INC "" CACHE PATH "")
set(RKLLM_LIB_DIR "" CACHE PATH "")
set(ORT_DIR "" CACHE PATH "")
set(THIRD_PARTY_DIR "" CACHE PATH "")

# 三模型耗时基准（与在线服务同一套 env）
add_executable(bench_models
    src/bench_models.cpp
    src/config.cpp
    src/util.cpp
    src/frame.cpp
    src/detector.cpp
    src/text_embedder.cpp
    src/rknn_image_enc.cc
    src/vlm_describer.cpp
    src/attr_head.cpp
)

add_executable(web_vllm_rknn
    src/main.cpp
    src/config.cpp
    src/util.cpp
    src/json_store.cpp
    src/frame.cpp
    src/detector.cpp
    src/text_embedder.cpp
    src/rknn_image_enc.cc
    src/vlm_describer.cpp
    src/attr_head.cpp
    src/reranker.cpp
    src/fusion.cpp
    src/matcher.cpp
    src/stream_processor.cpp
    src/monitor.cpp
    src/image_embedder.cpp
    src/gallery.cpp
    src/search_service.cpp
    src/server.cpp
)

# W8A8 vs bf16 A/B 批量生成（scripts/eval/w8a8_ab/ 使用）
add_executable(ab_dump
    src/ab_dump.cpp
    src/config.cpp
    src/util.cpp
    src/frame.cpp
    src/rknn_image_enc.cc
    src/vlm_describer.cpp
    src/attr_head.cpp
)

# GENERATE 模式回调 logits 探针（融合裁判 logit 连续分可行性，12-29；板上停服务单跑）
add_executable(fusion_logit_probe
    tools/fusion_logit_probe.cpp
    src/config.cpp
    src/util.cpp
    src/frame.cpp
    src/rknn_image_enc.cc
)

# keep_history 两轮模式探针（描述轮+判定轮共享图像向量，见 tools 头注释）
add_executable(keep_history_probe
    tools/keep_history_probe.cpp
    src/config.cpp
    src/util.cpp
    src/frame.cpp
    src/rknn_image_enc.cc
)

find_package(Threads REQUIRED)

function(configure_app_target tgt)
target_include_directories(${tgt} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${THIRD_PARTY_DIR}
    ${RKNN_INC}
    ${RKLLM_INC}
    ${ORT_DIR}/include
)
target_link_directories(${tgt} PRIVATE
    ${RKNN_LIB_DIR}
    ${RKLLM_LIB_DIR}
    ${ORT_DIR}/lib
)
target_link_libraries(${tgt} PRIVATE
    rknnrt
    rkllmrt
    onnxruntime
    Threads::Threads
    ${CMAKE_DL_LIBS}
)
# 运行时优先从二进制同级的 lib/ 目录加载 .so
set_target_properties(${tgt} PROPERTIES
    BUILD_RPATH "$ORIGIN;$ORIGIN/../lib"
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib"
)
endfunction()

configure_app_target(web_vllm_rknn)
configure_app_target(bench_models)
configure_app_target(ab_dump)
configure_app_target(fusion_logit_probe)
configure_app_target(keep_history_probe)
