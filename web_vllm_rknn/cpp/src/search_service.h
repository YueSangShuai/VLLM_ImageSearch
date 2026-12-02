#pragma once
// 文搜图检索服务（仿 web_text2img_rknn/search_service，查询路径零 NPU）：
//   查询：text → 生产 TextEmbedder（不加 BGE 前缀，对齐训练 doc 空间）
//         → ImageEmbedder::applyTextProj → gallery 点积 topk
//   建库：后台线程延迟 30s 启动（错开 rkllm 初始化竞态），首轮全量、之后按
//         SEARCH_SCAN_INTERVAL_SEC 周期增量；每轮 ≤SEARCH_BUILD_BATCH 张、
//         每张间 SEARCH_BUILD_SLEEP_MS 让出 NPU；与 describe() 抢 mu_ 只慢不错。
#include "config.h"
#include "gallery.h"
#include "image_embedder.h"
#include "text_embedder.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <string>
#include <thread>
#include <vector>

class SearchService {
public:
    // describer/embedder 借 Monitor 单例；VPROJ_HEAD_PATH 缺失时 ready()=false（仅降级）
    SearchService(VlmDescriber * describer, TextEmbedder * embedder, const Config & cfg);
    ~SearchService();

    bool ready() const;                       // vproj 头 + 视觉塔 + 文本塔可用
    void start();
    void stop();

    void triggerBuild();                      // 唤醒扫描 + 本轮改为全量补建 + 结束触发 compact
    bool building() const { return building_; }

    std::vector<std::pair<std::string, float>> search(const std::string & text, int topk,
                                                       double min_score = 0.0);

    nlohmann::json statusJson() const;

private:
    void loop();

    Config cfg_;
    TextEmbedder * embedder_;
    ImageEmbedder img_;
    Gallery gallery_;
    std::thread th_;
    std::atomic<bool> running_{false}, building_{false}, wake_{false}, rebuild_{false};
};
