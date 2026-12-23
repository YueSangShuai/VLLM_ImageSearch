#pragma once
// 布控 referring（WeVisOne，wevisone_vl_rknn/test.md 12-22 阶段 0 定稿）：
//   POST 布控文本 → 后台任务逐张遍历 GALLERY_DIRS 图像，describe(VLM_REFER_PROMPT)
//   出四坐标框=命中 / <box>none</box>=剔除 / 非 4n 坐标=截断（记 truncated 不判命中）。
//   结果按文本持久化 <data_dir>/refer_results/<净化名>-<hash>.json（file→{mtime,
//   verdict,boxes}），同文本再次 POST 只增量扫新图/变更图（仿 Gallery 增量建库）。
// 单任务串行（NPU 独占，describe 内部持 npuGate 锁，与线上告警链只慢不错）。
// 复核三段式（描述→BGE→rerank）路线待数据定案（EN 描述×中文布控 cos 实测不可用，
// 见 test.md 12-22），请求体 review=true 暂由 server 侧回 501。
#include "config.h"
#include "vlm_describer.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class ReferService {
public:
    ReferService(VlmDescriber * describer, const Config & cfg);
    ~ReferService();
    ReferService(const ReferService &) = delete;
    ReferService & operator=(const ReferService &) = delete;

    bool ready() const { return describer_ != nullptr && describer_->ok(); }
    bool running() const { return running_.load(); }

    // 起扫描任务。同文本正在扫 → false（调用方回 409）。
    bool start(const std::string & text);
    void stop();

    nlohmann::json statusJson() const;   // text/running/done/total/counts
    // 某文本的逐图结果（空 text = 当前/最近一次）。file 为 "tag/rel"，
    // url 拼接与 /api/search 同口径（safe_relpath + url_prefix）在 server 侧做。
    nlohmann::json resultsJson(const std::string & text) const;
    nlohmann::json textsJson() const;    // 已有结果的布控文本列表

private:
    void loop(std::string text);
    std::string resultPath(const std::string & text) const;    // 含落盘目录
    void loadResultsLocked(const std::string & text);
    void saveResultsLocked() const;

    VlmDescriber * describer_;
    Config cfg_;
    std::thread th_;
    std::atomic<bool> running_{false}, stop_{false};

    mutable std::mutex mu_;              // 保护以下任务态与结果
    std::string text_, results_path_;
    nlohmann::json results_ = nlohmann::json::object();  // file → entry
    int done_ = 0, total_ = 0;
    int64_t started_ms_ = 0, finished_ms_ = 0;
};
