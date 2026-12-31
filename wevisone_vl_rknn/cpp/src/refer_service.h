#pragma once
// 布控 referring（WeVisOne，wevisone_vl_rknn/test.md 12-22 阶段 0 定稿）：
//   POST 布控文本 → 后台任务逐张遍历 GALLERY_DIRS 图像，describe(VLM_REFER_PROMPT)
//   出四坐标框=命中 / <box>none</box>=剔除 / 非 4n 坐标=截断（记 truncated 不判命中）。
//   结果按文本持久化 <data_dir>/refer_results/<净化名>-<hash>.json（file→{mtime,
//   verdict,boxes}），同文本再次 POST 只增量扫新图/变更图（仿 Gallery 增量建库）。
// 单任务串行（NPU 独占，describe 内部持 npuGate 锁，与线上告警链只慢不错）。
// 核验（review）按规则配置（算法布控页每条规则的「开启核验」开关，rules.json/
// tasks.json 字段 review_enabled）：布控文本命中某条 enabled+review_enabled 的规则
// （规则名或正样本文本任一行 == 布控文本）→ 命中图再走 描述→BGE 初筛→(rerank_threshold>0 时)
// Reranker 复筛，阈值沿用规则字段；未开启核验的规则 referring 命中即返回。
// BGE 输入=英文描述（WeVisOne 描述 prompt），正样本请与描述同语种（表单示例即英文
// 正样本）；EN 描述×中文文本 cos 不可用的实测记录见 test.md 12-22。
#include "config.h"
#include "reranker.h"
#include "text_embedder.h"
#include "vlm_describer.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class ReferService {
public:
    ReferService(VlmDescriber * describer, TextEmbedder * embedder,
                 Reranker * reranker, const Config & cfg);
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
    // 规则清单（tasks[].rules[] 打平，口径=web_vllm_rknn「规则随任务走」）：
    // 每条附该文本已有扫描概况（读持久化结果文件），前端据此显示进度徽标。
    nlohmann::json rulesJson() const;
    // 规则 id → 布控文本（规则须存在且 enabled）。找不到/禁用 → 空串。
    std::string ruleText(const std::string & rule_id, bool * enabled_out = nullptr) const;
    // 布控文本对应的核验规则（enabled && review_enabled 且 规则名/正样本文本命中）；
    // 无则 null。server 侧用于 review 请求的前置校验与响应回显。
    nlohmann::json findReviewRule(const std::string & text) const;

private:
    void loop(std::string text);
    std::string resultPath(const std::string & text) const;    // 含落盘目录
    void loadResultsLocked(const std::string & text);
    void saveResultsLocked() const;

    VlmDescriber * describer_;
    TextEmbedder * embedder_;    // 核验 BGE 初筛（ONNX CPU，不过 npuGate）
    Reranker * reranker_;        // 复筛，null/!ok/rerank_threshold=0 时跳过
    Config cfg_;
    std::thread th_;
    std::atomic<bool> running_{false}, stop_{false};

    mutable std::mutex mu_;              // 保护以下任务态与结果
    std::string text_, results_path_;
    nlohmann::json results_ = nlohmann::json::object();  // file → entry
    int done_ = 0, total_ = 0;
    int64_t started_ms_ = 0, finished_ms_ = 0;
    // 当前任务的核验配置（start 时按文本查规则；json null=不核验）
    nlohmann::json review_ = nlohmann::json();
    std::vector<float> review_pos_emb_;      // 正样本向量（行优先，行宽=dim）
    size_t review_pos_dim_ = 0;
    std::vector<std::string> review_positives_;
    double review_bge_thr_ = 0.5, review_rerank_thr_ = 0;
};
