#include "search_service.h"

#include <algorithm>
#include <chrono>
#include <cstdio>

using json = nlohmann::json;

namespace {
// GALLERY_DIRS（逗号分隔，相对 data_dir 的目录名）→ Gallery 根列表；tag=目录名，
// 与 server 现有 /data/<目录名>/... 静态路由一一对应
std::vector<Gallery::Root> makeRoots(const Config & cfg) {
    std::vector<Gallery::Root> roots;
    std::string s = cfg.gallery_dirs;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        std::string tag = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        while (!tag.empty() && tag.front() == ' ') tag.erase(tag.begin());
        while (!tag.empty() && tag.back() == ' ') tag.pop_back();
        if (!tag.empty() && tag.find("..") == std::string::npos)
            roots.push_back({tag, cfg.data_dir + "/" + tag});
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return roots;
}
}  // namespace

SearchService::SearchService(VlmDescriber * describer, TextEmbedder * embedder,
                             const Config & cfg)
    : cfg_(cfg), embedder_(embedder), img_(describer, cfg.vproj_head_path),
      gallery_(makeRoots(cfg), cfg.gallery_cache_dir) {}

SearchService::~SearchService() { stop(); }

bool SearchService::ready() const {
    return img_.ready() && embedder_ != nullptr;
}

void SearchService::start() {
    if (running_.exchange(true)) return;
    th_ = std::thread([this] { loop(); });
}

void SearchService::stop() {
    running_ = false;
    wake_ = true;
    if (th_.joinable()) th_.join();
}

void SearchService::triggerBuild() {
    rebuild_ = true;
    wake_ = true;
}

std::vector<std::pair<std::string, float>> SearchService::search(const std::string & text,
                                                                 int topk, double min_score) {
    if (!ready() || text.empty()) return {};
    // 训练把图像对齐的是 BGE doc 空间：query 不加官方前缀（加前缀 t2i R@1 腰斩，
    // 见 vit_align/README）；cfg.search_query_prefix 默认空，留作板端 A/B 逃生门。
    std::vector<float> q = embedder_->encode({text}, cfg_.search_query_prefix);
    img_.applyTextProj(q);   // 轻投影 Wt·x+bt 再 L2（text_proj 关闭时为空操作）
    return gallery_.search(q, topk, min_score);
}

json SearchService::statusJson() const {
    json j;
    j["enabled"] = true;
    j["ready"] = ready();
    j["building"] = building_.load();
    j["gallery_size"] = gallery_.size();
    j["gallery_total"] = gallery_.total();
    j["dim"] = gallery_.dim();
    return j;
}

void SearchService::loop() {
    // 启动延迟 30s：错开开机期 rkllm/YOLO 初始化与首轮检测高峰
    for (int i = 0; i < 300 && running_; i++)
        std::this_thread::sleep_for(std::chrono::milliseconds(100));

    while (running_) {
        bool rb = rebuild_.exchange(false);
        wake_ = false;
        int batch = rb ? 0 : cfg_.search_build_batch;   // 0 = 不限（全量补建）
        building_ = true;
        int n = 0;
        try {
            n = gallery_.sync(
                [this](const std::string & p) { return img_.embedFile(p); },
                batch, cfg_.search_build_sleep_ms);
        } catch (const std::exception & e) {
            fprintf(stderr, "search 建库轮异常: %s\n", e.what());
        }
        // 手动 rebuild 或墓碑超 30% 时回收磁盘/内存
        if (rb || gallery_.dead() * 10 > std::max(gallery_.total(), 1) * 3)
            gallery_.compact();
        building_ = false;

        if (n > 0 && !rb) continue;   // 本轮触顶 → 马上补下一轮（batch/sleep 自带节流）

        // 空闲等待：到下一周期或被 wake（rebuild 请求 / stop）叫醒
        int64_t ticks = (int64_t)cfg_.search_scan_interval_sec * 10;
        for (int64_t i = 0; i < ticks && running_ && !wake_; i++)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
}
