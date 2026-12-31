#include "refer_service.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <regex>
#include <sstream>
#include <stdexcept>

#include "json_store.h"

using json = nlohmann::json;

namespace {

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int64_t file_mtime(const std::string & path) {
    std::error_code ec;
    auto t = std::filesystem::last_write_time(path, ec);
    if (ec) return 0;
    auto s = t.time_since_epoch();
    return std::chrono::duration_cast<std::chrono::seconds>(s).count();
}

// GALLERY_DIRS（逗号分隔，相对 data_dir）→ 根列表；与 search_service makeRoots 同口径
std::vector<std::pair<std::string, std::string>> referRoots(const Config & cfg) {
    std::vector<std::pair<std::string, std::string>> roots;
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

bool is_image(const std::string & name) {
    auto dot = name.find_last_of('.');
    if (dot == std::string::npos) return false;
    std::string ext = name.substr(dot + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == "jpg" || ext == "jpeg" || ext == "png";
}

// WeVisOne referring 输出判定（口径=主机 scripts/parse_referring.py，板端真相轮
// 20/20 验证过的形态：<ref>…</ref><box><x1><y1><x2><y2>[,…]</box> 或 <box>none</box>）
struct ReferVerdict {
    std::string kind;                     // hit / none / truncated / empty / garbage
    std::vector<std::array<int, 4>> boxes;
};

ReferVerdict parseRefer(const std::string & txt) {
    ReferVerdict v;
    static const std::regex NUM("<(\\d+)>");
    static const std::regex SEP("[,，]|</?box>|</?point>|</ref>|<ref>[^<]*</ref>|<OBJ>|<box>");
    if (txt.empty()) { v.kind = "empty"; return v; }

    std::vector<int> nums;
    for (auto it = std::sregex_iterator(txt.begin(), txt.end(), NUM);
         it != std::sregex_iterator(); ++it)
        nums.push_back(std::stoi((*it)[1].str()));

    std::string low = txt;
    std::transform(low.begin(), low.end(), low.begin(), ::tolower);
    if (nums.empty() &&
        (std::regex_search(low, std::regex("<box>\\s*none\\s*</box>")) ||
         std::regex_search(low, std::regex("^none\\.?$")))) {
        v.kind = "none";
        return v;
    }

    std::string flat = std::regex_replace(txt, SEP, "\n");
    bool truncated = false;
    std::istringstream ss(flat);
    std::string line;
    while (std::getline(ss, line)) {
        std::array<int, 4> b{};
        int n = 0;
        for (auto it = std::sregex_iterator(line.begin(), line.end(), NUM);
             it != std::sregex_iterator(); ++it) {
            if (n < 4) b[n] = std::stoi((*it)[1].str());
            n++;
        }
        if (n == 4) {
            v.boxes.push_back(b);
        } else if (n == 2 || n == 3) {
            truncated = true;                 // box→point 截断老病，别当命中
        } else if (n > 4) {
            truncated = true;
        }
    }
    if (!nums.empty() && nums.size() % 4 != 0) truncated = true;

    if (truncated) v.kind = "truncated";
    else if (!v.boxes.empty()) v.kind = "hit";
    else v.kind = "garbage";
    return v;
}

// 文本 → 安全文件名（保留 ASCII 字母数字/_-，其余压成 _；附哈希防碰撞）
std::string safeName(const std::string & text) {
    std::string out;
    for (char c : text) {
        bool keep = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                    (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (keep || out.empty() || out.back() != '_') out.push_back(keep ? c : '_');
    }
    if (out.size() > 40) out.resize(40);
    std::ostringstream hash;
    hash << std::hex << std::hash<std::string>{}(text);
    return out + "-" + hash.str() + ".json";
}

double round4(double v) { return std::round(v * 10000.0) / 10000.0; }

std::string trimStr(const std::string & s) {
    size_t b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    size_t e = s.find_last_not_of(" \t\r\n");
    return s.substr(b, e - b + 1);
}

}  // namespace

json ReferService::findReviewRule(const std::string & text) const {
    // 规则=算法布控页 tasks[].rules[]。命中口径（精确串比，trim 后）：
    // 规则名 == 布控文本，或正样本文本任一行 == 布控文本。
    // review_enabled 未设视为 false（核验是 opt-in，存量规则零变化）。
    for (auto & task : load_json_array(g_paths->tasks_file)) {
        if (!task.is_object() || !task.contains("rules") || !task["rules"].is_array())
            continue;
        for (auto & rule : task["rules"]) {
            if (!rule.is_object()) continue;
            if (rule.value("enabled", true) == false) continue;
            if (rule.value("review_enabled", false) != true) continue;
            bool matched = trimStr(rule.value("name", "")) == trimStr(text);
            json pos = rule.contains("positive") ? rule["positive"] : json::array();
            if (!matched && pos.is_array())
                for (auto & p : pos)
                    if (p.is_string() && trimStr(p.get<std::string>()) == trimStr(text))
                        { matched = true; break; }
            if (!matched) continue;
            json out;
            out["rule_name"] = rule.value("name", "");
            out["task_name"] = task.value("name", "");
            out["threshold"] = rule.contains("threshold") && rule["threshold"].is_number()
                                   ? rule["threshold"].get<double>() : 0.5;
            out["rerank_threshold"] =
                rule.contains("rerank_threshold") && rule["rerank_threshold"].is_number()
                    ? rule["rerank_threshold"].get<double>() : 0.0;
            out["positive"] = pos.is_array() ? pos : json::array();
            return out;
        }
    }
    return json();
}

ReferService::ReferService(VlmDescriber * describer, TextEmbedder * embedder,
                           Reranker * reranker, const Config & cfg)
    : describer_(describer), embedder_(embedder), reranker_(reranker), cfg_(cfg) {}

ReferService::~ReferService() { stop(); }

std::string ReferService::resultPath(const std::string & text) const {
    return cfg_.data_dir + "/refer_results/" + safeName(text);
}

void ReferService::loadResultsLocked(const std::string & text) {
    results_ = json::object();
    results_path_ = resultPath(text);
    std::ifstream f(results_path_);
    if (!f) return;
    try {
        json j = json::parse(f);
        if (j.is_object() && j.contains("files") && j["files"].is_object())
            results_ = j["files"];
    } catch (...) {
        results_ = json::object();       // 坏文件当空结果重扫，不炸任务
    }
}

void ReferService::saveResultsLocked() const {
    std::error_code ec;
    std::filesystem::create_directories(cfg_.data_dir + "/refer_results", ec);
    json j;
    j["text"] = text_;
    j["prompt_template"] = cfg_.refer_prompt;
    j["updated_ms"] = now_ms();
    if (!review_.is_null()) j["review"] = review_;   // 核验配置留痕（规则名/阈值）
    j["files"] = results_;
    std::string tmp = results_path_ + ".tmp";
    {
        std::ofstream f(tmp);
        if (!f) return;
        f << j.dump();
    }
    std::filesystem::rename(tmp, results_path_, ec);   // 原子替换（同目录）
}

bool ReferService::start(const std::string & text) {
    // 核验配置按文本查规则（tasks.json）。正样本编码（ONNX CPU，短文本毫秒级）
    // 放锁外；查不到规则/无正样本 → 不核验，行为与旧版一致。
    json review = findReviewRule(text);
    std::vector<float> pos_emb;
    std::vector<std::string> positives;
    size_t pos_dim = 0;
    double bge_thr = 0.5, rerank_thr = 0;
    if (!review.is_null() && embedder_) {
        if (review.contains("positive") && review["positive"].is_array())
            for (auto & p : review["positive"])
                if (p.is_string() && !trimStr(p.get<std::string>()).empty())
                    positives.push_back(p.get<std::string>());
        if (positives.empty()) {
            review = json();
        } else {
            pos_emb = embedder_->encode(positives);
            pos_dim = (size_t)embedder_->dim();
            bge_thr = review.value("threshold", 0.5);
            rerank_thr = review.value("rerank_threshold", 0.0);
        }
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (running_.load()) return false;
    // 上一任务自然跑完后 loop 只置 running_=false，th_ 仍 joinable；
    // 此时直接覆盖 th_ 会触发 ~thread terminate（板上二次 POST 实测复现）。
    if (th_.joinable()) th_.join();
    review_ = std::move(review);
    review_pos_emb_ = std::move(pos_emb);
    review_positives_ = std::move(positives);
    review_pos_dim_ = pos_dim;
    review_bge_thr_ = bge_thr;
    review_rerank_thr_ = rerank_thr;
    text_ = text;
    loadResultsLocked(text);
    done_ = 0;
    total_ = 0;
    started_ms_ = now_ms();
    finished_ms_ = 0;
    stop_ = false;
    running_ = true;
    th_ = std::thread([this, text] { loop(text); });
    return true;
}

void ReferService::stop() {
    stop_ = true;
    running_ = false;
    if (th_.joinable()) th_.join();
}

void ReferService::loop(std::string text) {
    // 收集全部候选图（排序保证轮间顺序稳定，增量跳过才有意义）
    std::vector<std::pair<std::string, std::string>> files;  // (tag/rel, abs)
    for (auto & [tag, dir] : referRoots(cfg_)) {
        std::error_code ec;
        if (!std::filesystem::is_directory(dir, ec)) continue;
        for (auto & p : std::filesystem::recursive_directory_iterator(dir, ec)) {
            if (!p.is_regular_file()) continue;
            std::string name = p.path().filename().string();
            if (!is_image(name)) continue;
            files.push_back({tag + "/" +
                                 std::filesystem::relative(p.path(), dir).string(),
                             p.path().string()});
        }
    }
    std::sort(files.begin(), files.end());
    {
        std::lock_guard<std::mutex> lk(mu_);
        total_ = (int)files.size();
    }

    // 核验上下文快照（start 已按文本查规则并编码正样本；循环内少持锁）
    bool review_on = false;
    double bge_thr = 0.5, rerank_thr = 0;
    std::vector<float> pos_emb;
    std::vector<std::string> positives;
    size_t pos_dim = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        review_on = !review_.is_null();
        bge_thr = review_bge_thr_; rerank_thr = review_rerank_thr_;
        pos_emb = review_pos_emb_; pos_dim = review_pos_dim_; positives = review_positives_;
    }

    int since_save = 0;
    for (auto & [rel, abs] : files) {
        if (stop_.load() || !running_.load()) break;
        int64_t mt = file_mtime(abs);
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = results_.find(rel);
            if (it != results_.end() && it->value("mtime", (int64_t)-1) == mt) {
                done_++;                       // 已扫且未变更：增量跳过（Gallery 同法）
                continue;
            }
        }

        ReferVerdict v;
        std::string out;
        json rv;                       // 核验字段（描述/BGE/rerank），并入 entry
        try {
            std::ifstream f(abs, std::ios::binary);
            if (!f) throw std::runtime_error("read fail");
            std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                                       std::istreambuf_iterator<char>());
            ImageRGB img;
            if (!decode_jpeg(bytes, img)) throw std::runtime_error("decode fail");

            std::string prompt = cfg_.refer_prompt;
            auto pos = prompt.find("%s");
            if (pos == std::string::npos)
                prompt = prompt + " " + text;               // 模板忘带 %s 时兜底追加
            else
                prompt.replace(pos, 2, text);               // 手工替换，text 不吃格式符

            out = describer_->describe(img, prompt, cfg_.refer_max_new_tokens,
                                       cfg_.vlm_temperature, cfg_.vlm_repetition_penalty);
            v = parseRefer(out);

            // 核验（review）：开启后命中图再走 描述→BGE 初筛→(阈值>0 时)Reranker 复筛，
            // 语义/放行策略照 matcher.cpp:395-413（rerank p<0 故障放行；核验自身异常
            // 不改判，只记 review_error）。不过关 → verdict 降为 review_rejected（框保留）。
            if (v.kind == "hit" && review_on && pos_dim && !pos_emb.empty()) {
                rv["review"] = "pending";
                try {
                    std::string desc = describer_->describe(
                        img, cfg_.description_prompt, cfg_.vlm_max_new_tokens,
                        cfg_.vlm_temperature, cfg_.vlm_repetition_penalty);
                    rv["desc"] = desc.size() > 240 ? desc.substr(0, 240) : desc;
                    std::vector<float> dv = embedder_->encode_one(desc);
                    double best = -1e30;
                    size_t best_r = 0, rows = pos_emb.size() / pos_dim;
                    size_t n = std::min(pos_dim, dv.size());
                    for (size_t r = 0; r < rows; r++) {
                        const float * row = pos_emb.data() + r * pos_dim;
                        double s = 0;
                        for (size_t k = 0; k < n; k++) s += row[k] * dv[k];
                        if (s > best) { best = s; best_r = r; }
                    }
                    rv["bge_score"] = round4(best);
                    rv["bge_threshold"] = bge_thr;
                    bool pass = best >= bge_thr;
                    if (pass && rerank_thr > 0 && reranker_ && reranker_->ok() &&
                        best_r < positives.size()) {
                        std::lock_guard<std::mutex> npu_lk(describer_->npuGate());
                        double p = reranker_->rerank(positives[best_r], desc);
                        if (p >= 0) {           // p<0 = rkllm 失败：放行不阻断
                            rv["rerank_score"] = round4(p);
                            rv["rerank_threshold"] = rerank_thr;
                            if (p < rerank_thr) pass = false;
                        }
                    }
                    rv["review"] = pass ? "passed" : "rejected";
                    if (!pass) v.kind = "review_rejected";
                } catch (const std::exception & e) {
                    rv["review"] = "error";
                    rv["review_error"] = e.what();
                }
            }
        } catch (const std::exception & e) {
            v.kind = "error";
            out = e.what();
        }

        json entry;
        entry["mtime"] = mt;
        entry["verdict"] = v.kind;
        entry["boxes"] = json::array();
        for (auto & b : v.boxes)
            entry["boxes"].push_back({b[0], b[1], b[2], b[3]});
        entry["out"] = out.size() > 240 ? out.substr(0, 240) : out;
        if (!rv.is_null()) entry.update(rv);
        {
            std::lock_guard<std::mutex> lk(mu_);
            results_[rel] = std::move(entry);
            done_++;
            if (++since_save >= 20) { saveResultsLocked(); since_save = 0; }
        }
        if (cfg_.refer_scan_sleep_ms > 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.refer_scan_sleep_ms));
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        saveResultsLocked();
        finished_ms_ = now_ms();
    }
    running_ = false;
}

json ReferService::statusJson() const {
    json counts = json::object();
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto & [file, e] : results_.items()) {
            std::string k = e.value("verdict", "unknown");
            counts[k] = counts.value(k, 0) + 1;
        }
    }
    json j;
    j["running"] = running_.load();
    j["ready"] = ready();
    {
        std::lock_guard<std::mutex> lk(mu_);
        j["text"] = text_;
        j["done"] = done_;
        j["total"] = total_;
        j["counts"] = counts;
    }
    j["elapsed_ms"] = ((finished_ms_ > 0 ? finished_ms_ : now_ms()) - started_ms_);
    j["prompt_template"] = cfg_.refer_prompt;
    {
        std::lock_guard<std::mutex> lk(mu_);
        j["review"] = review_;             // null=该文本未开启核验
    }
    return j;
}

json ReferService::resultsJson(const std::string & text) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string want = text.empty() ? text_ : text;
    json files = results_;
    // 查的是历史文本且当前无其结果 → 现读磁盘（任务在跑时不覆盖内存态）
    if (want != text_ && !files.size() && !running_.load()) {
        std::ifstream f(resultPath(want));
        if (f) {
            try {
                json j = json::parse(f);
                if (j.contains("files")) files = j["files"];
            } catch (...) {}
        }
    }
    return json{{"text", want}, {"running", running_.load()}, {"files", files}};
}

json ReferService::textsJson() const {
    json out = json::array();
    std::error_code ec;
    std::string dir = cfg_.data_dir + "/refer_results";
    if (!std::filesystem::is_directory(dir, ec)) return out;
    for (auto & p : std::filesystem::directory_iterator(dir, ec)) {
        if (p.path().extension() != ".json") continue;
        std::ifstream f(p.path());
        if (!f) continue;
        try {
            json j = json::parse(f);
            int hits = 0, total = 0;
            if (j.contains("files"))
                for (auto & [k, e] : j["files"].items()) {
                    total++;
                    if (e.value("verdict", "") == "hit") hits++;
                }
            out.push_back({{"text", j.value("text", "")},
                           {"hits", hits}, {"total", total},
                           {"updated_ms", j.value("updated_ms", (int64_t)0)}});
        } catch (...) {}
    }
    std::sort(out.begin(), out.end(), [](const json & a, const json & b) {
        return a.value("updated_ms", (int64_t)0) > b.value("updated_ms", (int64_t)0);
    });
    return out;
}

std::string ReferService::ruleText(const std::string & rule_id, bool * enabled_out) const {
    for (auto & task : load_json_array(g_paths->tasks_file)) {
        if (!task.is_object() || !task.contains("rules") || !task["rules"].is_array())
            continue;
        for (auto & rule : task["rules"]) {
            if (!rule.is_object() || rule.value("id", "") != rule_id) continue;
            if (enabled_out) *enabled_out = rule.value("enabled", true);
            return rule.value("name", "");
        }
    }
    return "";
}

json ReferService::rulesJson() const {
    json out = json::array();
    for (auto & task : load_json_array(g_paths->tasks_file)) {
        if (!task.is_object() || !task.contains("rules") || !task["rules"].is_array())
            continue;
        for (auto & rule : task["rules"]) {
            if (!rule.is_object()) continue;
            std::string name = rule.value("name", "");
            json item;
            item["rule_id"] = rule.value("id", "");
            item["text"] = name;
            item["enabled"] = rule.value("enabled", true);
            item["review_enabled"] = rule.value("review_enabled", false);
            item["task_id"] = task.value("id", "");
            item["task_name"] = task.value("name", "");
            // 该文本已有扫描概况 → 读持久化结果文件（无文件=没扫过）
            json scan = json::object();
            std::ifstream f(resultPath(name));
            if (f) {
                try {
                    json j = json::parse(f);
                    int hits = 0, rej = 0, total = 0;
                    if (j.contains("files") && j["files"].is_object())
                        for (auto & [k, e] : j["files"].items()) {
                            total++;
                            std::string v = e.value("verdict", "");
                            if (v == "hit") hits++;
                            else if (v == "review_rejected") rej++;
                        }
                    scan = {{"hits", hits}, {"review_rejected", rej}, {"total", total},
                            {"updated_ms", j.value("updated_ms", (int64_t)0)}};
                } catch (...) {}
            }
            item["scan"] = scan;
            out.push_back(std::move(item));
        }
    }
    return out;
}
