#include "refer_service.h"

#include <algorithm>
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

}  // namespace

ReferService::ReferService(VlmDescriber * describer, const Config & cfg)
    : describer_(describer), cfg_(cfg) {}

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
    std::lock_guard<std::mutex> lk(mu_);
    if (running_.load()) return false;
    // 上一任务自然跑完后 loop 只置 running_=false，th_ 仍 joinable；
    // 此时直接覆盖 th_ 会触发 ~thread terminate（板上二次 POST 实测复现）。
    if (th_.joinable()) th_.join();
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
