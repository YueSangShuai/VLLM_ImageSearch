// 依赖 nlohmann/json（third_party 头）。
#include "gallery.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <thread>

using json = nlohmann::json;
namespace fs = std::filesystem;

static int64_t file_mtime(const fs::path & p) {
    auto t = fs::last_write_time(p);
    return std::chrono::duration_cast<std::chrono::seconds>(t.time_since_epoch()).count();
}

static bool is_image(const std::string & name) {
    auto dot = name.find_last_of('.');
    if (dot == std::string::npos) return false;
    std::string ext = name.substr(dot + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext == "jpg" || ext == "jpeg" || ext == "png";
}

void Gallery::ensure_loaded() {
    std::lock_guard<std::mutex> lk(mu_);
    if (loaded_) return;
    loaded_ = true;
    load_cache();
}

void Gallery::load_cache() {
    std::ifstream mf(cache_dir_ + "/manifest.json");
    if (!mf) return;
    json j;
    try { mf >> j; } catch (...) { return; }
    dim_ = j.value("dim", 0);
    entries_.clear();
    if (!j.contains("entries") || !j["entries"].is_array()) return;
    for (auto & e : j["entries"]) {
        GalleryEntry g;
        g.file = e["file"];
        g.mtime = e["mtime"];
        g.off = e["off"];
        g.alive = e.value("alive", true);
        entries_.push_back(std::move(g));
    }
    std::ifstream vf(cache_dir_ + "/vectors.bin", std::ios::binary);
    if (!vf || dim_ <= 0) { entries_.clear(); return; }
    vf.seekg(0, std::ios::end);
    size_t bytes = (size_t)vf.tellg();
    vf.seekg(0, std::ios::beg);
    vecs_.resize(bytes / sizeof(float));
    vf.read((char *)vecs_.data(), (std::streamsize)bytes);
    fprintf(stderr, "gallery 缓存加载: %zu 条（含墓碑）dim=%d\n", entries_.size(), dim_.load());
}

void Gallery::save_cache() {
    std::error_code ec;
    fs::create_directories(cache_dir_, ec);
    json entries = json::array();
    for (auto & e : entries_)
        entries.push_back({{"file", e.file}, {"mtime", e.mtime}, {"off", e.off},
                           {"alive", e.alive}});
    json j = {{"dim", dim_.load()}, {"entries", entries}};
    std::ofstream(cache_dir_ + "/manifest.json") << j.dump();
    std::ofstream vf(cache_dir_ + "/vectors.bin", std::ios::binary);
    vf.write((const char *)vecs_.data(), (std::streamsize)(vecs_.size() * sizeof(float)));
}

int Gallery::sync(const EncodeFn & encode, int batch_limit, int sleep_ms) {
    ensure_loaded();
    std::vector<GalleryEntry> new_items;
    {
        std::lock_guard<std::mutex> lk(mu_);
        // 扫描全部根目录：新/变更 → 重编码队列；消失 → 墓碑。file 带 tag 前缀，跨根唯一
        std::vector<std::pair<std::string, int64_t>> found;  // tagged file, mtime
        for (auto & root : roots_) {
            if (!fs::exists(root.dir)) continue;
            for (auto & p : fs::recursive_directory_iterator(root.dir)) {
                if (!p.is_regular_file() || !is_image(p.path().filename().string())) continue;
                std::string rel = fs::relative(p.path(), root.dir).string();
                found.emplace_back(root.tag + "/" + rel, file_mtime(p.path()));
            }
        }
        std::sort(found.begin(), found.end());
        std::map<std::string, size_t> by_name;
        for (size_t i = 0; i < entries_.size(); i++)
            if (entries_[i].alive) by_name[entries_[i].file] = i;
        std::map<std::string, int64_t> found_map(found.begin(), found.end());
        for (auto &[rel, mt] : found) {
            auto it = by_name.find(rel);
            if (it == by_name.end()) new_items.push_back({rel, mt, -1, true});
            else if (entries_[it->second].mtime != mt) {
                entries_[it->second].alive = false;   // 变更：旧向量作废，重入队
                new_items.push_back({rel, mt, -1, true});
            }
        }
        for (auto &[rel, idx] : by_name)
            if (!found_map.count(rel)) entries_[idx].alive = false;
    }

    if (batch_limit > 0 && (int)new_items.size() > batch_limit)
        new_items.resize((size_t)batch_limit);

    // 锁外逐张编码（视觉塔在 encode 回调内，自带节流 sleep 让出 NPU）
    int done = 0, fail = 0;
    for (auto & item : new_items) {
        std::vector<float> emb;
        // tagged file → 绝对路径
        std::string abs;
        size_t slash = item.file.find('/');
        for (auto & root : roots_)
            if (item.file.compare(0, root.tag.size() + 1, root.tag + "/") == 0) {
                abs = root.dir + "/" + item.file.substr(root.tag.size() + 1);
                break;
            }
        if (abs.empty()) continue;
        try {
            emb = encode(abs);
        } catch (const std::exception & e) {
            fprintf(stderr, "  gallery 编码失败 %s: %s\n", item.file.c_str(), e.what());
            fail++;
            continue;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (dim_ == 0) dim_ = (int)emb.size();
            if ((int)emb.size() != dim_) {
                fprintf(stderr, "  gallery 维度不符 %s: %zu vs %d\n",
                        item.file.c_str(), emb.size(), dim_.load());
                continue;
            }
            GalleryEntry g;
            g.file = item.file;
            g.mtime = item.mtime;
            g.off = (int64_t)(vecs_.size() / dim_);
            vecs_.insert(vecs_.end(), emb.begin(), emb.end());
            entries_.push_back(std::move(g));
        }
        done++;
        if (done % 50 == 0) {
            fprintf(stderr, "  gallery 建库中: 本轮 %d 张（alive=%d 总数=%d）\n",
                    done, size(), total());
            std::lock_guard<std::mutex> lk(mu_);
            save_cache();   // 定期落盘，中断可续
        }
        if (sleep_ms > 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
    }
    if (done > 0 || fail > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        save_cache();
    }
    if (done > 0 || fail > 0)
        fprintf(stderr, "gallery 本轮编码 %d 张（失败 %d）: alive=%d 总数=%d dim=%d\n",
                done, fail, size(), total(), dim_.load());
    return done;
}

int Gallery::add(const std::string & abs_path, const std::vector<float> & emb) {
    std::lock_guard<std::mutex> lk(mu_);
    std::string tagged;
    for (auto & root : roots_) {
        if (abs_path.compare(0, root.dir.size(), root.dir) == 0 &&
            abs_path.size() > root.dir.size() && abs_path[root.dir.size()] == '/') {
            tagged = root.tag + "/" + abs_path.substr(root.dir.size() + 1);
            break;
        }
    }
    if (tagged.empty()) throw std::runtime_error("路径不在图库根目录内");
    for (size_t i = 0; i < entries_.size(); i++)
        if (entries_[i].alive && entries_[i].file == tagged)
            entries_[i].alive = false;   // 同名覆盖：旧向量作废
    if (dim_ == 0) dim_ = (int)emb.size();
    if ((int)emb.size() != dim_) throw std::runtime_error("向量维度不符");
    GalleryEntry g;
    g.file = tagged;
    g.mtime = file_mtime(abs_path);
    g.off = (int64_t)(vecs_.size() / dim_);
    vecs_.insert(vecs_.end(), emb.begin(), emb.end());
    entries_.push_back(g);
    save_cache();
    return (int)entries_.size() - 1;
}

std::vector<std::pair<std::string, float>> Gallery::search(const std::vector<float> & q,
                                                           int topk, double min_score) const {
    std::lock_guard<std::mutex> lk(mu_);
    const int dim = dim_;
    std::vector<std::pair<float, size_t>> scored;
    scored.reserve(entries_.size());
    for (size_t i = 0; i < entries_.size(); i++) {
        const auto & e = entries_[i];
        if (!e.alive || e.off < 0) continue;
        const float * v = &vecs_[(size_t)e.off * dim];
        float s = 0;
        for (int d = 0; d < dim; d++) s += q[d] * v[d];
        if (min_score > 0 && s < min_score) continue;   // 阈值过滤先于 topk 截断
        scored.emplace_back(s, i);
    }
    if (topk > 0 && topk < (int)scored.size()) {
        std::partial_sort(scored.begin(), scored.begin() + topk, scored.end(),
                          std::greater<>());
        scored.resize((size_t)topk);
    } else if (topk <= 0 || topk > (int)scored.size()) {
        std::sort(scored.begin(), scored.end(), std::greater<>());
    }
    std::vector<std::pair<std::string, float>> out;
    for (auto &[s, i] : scored) out.emplace_back(entries_[i].file, s);
    return out;
}

int Gallery::compact() {
    std::lock_guard<std::mutex> lk(mu_);
    const int dim = dim_;
    std::vector<GalleryEntry> alive_entries;
    std::vector<float> new_vecs;
    alive_entries.reserve(entries_.size());
    new_vecs.reserve(vecs_.size());
    int removed = 0;
    for (auto & e : entries_) {
        if (!e.alive || e.off < 0) { removed++; continue; }
        GalleryEntry g = e;
        g.off = (int64_t)(new_vecs.size() / dim);
        new_vecs.insert(new_vecs.end(), vecs_.begin() + (size_t)e.off * dim,
                        vecs_.begin() + (size_t)(e.off + 1) * dim);
        alive_entries.push_back(std::move(g));
    }
    if (removed == 0) return 0;
    entries_ = std::move(alive_entries);
    vecs_ = std::move(new_vecs);
    save_cache();
    fprintf(stderr, "gallery compact: 回收 %d 条墓碑，剩余 alive=%d\n", removed, size());
    return removed;
}
