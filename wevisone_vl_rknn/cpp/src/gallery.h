#pragma once
// 图库向量索引（移植自 web_text2img_rknn/cpp/src/gallery.{h,cpp}，三处改造：
// 多根目录、每轮限量+逐张节流（让出 NPU）、compact 墓碑回收）。
// <cache_dir>/vectors.bin（float32 append-only）+ manifest.json（文件→偏移），
// 删除/变更的文件打 alive=false 墓碑，compact 时统一回收。
// entry.file = "<tag>/<相对路径>"（tag 即 data/ 下目录名，如 debug_images），
// 响应侧直接拼 "/data/<file>" 即命中现有静态路由。
#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

struct GalleryEntry {
    std::string file;      // "<tag>/<rel>"
    int64_t mtime = 0;     // 秒级修改时间，变更检测
    int64_t off = -1;      // vectors.bin 中向量下标（×dim）
    bool alive = true;
};

class Gallery {
public:
    using EncodeFn = std::function<std::vector<float>(const std::string & abs_path)>;
    struct Root {
        std::string tag;   // URL/清单前缀标签（= data 下目录名）
        std::string dir;   // 绝对目录
    };

    Gallery(std::vector<Root> roots, std::string cache_dir)
        : roots_(std::move(roots)), cache_dir_(std::move(cache_dir)) {}

    // 首次调用时加载 manifest+vectors（之后 sync 用内存态，不再整读 vectors.bin）
    void ensure_loaded();

    // 一轮扫描 + 增量编码：新图/变更图 ≤ batch_limit 张（超出留下轮），
    // 每张之间 sleep_ms 节流；消失图打墓碑。返回本轮实际编码张数。
    // encode 回调可能抛（单张失败计失败跳过），锁外执行。
    int sync(const EncodeFn & encode, int batch_limit, int sleep_ms);

    // 单张入库（abs 必须落在某个 root 下）。同名旧向量作废。返回 entry 下标。
    int add(const std::string & abs_path, const std::vector<float> & emb);

    // topk 检索：q（已归一化）× 全库点积，返回 (tagged file, score) 降序。
    // min_score>0 时先按分数阈值过滤、再截 topk（阈值优先，召回不被 topk 提前挤掉）。
    std::vector<std::pair<std::string, float>> search(const std::vector<float> & q,
                                                      int topk, double min_score = 0.0) const;

    // 回收墓碑：重写 vectors.bin/manifest，剔除 alive=false 条目。调用方保证不与 sync 并发
    // （同一后台线程内串行即可）。返回回收条数。
    int compact();

    int dead() const { std::lock_guard<std::mutex> lk(mu_); return deadLocked(); }
    int size() const { std::lock_guard<std::mutex> lk(mu_); return (int)entries_.size() - deadLocked(); }
    int total() const { std::lock_guard<std::mutex> lk(mu_); return (int)entries_.size(); }
    int dim() const { return dim_; }

private:
    void load_cache();       // 假定已持锁
    void save_cache();       // 假定已持锁
    int deadLocked() const { int n = 0; for (auto & e : entries_) if (!e.alive) n++; return n; }

    std::vector<Root> roots_;
    std::string cache_dir_;
    std::atomic<int> dim_{0};
    std::vector<GalleryEntry> entries_;
    std::vector<float> vecs_;                 // 展平 N×dim（append-only）
    bool loaded_ = false;
    mutable std::mutex mu_;
};
