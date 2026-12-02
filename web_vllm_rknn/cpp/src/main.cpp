// 启动序列对齐 app.py：加载模型 -> 自动启动监控 -> HTTP 服务常驻
#include "config.h"
#include "json_store.h"
#include "monitor.h"
#include "search_service.h"
#include "server.h"

#include <cstdio>
#include <filesystem>
#include <memory>

int main(int argc, char ** argv) {
    (void)argc; (void)argv;
    Config cfg = Config::load();

    g_paths = new Paths(Paths::from_data_dir(cfg.data_dir));
    g_debug_log_max = cfg.debug_log_max;  // 0=调试捕获日志不限条数

    printf("🚀 预加载Qwen-VL + BGE模型...\n");
    auto monitor = std::make_unique<Monitor>(cfg);
    printf("✅ Qwen-VL + BGE模型加载完成\n");

    printf("🚀 自动启动监控...\n");
    json start_res = monitor->start();
    printf("✅ 监控已启动: %s\n", start_res.value("message", "").c_str());

    // 文搜图（可选件）：借 describer/embedder 单例，头缺失时仅 /api/search 报 503，
    // 不影响其余功能。建库线程延迟 30s 自启，服务不等建库完成。
    std::unique_ptr<SearchService> search;
    if (cfg.search_enabled && !cfg.vproj_head_path.empty()) {
        search = std::make_unique<SearchService>(monitor->describer(), monitor->embedder(), cfg);
        if (search->ready()) {
            search->start();
            printf("✅ 文搜图已启用（图库 %s，vproj=%s）\n",
                   cfg.gallery_dirs.c_str(), cfg.vproj_head_path.c_str());
        } else {
            printf("⚠️ 文搜图头未加载（%s），/api/search 不可用\n", cfg.vproj_head_path.c_str());
            search.reset();
        }
    }

    Server server(cfg, monitor.get(), search.get());
    server.run();   // 阻塞；心跳线程由 Server 内部管理

    server.stop();
    if (search) search->stop();
    monitor->stop();
    return 0;
}
