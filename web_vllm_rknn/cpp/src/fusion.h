#pragma once
// 「看图裁判」融合链路（fusion）：一次 VLM 推理同出「一句描述 + 逐条规则 数字:yes/no」。
// 离线验证 12-25/12-28（verify/final 129 张）：漏检救回 58/89=65%、合并召回 25.8→70.8%、
// 难例池误报 9/9→7/9。接法=三路信号四分区（BGE 分 b / rerank 分 P_r / 看图裁判 P_f）：
//   T1 文本路过 & yes  → 告警（双证一致）
//   T2 文本路过 & no   → 复核降级：rerank 阈临时抬高后重比（不硬否决）
//   T3 文本路不过 & yes → 救回：P_f≥强点直接告警（不过 rerank，漏检半壁描述没写属性，
//                        rerank 复检必杀）；弱带需 b 文本背书
//   T4 都不过          → 不告警
// 本文件只放纯逻辑（prompt 渲染 / verdict 解析 / 分区决策），无 VLM/网络依赖，
// 供宿主 cpp/tools/fusion_parse_test.cpp 直接编译自测。
#include <string>
#include <vector>

namespace fusion {

// verdict 取值：1=yes 0=no -1=未解析出（格式跑飞 / 该编号缺失）
enum Verdict { kNoVerdict = -1, kNo = 0, kYes = 1 };

const char * verdictName(int v);   // "yes"/"no"/"na"

struct Rule {
    std::string id;     // rule id，match() 按 id 回填 verdict
    std::string text;   // 问句：规则 fusion_text 字段优先，回退 name
};

// 渲染「行人锚定描述段 + 判定段」：与 12-28 离线 129 张 70.8% 验证版
// （/tmp/fusion_prompt2.txt）逐字同构。描述句必须行人锚定+强时序
// （「先输出一句中文描述该行人的外观与动作。」）——P0 实锤：线上通用句式
// 「详细描述这张图像，不用解释」三处偏移（时序锚丢失/鼓励写整场景/与逐条判定
// 自相矛盾）把 95% 格式遵循打到 25%。desc_instruction 由配置注入（含句末标点），
// rules 为空时原样返回 desc_instruction（等价融合不参与）。
std::string renderPrompt(const std::string & desc_instruction, const std::vector<Rule> & rules);

// 从 VLM 原始输出提取逐条判定 + 描述半段。口径与离线 mars_api_lab/analyze_fusion_full.py
// 完全一致：主正则 (\d{1,2})\s*[.:：]\s*(yes|no)（小写、同编号后出现者覆盖）；
// 主正则零命中时回退行首 ^\s*(\d{1,2})\.\s*(yes|no)（多行）。
// *verdicts 缩到 n_rules（下标 0 = 编号 1），缺失/越界编号保持 kNoVerdict。
// 返回值 = 描述半段（首个判定 token 之前的文本），供 BGE/rerank 老路照常用。
std::string parseVerdicts(const std::string & raw, size_t n_rules, std::vector<int> * verdicts);

// ---- 四分区决策 ----
struct Signals {
    bool old_alert = false;      // 老路结果：BGE 达阈 && (未核验 | P≥rerank_thr | P<0 放行)
    double bge_score = 0.0;      // 弱 yes 的文本背书用
    bool rerank_checked = false;
    double rerank_p = -1.0;      // <0 = rerank 失败
    double rerank_thr = 0.0;
    int verdict = kNoVerdict;
    double p_f = 0.0;            // 融合连续分：文本版 yes=1.0 / no 或缺失=0.0；logit 版另接
    double strong_thr = 0.7;         // T3 强 yes 直接救回点
    double weak_thr = 0.5;           // 弱 yes 下界
    double weak_bge_support = 0.45;  // 弱 yes 需要的 BGE 背书
    double t2_rerank_thr = 0.85;     // T2 抬升后的 rerank 阈（与实际生效阈取 max）
};

struct Decision {
    bool alert = false;     // active 模式最终告警；shadow 模式仅留痕不改告警
    bool rescued = false;   // 走了救回路（BGE 没过、仅凭看图判定）
    const char * zone = "T4";
    const char * note = ""; // 留痕细因（为何降级/未救回）
};

Decision decide(const Signals & s);

}  // namespace fusion
