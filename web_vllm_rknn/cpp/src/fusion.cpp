#include "fusion.h"

#include <algorithm>
#include <cctype>

namespace fusion {

const char * verdictName(int v) {
    return v == kYes ? "yes" : v == kNo ? "no" : "na";
}

// ---- prompt 渲染 ----

std::string renderPrompt(const std::string & desc_instruction, const std::vector<Rule> & rules) {
    if (rules.empty()) return desc_instruction;
    std::string s = desc_instruction;
    // 判定段与 129 张离线实测版（/tmp/fusion_prompt2.txt）逐字一致；描述段不再拼接
    // 线上通用 base_prompt（P0：「详细描述这张图像，不用解释」三处偏移毁掉格式遵循）
    s += "然后另起一行，逐条判断以下规则是否在图中成立，按编号输出 数字:yes 或 数字:no，"
         "用空格分隔，不要其他文字。";
    s += "\n规则：";
    for (size_t i = 0; i < rules.size(); i++) {
        if (i) s += " ";
        s += std::to_string(i + 1) + "." + rules[i].text;
    }
    s += "\n要求：每条独立判断，以图中事实为准，看不清或不确定就输出 no。";
    return s;
}

// ---- verdict 解析（口径复刻离线 analyze_fusion_full.py）----
// 主正则 (\d{1,2})\s*[.:：]\s*(yes|no)：非重叠、自左向右、同编号后出现者覆盖；
// yes/no 后无词边界断言（"3:yes." 与 "3:yes但" 都取 yes），与 Python findall 一致。
namespace {

inline bool isWs(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

struct RawHit {
    int num;
    int verdict;
    size_t pos;    // 数字起始字节位（描述半段按此切分）
    size_t end;    // 匹配结束字节位
};

// 在 p 处尝试一次「数字 分隔符 yes|no」匹配（与 Python 非重叠扫描同义：
// 先贪 2 位数字再回退 1 位；数字间/数字与分隔符间允许 \s*）。命中返回 true。
bool tryMatchAt(const std::string & s, size_t p, RawHit * hit) {
    auto skipWs = [&](size_t q) { while (q < s.size() && isWs(s[q])) q++; return q; };
    // 数字段：允许形如 "1 3:yes"？——Python 正则 \d 后直接 \s*[.:：]，
    // 即「数字 \s* 分隔符」；数字串本身最多连续 2 位（\d{1,2} 后须接 \s*分隔符）。
    size_t d = p;
    if (d >= s.size() || !std::isdigit((unsigned char)s[d])) return false;
    int num = s[d] - '0';
    size_t digits_end = d + 1;
    // 贪第 2 位
    if (digits_end < s.size() && std::isdigit((unsigned char)s[digits_end])) {
        int num2 = num * 10 + (s[digits_end] - '0');
        size_t q2 = skipWs(digits_end + 1);
        // 第 2 位后直接接分隔符 → 用两位数字；否则回退 1 位
        if (q2 < s.size() && (s[q2] == ':' || s[q2] == '.' ||
                              (unsigned char)s[q2] == 0xEF)) {   // 0xEF：全角冒号首字节
            num = num2;
            digits_end += 1;
        }
    }
    size_t q = skipWs(digits_end);
    if (q >= s.size()) return false;
    size_t sep_len = 1;
    if (s[q] == ':' || s[q] == '.') {
        // ASCII 冒号/点
    } else if ((unsigned char)s[q] == 0xEF && q + 2 < s.size() &&
               (unsigned char)s[q + 1] == 0xBC && (unsigned char)s[q + 2] == 0x9A) {
        sep_len = 3;   // ： U+FF1A
    } else {
        return false;
    }
    q = skipWs(q + sep_len);
    int verdict = -1;
    if (s.compare(q, 3, "yes") == 0) verdict = kYes;   // compare 自带越界安全
    else if (s.compare(q, 2, "no") == 0) verdict = kNo;
    if (verdict < 0) return false;
    hit->num = num;
    hit->verdict = verdict;
    hit->pos = p;
    hit->end = q + (verdict == kYes ? 3 : 2);
    return true;
}

void scanAll(const std::string & s, std::vector<RawHit> * hits) {
    size_t i = 0;
    while (i < s.size()) {
        RawHit h;
        if (tryMatchAt(s, i, &h)) {
            hits->push_back(h);
            i = h.end;
        } else {
            i++;
        }
    }
}

// 散文跑飞的「枚举起点」：行首（或文本头）`编号. 、 ．` 后接空白或非数字，编号 ≤ n_rules。
// 例「1. 黑衣服男生 —— 是的（…）」——W8A8 放弃紧凑格式时逐条复读规则名，
// 若整段喂 BGE，被复读的规则名会把该规则分数顶到虚高（12-30 实锤）。返回首个起点；
// 「1.7米」点后是数字=小数，不 cut。
size_t findEnumStart(const std::string & s, size_t n_rules) {
    size_t p = 0;
    while (p < s.size()) {
        size_t ls = p;   // 行起点
        while (ls < s.size() && (s[ls] == ' ' || s[ls] == '\t')) ls++;
        if (ls < s.size() && std::isdigit((unsigned char)s[ls])) {
            int num = s[ls] - '0';
            size_t q = ls + 1;
            if (q < s.size() && std::isdigit((unsigned char)s[q])) { num = num * 10 + (s[q] - '0'); q++; }
            if (num >= 1 && (size_t)num <= n_rules) {
                while (q < s.size() && (s[q] == ' ' || s[q] == '\t')) q++;
                size_t sep_len = 0;
                if (s[q] == '.') sep_len = 1;
                else if ((unsigned char)s[q] == 0xE3 && q + 2 < s.size() &&
                         (unsigned char)s[q + 1] == 0x80 && (unsigned char)s[q + 2] == 0x81)
                    sep_len = 3;   // 、U+3001
                else if ((unsigned char)s[q] == 0xEF && q + 2 < s.size() &&
                         (unsigned char)s[q + 1] == 0xBC && (unsigned char)s[q + 2] == 0x8E)
                    sep_len = 3;   // ．U+FF0E
                if (sep_len) {
                    size_t r = q + sep_len;
                    if (r < s.size() && !std::isdigit((unsigned char)s[r]))
                        return ls;   // 点后非数字（非小数）= 枚举起点
                }
            }
        }
        while (p < s.size() && s[p] != '\n') p++;
        if (p < s.size()) p++;
    }
    return std::string::npos;
}

}  // namespace

std::string parseVerdicts(const std::string & raw, size_t n_rules, std::vector<int> * verdicts) {
    verdicts->assign(n_rules, kNoVerdict);
    if (raw.empty()) return raw;

    // 离线脚本还有一条回退 `^\s*(\d{1,2})\.\s*(yes|no)`：其匹配形态是主正则的子集
    // （主正则字符类 [.:：] 本就含点号），Python 里也永不触发，此处不再复刻。
    std::vector<RawHit> hits;
    scanAll(raw, &hits);

    // 描述截断点 = min(首个判定 token, 首个枚举起点)。散文跑飞段逐条复读规则名，
    // 整段喂 BGE 会把被复读规则的分数顶虚高（12-30 实锤）——枚举一起从描述里切掉；
    // verdict 仍按主正则给（跑飞=na），T4/T2 的安全退化语义不变。
    size_t enum_pos = findEnumStart(raw, n_rules);
    size_t cut = hits.empty() ? std::string::npos : hits.front().pos;
    if (enum_pos != std::string::npos && (cut == std::string::npos || enum_pos < cut))
        cut = enum_pos;
    if (cut == std::string::npos) return raw;   // 既无判定也无枚举：整段保留（旧行为）

    for (const auto & h : hits)     // 同编号后出现者覆盖（Python dict 语义）
        if (h.num >= 1 && (size_t)h.num <= n_rules)
            (*verdicts)[(size_t)h.num - 1] = h.verdict;

    // 描述半段 = 截断点之前的文本
    std::string desc = raw.substr(0, cut);
    while (!desc.empty() && isWs(desc.back())) desc.pop_back();
    size_t b = 0;
    while (b < desc.size() && isWs(desc[b])) b++;
    if (b) desc.erase(0, b);
    return desc;
}

// ---- 四分区决策 ----

Decision decide(const Signals & s) {
    Decision d;
    if (s.old_alert) {
        if (s.verdict == kYes) {
            d.zone = "T1";
            d.alert = true;
            d.note = "双证一致";
        } else if (s.verdict == kNo) {
            d.zone = "T2";
            if (s.rerank_checked && s.rerank_p >= 0) {
                double t2 = std::max(s.rerank_thr, s.t2_rerank_thr);
                d.alert = s.rerank_p >= t2;
                d.note = d.alert ? "裁判no但核验分过抬升阈" : "裁判no+核验抬阈拦下";
            } else {
                d.alert = true;   // 拿不到核验证据：不因此惩罚老路（核验故障放行同款哲学）
                d.note = "裁判no但无核验证据，维持老路";
            }
        } else {
            d.zone = "T2";
            d.alert = true;
            d.note = "判定缺失/跑飞，不惩罚老路";
        }
    } else if (s.verdict == kYes) {
        d.zone = "T3";
        if (s.p_f >= s.strong_thr) {
            d.alert = true;
            d.rescued = true;
            d.note = "强yes救回";
        } else if (s.p_f >= s.weak_thr && s.bge_score >= s.weak_bge_support) {
            d.alert = true;
            d.rescued = true;
            d.note = "弱yes+BGE背书救回";
        } else if (s.p_f >= s.weak_thr) {
            d.note = "弱yes无BGE背书";
        } else {
            d.note = "低于弱点";
        }
    } else {
        d.zone = "T4";
        d.note = s.verdict == kNo ? "双否" : "文本路不过且无判定";
    }
    return d;
}

}  // namespace fusion
