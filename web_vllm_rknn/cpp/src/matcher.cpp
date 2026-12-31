#include "matcher.h"
#include "reranker.h"
#include "text_embedder.h"
#include "util.h"
#include "vlm_describer.h"

#include <algorithm>
#include <cmath>
#include <regex>
#include <unordered_map>

// ==================== 通用文本工具 ====================

// Python str.split() 的空白码点集合（近似：ASCII 空白 + 常见 Unicode 空白）
static bool isSpaceCp(uint32_t cp) {
    return cp == 0x20 || cp == 0x09 || cp == 0x0A || cp == 0x0B || cp == 0x0C || cp == 0x0D ||
           (cp >= 0x1C && cp <= 0x1F) || cp == 0x85 || cp == 0xA0 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x3000;
}

// " ".join(s.split())：任意空白折叠为单个空格，并去掉首尾空白
static std::string collapseWs(const std::string & s) {
    auto cps = utf8_to_codepoints(s);
    std::vector<uint32_t> out;
    bool pending = false;
    for (uint32_t cp : cps) {
        if (isSpaceCp(cp)) { if (!out.empty()) pending = true; continue; }
        if (pending) { out.push_back(' '); pending = false; }
        out.push_back(cp);
    }
    return codepoints_to_utf8(out);
}

static double round4(double v) { return std::round(v * 10000.0) / 10000.0; }

static std::string getStr(const json & j, const char * key, const std::string & def = "") {
    if (j.contains(key) && j[key].is_string()) return j[key].get<std::string>();
    return def;
}

// ==================== Matcher ====================

Matcher::Matcher(VlmDescriber * describer, TextEmbedder * embedder, Reranker * reranker,
                 const Config & cfg)
    : vlm_(describer), emb_(embedder), reranker_(reranker), cfg_(cfg) {
    base_prompt_ = cfg.description_prompt;
    vlm_max_ = cfg.vlm_max_new_tokens;
    temp_ = cfg.vlm_temperature;
    rep_ = cfg.vlm_repetition_penalty;
    head_on_ = vlm_ && vlm_->attrHeadReady();
    fusion_on_ = cfg.fusionEnabled();
    description_prompt_ = base_prompt_;
    if (fusion_on_)
        printf("🔀 看图裁判融合已启用（mode=%s strong=%.2f weak=%.2f t2_rerank=%.2f）\n",
               cfg.fusion_mode.c_str(), cfg.fusion_strong_thr, cfg.fusion_weak_thr,
               cfg.fusion_t2_rerank_thr);
}

// ---- 文本工具实现 ----

std::vector<std::string> Matcher::normalizeTexts(const json & texts) const {
    std::vector<std::string> out;
    if (texts.is_string()) {
        std::string t = trim(texts.get<std::string>());
        if (!t.empty()) out.push_back(t);
        return out;
    }
    if (texts.is_array()) {
        for (const auto & t : texts) {
            if (!t.is_string()) continue;
            std::string s = trim(t.get<std::string>());
            if (!s.empty()) out.push_back(s);
        }
    }
    return out;
}

std::string Matcher::sanitizeRuleText(const std::string & text, size_t max_len) const {
    // _sanitize_rule_text：换行转空格 -> 折叠空白 -> 截断
    std::string s = text;
    replace_all(s, "\n", " ");
    return utf8_substr(collapseWs(s), max_len);
}

std::pair<std::string, std::string> Matcher::splitBilingual(const std::string & text) const {
    // _split_bilingual：找「中文：」「中 文 描 述:」等变体
    std::string t = trim(text);
    static const std::regex re("中\\s*文\\s*(?:描\\s*述)?\\s*[：:]");
    std::smatch m;
    if (std::regex_search(t, m, re)) {
        std::string zh = trim_chars(t.substr(m.position() + m.length()), " ：:，,。");
        std::string en = trim_chars(t.substr(0, m.position()), " ，。；;");
        return {en, zh};
    }
    return {t, ""};
}

std::string Matcher::cleanVlmDescription(const std::string & text, size_t max_chars) const {
    // _clean_vlm_description
    std::string s = collapseWs(text);
    static const char * markers[] = {
        "请注意", "以上信息", "免责声明", "如果存在", "请理解", "在提供此类内容时",
        "需要注意", "最后需要注意", "此外，在此情况下",
    };
    for (const char * marker : markers) {
        size_t pos = s.find(marker);
        if (pos != std::string::npos) s = trim(s.substr(0, pos));
    }
    s = trim_chars(s, " ，。；;");
    if (utf8_length(s) <= max_chars) return s;

    std::string clipped = utf8_substr(s, max_chars);
    static const char * seps[] = {"。", "；", "，", ","};
    for (const char * sep : seps) {
        size_t pos = clipped.rfind(sep);
        if (pos == std::string::npos) continue;
        if (utf8_length(clipped.substr(0, pos)) >= max_chars / 2) {
            return trim_chars(clipped.substr(0, pos), " ，。；;");
        }
    }
    return trim_chars(clipped, " ，。；;");
}

// 按多字节分隔符切分（"。"/"，" 均为 3 字节 UTF-8）
static std::vector<std::string> split_utf8(const std::string & s, const char * delim) {
    std::vector<std::string> out;
    size_t start = 0, dlen = strlen(delim);
    for (;;) {
        size_t p = s.find(delim, start);
        out.push_back(s.substr(start, p == std::string::npos ? std::string::npos : p - start));
        if (p == std::string::npos) break;
        start = p + dlen;
    }
    return out;
}

// 微调模型惯于输出「由于视角的原因无法判断性别」「整体画面较为模糊」
// 「整体场景给人一种…的氛围」等 hedge/环境句，prompt 压不住（W8A8 指令
// 遵循弱）。这些分句进 BGE 向量会稀释衣着相似度，按分句剔除。
static bool isNoiseClause(const std::string & s) {
    static const char * bad[] = {
        "无法", "难以", "看不清", "看不出", "看不清楚", "视角",
        "模糊", "氛围", "感觉", "图像显示", "画面显示", "画质", "分辨率",
    };
    for (const char * b : bad)
        if (s.find(b) != std::string::npos) return true;
    return false;
}

// 分句匹配：描述按「。」→「，」切成短句，噪声分句剔除，每个分句独立编码；
// 规则文本（query）取各分句 cos 的最大值。离线对比（128 条真实描述）：
// 相比整段拼接单向量，期望规则命中率 34%→48%，正-自身负样本 margin +0.05→+0.13。
// max 会放大最近分句效应（「深色上衣」对「黑色」规则拿高分），
// 因此颜色类规则需用离线标定的更高阈值（黑衣服≈0.60）配合，不能沿用统一阈值。
// 姿态/携带类分句（走路/骑车）也保留参与匹配，规则不相关时分数自然低。
// 2026-11-04 线上改回 规则短句(分句) vs 描述整句 单向量，本函数暂留备用（勿删，历史口径参考）。
[[maybe_unused]] static std::vector<std::string> buildEmbeddingClauses(const std::string & description) {
    std::vector<std::string> out;
    for (const auto & seg : split_utf8(description, "。")) {
        for (const auto & clause : split_utf8(seg, "，")) {
            std::string c = trim_chars(clause, " ，。");
            if (c.empty() || isNoiseClause(c)) continue;
            out.push_back(std::move(c));
        }
    }
    if (out.empty()) out.push_back(description);
    return out;
}

// ---- 业务流程 ----

Matcher::DescResult Matcher::describeImage(const ImageRGB & img, const std::string & prompt,
                                           const std::vector<std::string> & fusion_ids) {
    // describe_image：一次生成出描述；属性线性头随视觉同一次前向顺带产出（头未启用则属性为空）
    // 结果走局部返回而非共享成员：调用方（match）不持 mu_ 也能安全生成
    // 融合开启时：token 预算抬到 fusion_max_new_tokens（判定行 ~50 token），
    // 并把判定行从描述里剥掉（描述半段照常喂 BGE/rerank，老路口径不变）
    DescResult r;
    int max_tok = fusion_ids.empty() ? vlm_max_ : std::max(vlm_max_, cfg_.fusion_max_new_tokens);
    r.raw = vlm_->describe(img, prompt, max_tok, temp_, rep_, head_on_ ? &r.attrs : nullptr);
    std::string desc_src = r.raw;
    if (!fusion_ids.empty())
        desc_src = fusion::parseVerdicts(r.raw, fusion_ids.size(), &r.verdicts);
    auto [en, zh] = splitBilingual(desc_src);
    r.zh = zh.empty() ? "" : collapseWs(zh);
    r.text = cleanVlmDescription(en, 1200);
    return r;
}

// 规则公共字段读取
static double ruleNumber(const json & r, const char * key, double def) {
    if (!r.contains(key)) return def;
    const json & v = r[key];
    if (v.is_number()) return v.get<double>();
    if (v.is_string()) { try { return std::stod(v.get<std::string>()); } catch (...) { return def; } }
    return def;
}
static bool ruleBool(const json & r, const char * key, bool def) {
    if (!r.contains(key)) return def;
    const json & v = r[key];
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number()) return v.get<double>() != 0;
    return def;
}

void Matcher::updateRules(const json & rules) {
    // update_rules：只保留 enabled 规则；预计算正样本向量。
    // 卡顿治理两条（2026-11-05）：
    //   ① vec_cache_ 文本→向量缓存：只有新文本才进 BGE（调阈值/改名/开关 = 零编码，微秒级）；
    //   ② 编码在 mu_ 锁外进行——match() 持 mu_ 跨整个 VLM 描述（可达数秒），旧版整表
    //      重编码挤在锁内，HTTP 保存规则要等“当前帧描述完 + 全部编码”=整站等。
    struct RuleTexts {
        std::string id;
        std::vector<std::string> pos;
    };
    std::vector<json> new_rules;
    std::vector<RuleTexts> rts;
    std::set<std::string> want;
    if (rules.is_array()) {
        for (const auto & rule : rules) {
            if (!(rule.is_object() && ruleBool(rule, "enabled", true))) continue;
            RuleTexts rt;
            rt.id = getStr(rule, "id");
            // positive 为空时回退 [text]（python: rule.get('positive') or [rule.get('text','')]）
            json pos_json = rule.contains("positive") ? rule["positive"] : json();
            rt.pos = normalizeTexts(pos_json);
            if (rt.pos.empty()) rt.pos = normalizeTexts(json::array({getStr(rule, "text")}));
            for (const auto & t : rt.pos) want.insert(t);
            new_rules.push_back(rule);
            rts.push_back(std::move(rt));
        }
    }

    // 锁内比对缓存，只收集缺失文本
    std::vector<std::string> todo;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto & t : want)
            if (!vec_cache_.count(t)) todo.push_back(t);
    }

    // 锁外编码缺失文本（非对称检索：规则文本是 query，加 BGE 指令前缀；描述侧不加）。
    // TextEmbedder::encode 自带锁，与在跑的描述/打分互不干涉。
    if (!todo.empty()) {
        size_t dim = emb_->dim();
        std::vector<float> vecs = emb_->encode(todo, cfg_.embed_query_prefix);
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < todo.size() && (i + 1) * dim <= vecs.size(); i++)
            vec_cache_[todo[i]] = std::vector<float>(vecs.begin() + i * dim,
                                                     vecs.begin() + (i + 1) * dim);
    }

    // 锁内只做查表拼装换表（微秒级）
    {
        std::lock_guard<std::mutex> lk(mu_);
        rules_ = std::move(new_rules);
        rule_emb_.clear();
        pos_texts_.clear();

        for (const auto & rt : rts) {
            const std::string & id = rt.id;
            pos_texts_[id] = rt.pos;

            EmbMat m;
            for (const auto & t : rt.pos) {
                auto it = vec_cache_.find(t);
                if (it == vec_cache_.end()) continue;
                m.v.insert(m.v.end(), it->second.begin(), it->second.end());
                m.n++;
            }
            rule_emb_[id] = std::move(m);
        }

        // 融合裁判：按启用规则渲染编号问题清单（历史 {rules} 注入挂点，见 10-30/11-03 条目；
        // 本次为离线 129 张验证后的重接，mode=off 时与旧行完全一致）
        fusion_rule_ids_.clear();
        fusion_rule_texts_.clear();
        if (fusion_on_) {
            std::vector<fusion::Rule> frules;
            for (const auto & rule : rules_) {
                std::string id = getStr(rule, "id");
                if (id.empty()) continue;
                std::string text = getStr(rule, "fusion_text");   // 规则可配专用问句
                if (text.empty()) text = getStr(rule, "name");
                text = sanitizeRuleText(text, 40);                // 防换行/超长破坏 prompt 结构
                if (text.empty()) continue;
                frules.push_back({id, text});
            }
            for (const auto & fr : frules) {
                fusion_rule_ids_.push_back(fr.id);
                fusion_rule_texts_.push_back(fr.text);
            }
            // 融合路径用专属描述段（行人锚定），不再拼线上通用 base_prompt——P0：
            // 「详细描述这张图像，不用解释」+名词短语规则把离线 95% 格式遵循打到 live 25%
            description_prompt_ = fusion::renderPrompt(cfg_.fusion_desc_prompt, frules);
        } else {
            description_prompt_ = base_prompt_;
        }
    }
}

// ---- 调试捕获 ----

json Matcher::lastDebugSnapshot() {
    std::lock_guard<std::mutex> lk(mu_);
    return dbg_snapshot_;
}

json Matcher::describeForDebug(const ImageRGB & image) {
    // VLM 生成（秒级）在 mu_ 锁外：旧版持锁跑完整描述，该设备的 updateRules
    // 要排队等 ~16s；refreshRules 又持 Monitor::mu_ 调 updateRules，会连锁拖住
    // /api/monitoring/status、start/stop 等接口，表现为整站假死。
    std::string prompt;
    std::vector<std::string> fids;
    {
        std::lock_guard<std::mutex> lk(mu_);
        prompt = description_prompt_;
        fids = fusion_rule_ids_;
    }
    DescResult dr = describeImage(image, prompt, fids);
    json snap;
    snap["description"] = dr.text;
    snap["description_zh"] = dr.zh;
    json attrs = json::array();
    for (const auto & a : dr.attrs) attrs.push_back(a);
    snap["attributes"] = attrs;
    return snap;
}

json Matcher::match(const ImageRGB & image) {
    // match：BGE 向量匹配（自然语言规则）+ 可选 Qwen3-Reranker 二次核验
    json empty = json::array();
    std::string prompt;
    std::vector<std::string> fids;        // 融合编号→rule id 快照（与 prompt 渲染同批）
    bool rules_empty;
    {
        std::lock_guard<std::mutex> lk(mu_);
        dbg_snapshot_ = json::object();   // 调试快照按图作废，防止上一帧串图
        cooldown_backup_.clear();         // 回滚备份只对本次 match 的触发有效
        rules_empty = rules_.empty();
        if (!rules_empty && rule_emb_.empty()) return empty;
        prompt = description_prompt_;
        fids = fusion_rule_ids_;
    }
    if (rules_empty) {
        // 调试捕获开启且无规则：仍生成一次描述供 /debug 展示（生成在 mu_ 锁外）
        if (cfg_.debug_capture) {
            json snap = describeForDebug(image);
            std::lock_guard<std::mutex> lk(mu_);
            dbg_snapshot_ = std::move(snap);
        }
        return empty;
    }

    double now = std::chrono::duration<double>(
                     std::chrono::system_clock::now().time_since_epoch()).count();

    // VLM 描述（秒级）不持 matcher mu_：刷新规则时的 updateRules 不必排队等描述
    // （这正是「更新规则整个平台卡住」的根因）；多设备并发生成由 VlmDescriber 内部锁兜底
    DescResult dr = describeImage(image, prompt, fids);

    std::lock_guard<std::mutex> lk(mu_);
    std::string description = dr.text;

    // 调试快照：本帧描述/中文描述/属性（未命中规则的检测也能在 /debug 页看到）
    {
        dbg_snapshot_ = json::object();
        dbg_snapshot_["description"] = description;
        dbg_snapshot_["description_zh"] = dr.zh;
        json attrs = json::array();
        for (const auto & a : dr.attrs) attrs.push_back(a);
        dbg_snapshot_["attributes"] = attrs;
        if (fusion_on_) dbg_snapshot_["fusion_raw"] = dr.raw;   // 判定行原文，标定操作点用
    }

    if (description.empty()) {
        printf("VLM描述为空，跳过本次匹配\n");
        return empty;
    }

    // 整句对整句：整段描述（cleanVlmDescription 后）作为单行向量（BGE doc 侧，不加前缀）。
    // 2026-11-04 应需求从「分句+取 max」改回整句口径，注意分数整体下移 0.07~0.11，
    // 分句口径下标定的规则阈值（黑衣服≈0.60）相应偏高，必要时下调。
    std::vector<float> image_emb = emb_->encode({description});
    size_t image_rows = 1;

    json matches = json::array();
    // 调试捕获：逐规则得分明细（未命中/冷却中的规则也算分、也记录），match 末尾挂到快照
    json dbg_rules = json::array();
    for (const auto & rule : rules_) {
        std::string id = getStr(rule, "id");
        double interval = ruleNumber(rule, "interval", 60);
        auto lt = last_trigger_.find(id);
        bool in_cooldown = lt != last_trigger_.end() && now - lt->second < interval;

        // 调试明细：本规则的静态信息先填好，得分算完再补 score/status
        json d;
        d["rule_name"] = getStr(rule, "name");
        d["threshold"] = round4(ruleNumber(rule, "threshold", 0.5));
        d["hit"] = false;

        double best_positive_score = 0.0;
        std::string best_positive_text;
        json positive_scores = json::array();

        auto pe = rule_emb_.find(id);
        if (pe == rule_emb_.end() || pe->second.n == 0) {
            d["status"] = "no_embedding";   // 规则无正样本向量，不打分
            dbg_rules.push_back(d);
            continue;
        }
        const EmbMat & pos = pe->second;
        size_t best_idx = 0;
        float best_raw = -1e30f;
        for (size_t r = 0; r < pos.n; r++) {
            const float * row = pos.v.data() + r * pos.dim;
            float s = image_rows ? -1e30f : 0.0f;
            for (size_t c = 0; c < image_rows; c++) {   // 对每个分句取 max
                const float * cv = image_emb.data() + c * pos.dim;
                float sc = 0;
                for (size_t k = 0; k < pos.dim; k++) sc += row[k] * cv[k];
                if (sc > s) s = sc;
            }
            positive_scores.push_back(round4(s));
            if (s > best_raw) { best_raw = s; best_idx = r; }
        }
        best_positive_score = best_raw;
        auto pt = pos_texts_.find(id);
        if (pt != pos_texts_.end() && best_idx < pt->second.size())
            best_positive_text = pt->second[best_idx];

        double threshold = ruleNumber(rule, "threshold", 0.5);
        bool passed = best_positive_score >= threshold;

        // ===== 二次核验（Qwen3-Reranker）：BGE 达标的规则再核一道 =====
        // 启用条件：Reranker 可用 && 规则字段 rerank_threshold>0（未设/0=关闭，存量规则零变化）。
        // 冷却中照跑（would_hit 须反映核验结果）但不触发。
        // query=最高分正样本文本，document=本帧 VLM 描述。P<0（rkllm 失败）放行：
        // 核验故障不阻断告警链路。耗时 ~231ms/次，只有 BGE 过关的规则才会调用，成本有界。
        double rerank_thr = ruleNumber(rule, "rerank_threshold", 0);
        bool rerank_checked = false;
        double rerank_p = -1.0;
        if (rerank_thr > 0) d["rerank_threshold"] = round4(rerank_thr);
        if (reranker_ && reranker_->ok() && rerank_thr > 0 && passed) {
            // Reranker 是独立 rkllm 实例，必须过 describer 的 NPU 门：与 VLM 生成/
            // 建库 visionPool 并发提交会挂死 rknpu 驱动（见 vlm_describer.h npuGate 注释）。
            std::lock_guard<std::mutex> npu_lk(vlm_->npuGate());
            rerank_p = reranker_->rerank(best_positive_text, description);
            rerank_checked = true;
            d["rerank_score"] = rerank_p >= 0 ? json(round4(rerank_p)) : json();
            if (rerank_p >= 0 && rerank_p < rerank_thr) passed = false;
        }
        bool rerank_blocked = rerank_checked && rerank_p >= 0 && rerank_p < rerank_thr;

        // ===== 融合裁判「看图裁判」：三路信号四分区（fusion.h；12-29 接线）=====
        // shadow=照常计算但只留痕（passed 不动）；active=decide() 说了算。
        // T3 救回不过 rerank：漏检约半壁描述段没写属性，文本复核必杀（12-25 误差归因）。
        fusion::Decision fd;
        bool fused = false;
        bool alert_final = passed;
        if (fusion_on_) {
            fused = true;
            int fver = fusion::kNoVerdict;
            auto fit = std::find(fids.begin(), fids.end(), id);   // id→编号（与 prompt 渲染同序）
            if (fit != fids.end() && (size_t)(fit - fids.begin()) < dr.verdicts.size()) {
                fver = dr.verdicts[(size_t)(fit - fids.begin())];
                d["fusion_num"] = (int)(fit - fids.begin()) + 1;
            }
            double p_f = (fver == fusion::kYes) ? 1.0 : 0.0;   // logit 版在此换连续分（Phase 2）
            d["fusion_verdict"] = fusion::verdictName(fver);
            d["fusion_score"] = round4(p_f);
            fusion::Signals sig;
            sig.old_alert = passed;
            sig.bge_score = best_positive_score;
            sig.rerank_checked = rerank_checked;
            sig.rerank_p = rerank_p;
            sig.rerank_thr = rerank_thr;
            sig.verdict = fver;
            sig.p_f = p_f;
            sig.strong_thr = cfg_.fusion_strong_thr;
            sig.weak_thr = cfg_.fusion_weak_thr;
            sig.weak_bge_support = cfg_.fusion_weak_bge_support;
            sig.t2_rerank_thr = cfg_.fusion_t2_rerank_thr;
            fd = fusion::decide(sig);
            d["fusion_zone"] = fd.zone;
            d["fusion_alert"] = fd.alert;
            if (fd.note && *fd.note) d["fusion_note"] = fd.note;
            if (cfg_.fusion_mode == "active") alert_final = fd.alert;
        }
        // 老路会告警、decide 判不告警 = T2 拦下（shadow 时 alert_final 不变，不误标）
        bool fusion_t2_blocked = fused && passed && !fd.alert &&
                                 cfg_.fusion_mode == "active";

        // 调试明细入表：状态区分 命中/低于阈值/核验未过/融合T2拦下/冷却中
        d["score"] = round4(best_positive_score);
        if (in_cooldown) {
            d["status"] = "cooldown";
            d["would_hit"] = alert_final;
        } else if (alert_final) {
            d["status"] = "hit";
            d["hit"] = true;
        } else if (fusion_t2_blocked) {
            d["status"] = "fusion_t2_rejected";
        } else if (rerank_blocked) {
            d["status"] = "rerank_rejected";
        } else {
            d["status"] = "below_threshold";
        }
        d["positive_list"] = pos_texts_.count(id) ? json(pos_texts_[id]) : json::array();
        d["positive_scores"] = positive_scores;
        dbg_rules.push_back(d);
        if (!alert_final || in_cooldown) continue;   // 冷却中只记分不触发，与旧行为一致

        // 先备份旧冷却时刻再覆盖：朝向过滤在 match 之后才丢弃命中，
        // 被丢弃的规则靠 undoTrigger 还原到这里（丢弃的命中不该启动冷却）
        auto prev_lt = last_trigger_.find(id);
        cooldown_backup_[id] = prev_lt == last_trigger_.end() ? -1.0 : prev_lt->second;
        last_trigger_[id] = now;

        json m;
        m["rule_id"] = id;
        m["rule_name"] = getStr(rule, "name");
        m["positive"] = best_positive_text;
        m["positive_list"] = d["positive_list"];
        m["positive_scores"] = positive_scores;
        m["final_score"] = round4(best_positive_score);
        if (rerank_checked) {   // 命中的规则也带上核验分，告警/检测日志可追溯
            m["rerank_score"] = rerank_p >= 0 ? json(round4(rerank_p)) : json();
            m["rerank_threshold"] = round4(rerank_thr);
        }
        if (fused) {            // 看图裁判痕迹（救回/双证/抬阈放行 一目了然）
            m["fusion_verdict"] = d["fusion_verdict"];
            m["fusion_score"] = d["fusion_score"];
            m["fusion_zone"] = fd.zone;
            m["fusion_rescued"] = fd.rescued;
        }
        m["description"] = description;
        m["base_description"] = description;
        m["description_zh"] = dr.zh;
        m["attributes"] = (head_on_ && !dr.attrs.empty()) ? json(dr.attrs) : json::array();  // 属性头仅展示，不参与匹配
        matches.push_back(m);
    }
    dbg_snapshot_["rules"] = dbg_rules;   // 逐规则得分明细（含未命中），随快照进 /debug
    return matches;
}

void Matcher::undoTrigger(const std::vector<std::string> & rule_ids) {
    if (rule_ids.empty()) return;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto & id : rule_ids) {
        auto bk = cooldown_backup_.find(id);
        if (bk == cooldown_backup_.end()) continue;   // 本次 match 未触发该规则，无可回滚
        if (bk->second < 0) last_trigger_.erase(id);  // 触发前本无冷却 → 直接清除
        else last_trigger_[id] = bk->second;          // 还原为触发前的旧冷却时刻
        cooldown_backup_.erase(bk);
    }
}
