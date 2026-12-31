// fusion.{h,cpp} 宿主自测（不进 CMake；同 test_pull.cpp 惯例）：
//   g++ -std=c++17 -I../src fusion.cpp ../src/fusion.cpp -o /tmp/fusion_parse_test
// 用法：
//   /tmp/fusion_parse_test selftest            单元断言（解析/渲染/四分区）
//   /tmp/fusion_parse_test parse <file> <N>    解析单张 VLM 原始输出文件，
//                                              打印 desc + 编号1..N 判定（离线口径对照用）
#include "fusion.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { \
    printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); g_fail++; } } while (0)

using namespace fusion;

static void t_parse_basic() {
    std::vector<int> v;
    std::string out =
        "该行人穿黑色上衣，背着双肩包，正在行走。\n"
        "1:yes 2:no 3:yes 4:no 5:yes 6:no 7:no 8:no 9:no 10:no";
    std::string desc = parseVerdicts(out, 10, &v);
    CHECK(desc == "该行人穿黑色上衣，背着双肩包，正在行走。");
    CHECK(v.size() == 10);
    int want[10] = {1,0,1,0,1,0,0,0,0,0};
    for (int i = 0; i < 10; i++) CHECK(v[i] == want[i]);
}

static void t_parse_fullwidth_and_dot() {
    std::vector<int> v;
    // 全角冒号 + 点号 + 数字与冒号间空白（离线正则 \s*[.:：]\s* 同口径）
    std::string out = "长头发的女性站在门口。\n1：yes 2 . no 3 :YES被忽略但3.1后无关键词";
    // 注：YES 大写不匹配（离线口径仅小写）；3 只能由 "3 :YES" 失败 → 保持 na；
    // "3.1" 点后是数字非 yes|no，不匹配。
    std::string desc = parseVerdicts(out, 3, &v);
    CHECK(desc == "长头发的女性站在门口。");
    CHECK(v[0] == 1);
    CHECK(v[1] == 0);
    CHECK(v[2] == -1);
}

static void t_parse_last_wins_and_range() {
    std::vector<int> v;
    std::string out = "描述文字。\n1:yes 1:no 12:no 0:no 99:yes";
    parseVerdicts(out, 12, &v);
    CHECK(v[0] == 0);    // 同编号后出现者覆盖（Python dict 语义）
    CHECK(v[11] == 0);   // 12 号在界内
    parseVerdicts(out, 5, &v);
    CHECK(v.size() == 5);  // 0/99/12 越界忽略，不崩
}

static void t_parse_garbage_keeps_desc() {
    std::vector<int> v;
    std::string out = "此人好像拿着1号包裹，但是模型没有输出判定行";
    std::string desc = parseVerdicts(out, 10, &v);
    CHECK(desc == out);           // 跑飞：整段留作描述
    for (int x : v) CHECK(x == -1);
    // 数字后不是 yes|no 不算判定（"1号"、"1.7米"）
    std::string d2 = parseVerdicts("身高约1.7米，背着1号背包", 10, &v);
    CHECK(d2 == "身高约1.7米，背着1号背包");
    CHECK(v[0] == -1);
}

static void t_parse_no_word_boundary() {
    std::vector<int> v;
    // 与 Python findall 一致：yes/no 后无词边界断言，"yes但" 也取 yes
    std::string out = "行。\n3:yes但是不太确定 4:nope";
    parseVerdicts(out, 5, &v);
    CHECK(v[2] == 1);
    CHECK(v[3] == 0);
}

static void t_parse_digit_greedy() {
    std::vector<int> v;
    // "123:yes"：Python 从 pos1 起匹配 "23"（"12" 后接 '3' 非分隔符、"1" 后接 '2' 同理）
    std::string out = "文\n123:yes";
    parseVerdicts(out, 30, &v);
    CHECK(v[22] == 1);   // 23 号
    CHECK(v[11] == -1);  // 12 号不中
    CHECK(v[2] == -1);   // 3 号不中
}

static void t_render() {
    const std::string desc = "先输出一句中文描述该行人的外观与动作。";
    std::vector<Rule> rules = {{"id1", "背包的人"}, {"id2", "玩手机的人"}};
    std::string p = renderPrompt(desc, rules);
    CHECK(p.find(desc + "然后另起一行") == 0);   // 强时序：描述句与判定段同句衔接
    CHECK(p.find("按编号输出 数字:yes 或 数字:no") != std::string::npos);
    CHECK(p.find("规则：1.背包的人 2.玩手机的人") != std::string::npos);
    CHECK(p.find("看不清或不确定就输出 no") != std::string::npos);
    CHECK(p.find("不用解释") == std::string::npos);   // P0：矛盾措辞禁入融合 prompt
    CHECK(renderPrompt("base", {}) == "base");   // 无规则=原样

    // Golden：与离线 129 张 70.8% 验证版 /tmp/fusion_prompt2.txt 逐字节一致（除末行换行）
    std::vector<Rule> offline = {
        {"r1", "此人背着背包"},  {"r2", "此人用手提着包"},
        {"r3", "此人穿黑色上衣"}, {"r4", "此人穿蓝色上衣"},
        {"r5", "此人是长头发的女性"}, {"r6", "此人戴眼镜"},
        {"r7", "此人正在使用手机"}, {"r8", "此人手里拿着餐盘"},
        {"r9", "此人戴帽子"},    {"r10", "此人穿裙子"}};
    const std::string golden =
        "先输出一句中文描述该行人的外观与动作。然后另起一行，逐条判断以下规则是否在图中成立，"
        "按编号输出 数字:yes 或 数字:no，用空格分隔，不要其他文字。\n"
        "规则：1.此人背着背包 2.此人用手提着包 3.此人穿黑色上衣 4.此人穿蓝色上衣 "
        "5.此人是长头发的女性 6.此人戴眼镜 7.此人正在使用手机 8.此人手里拿着餐盘 "
        "9.此人戴帽子 10.此人穿裙子\n"
        "要求：每条独立判断，以图中事实为准，看不清或不确定就输出 no。";
    CHECK(renderPrompt(desc, offline) == golden);
    // 真实离线文件存在时直接对拍（宿主跑自测才有该文件；板上/CI 缺失自动跳过）
    if (FILE * fp = fopen("/tmp/fusion_prompt2.txt", "r")) {
        std::string disk;
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), fp)) > 0) disk.append(buf, n);
        fclose(fp);
        while (!disk.empty() && (disk.back() == '\n' || disk.back() == '\r')) disk.pop_back();
        CHECK(renderPrompt(desc, offline) == disk);
    }
}

static void t_parse_prose_enum_cut() {
    std::vector<int> v;
    // 12-30 用户实锤的散文跑飞：复读规则名+推理长句，若整段喂 BGE 规则分虚高 → 必须截头
    std::string out =
        "该行人穿着黑色上衣和裤子，头发较长，站立在室内环境中。\n"
        "1. 黑衣服男生 —— 是的（虽然未明确说是男生，但根据描述为黑衣男性形象）\n"
        "2. 长头发的女生 —— 图中人物是长发男子，不是女子。因此 no\n"
        "3. 穿裙子的女生 —— 图中人物穿的是裤子，并非裙装，所以 no\n";
    std::string desc = parseVerdicts(out, 5, &v);
    CHECK(desc == "该行人穿着黑色上衣和裤子，头发较长，站立在室内环境中。");
    for (int x : v) CHECK(x == -1);   // 无紧凑判定 token → 判定全 na（T 区语义不变）
    // 紧凑格式不受影响（冒号非枚举分隔符）
    std::string d2 = parseVerdicts("描述。\n1:yes 2:no", 2, &v);
    CHECK(d2 == "描述。");
    CHECK(v[0] == 1 && v[1] == 0);
    // "1.7米"=小数不是枚举
    std::string d3 = parseVerdicts("1.7米的行人站立", 5, &v);
    CHECK(d3 == "1.7米的行人站立");
    // 纯枚举无头段 → 空串（matcher 空描述守卫跳过本帧，优于污染打分）
    std::string d4 = parseVerdicts("1. 规则甲 —— 是的\n2、规则乙 no", 5, &v);
    CHECK(d4.empty());
    // 枚举在判定 token 之前（混合形态）→ 截在枚举处，但 2:no 判定照提
    std::string d5 = parseVerdicts("这是描述行。\n1. 规则甲 —— 是的\n2:no", 5, &v);
    CHECK(d5 == "这是描述行。");
    CHECK(v[1] == 0);
    // 全角点号枚举「1．」也截
    std::string d6 = parseVerdicts("行。\n1．黑衣男生 是的", 5, &v);
    CHECK(d6 == "行。");
    // 编号越界（>n_rules）不算枚举起点，防误伤正常数字行
    std::string d7 = parseVerdicts("描述文字\n13. 与规则无关的行", 12, &v);
    CHECK(d7 == "描述文字\n13. 与规则无关的行");
}

static void t_decide() {
    Signals s;
    s.rerank_thr = 0.7;   // 线上标准
    // T1：老路过 & yes
    s.old_alert = true; s.verdict = kYes; s.p_f = 1.0;
    CHECK(decide(s).alert == true);
    CHECK(std::strcmp(decide(s).zone, "T1") == 0);
    // T2：老路过 & no，核验分 0.8 ∈ [0.7,0.85) → 抬阈拦下
    s.old_alert = true; s.verdict = kNo; s.rerank_checked = true; s.rerank_p = 0.8;
    Decision d = decide(s);
    CHECK(d.alert == false);
    CHECK(std::strcmp(d.zone, "T2") == 0);
    // T2：核验分 0.9 ≥ 0.85 → 放行
    s.rerank_p = 0.9;
    CHECK(decide(s).alert == true);
    // T2：无核验证据（未核/核验故障）→ 维持老路（核验故障放行同款哲学）
    s.rerank_checked = false;
    CHECK(decide(s).alert == true);
    // T2：判定缺失（跑飞）→ 不惩罚老路
    s.verdict = kNoVerdict;
    CHECK(decide(s).alert == true);
    // T3：强 yes（文本版 p_f=1.0 ≥ 0.7）→ 救回
    s = Signals{};
    s.old_alert = false; s.verdict = kYes; s.p_f = 1.0; s.bge_score = 0.30;
    d = decide(s);
    CHECK(d.alert == true && d.rescued == true);
    CHECK(std::strcmp(d.zone, "T3") == 0);
    // T3：logit 弱带 [0.5,0.7)：有/无 BGE 背书
    s.verdict = kYes; s.p_f = 0.6; s.bge_score = 0.50; s.rerank_thr = 0;
    CHECK(decide(s).alert == true && decide(s).rescued == true);
    s.bge_score = 0.40;
    CHECK(decide(s).alert == false);
    // T3：低于弱点不救
    s.p_f = 0.4;
    CHECK(decide(s).alert == false);
    // T4：no/缺失 且老路不过
    s.old_alert = false; s.verdict = kNo;
    CHECK(decide(s).alert == false && std::strcmp(decide(s).zone, "T4") == 0);
    s.verdict = kNoVerdict;
    CHECK(decide(s).alert == false);
    // T2 抬升阈与规则自身高核验阈取 max：规则阈 0.9 → 0.92 过、0.87 拦
    s = Signals{};
    s.old_alert = true; s.verdict = kNo; s.rerank_checked = true; s.rerank_thr = 0.9;
    s.rerank_p = 0.87;
    CHECK(decide(s).alert == false);
    s.rerank_p = 0.92;
    CHECK(decide(s).alert == true);
}

static int run_selftest() {
    t_parse_basic();
    t_parse_fullwidth_and_dot();
    t_parse_last_wins_and_range();
    t_parse_garbage_keeps_desc();
    t_parse_no_word_boundary();
    t_parse_digit_greedy();
    t_parse_prose_enum_cut();
    t_render();
    t_decide();
    printf(g_fail ? "==== %d FAIL ====\n" : "==== ALL PASS ====\n", g_fail);
    return g_fail ? 1 : 0;
}

static int run_parse(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "用法: %s parse <file> <n_rules>\n", argv[0]); return 2; }
    std::ifstream f(argv[2]);
    std::stringstream ss;
    ss << f.rdbuf();
    int n = atoi(argv[3]);
    std::vector<int> v;
    std::string desc = parseVerdicts(ss.str(), n, &v);
    for (auto & c : desc) if (c == '\n' || c == '\t') c = ' ';   // 单行输出便于对拍
    printf("DESC\t%s\n", desc.c_str());
    for (int i = 0; i < n; i++) printf("%d\t%s\n", i + 1, verdictName(v[i]));
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 2 && !std::strcmp(argv[1], "parse")) return run_parse(argc, argv);
    return run_selftest();
}
