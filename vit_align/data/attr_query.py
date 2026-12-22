# -*- coding: utf-8 -*-
"""属性标注 -> 中文短 query 生成（模板词表 configs/attr_lexicon.yaml）。

json 条目带 54~55 个 0/1/-1 属性列（Female/ShortSleeve/ublack…），本模块把
正属性拼成十几个字的属性罗列式短句，模拟线上短 query 分布：

    一名中年人女性行人，戴眼镜，背双肩包，上装白色短袖，下装黑色长裤。

canon（canonical）形态 = 词表序全属性，作评测口径；带 seed 的变体 = 随机丢
属性 + 子句乱序，作训练增强。SYNTH/PAB 属性全 -1，生成不出 query（跳过）。

约定：-1 跳过；词表里没有的列（hair_length/Front/Side/Back 及路径列）忽略。

span 短 query（本文件下半部）：长描述按标点切子句，内容天然出词表，
覆盖 SYNTH/PAB 等无属性库。12-18 抽样实测：收紧规则下纯背景错位残留 <1%。
"""
import math
import os
import random
import re

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEXICON_PATH = os.path.join(ROOT, "configs", "attr_lexicon.yaml")
# 非属性列黑名单（19w/T4V 多 attributes_path；其余为历史字段）
NON_ATTR_KEYS = {"image_path", "text_path", "text_path_src", "id",
                 "attributes_path", "captions", "text"}
# 性别/年龄列：不进属性子句，由 gender_age_of 融合进主语
GENDER_AGE_KEYS = {"Female", "AgeOver60", "Age18-60", "AgeLess18"}


def load_lexicon(path=LEXICON_PATH):
    """-> dict[attr_key -> 中文短语]，迭代序即 canon 子句序（分组：人群/配件/服装/颜色）。"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def pos_attrs(entry, lexicon):
    """条目正属性（值==1 且在词表内）按词表序 -> [短语]。性别/年龄走主语不进子句。"""
    return [lexicon[k] for k in lexicon if k not in GENDER_AGE_KEYS
            and str(entry.get(k, "-1")) == "1"]


def render(phrase_attrs, gender_age):
    """短语列表 -> 自然短句。gender_age 如 '中年女性'（可空）。"""
    who = f"一名{gender_age}行人" if gender_age else "一名行人"
    return who + "".join("，" + p for p in phrase_attrs) + "。"


def gender_age_of(entry):
    """Female + 年龄段 -> '中年女性'/'男性' 等；无标注则空。"""
    female = str(entry.get("Female", "-1"))
    seg = {"AgeLess18": "小孩", "Age18-60": "中年", "AgeOver60": "老年"}
    seg_txt = next((v for k, v in seg.items() if str(entry.get(k, "-1")) == "1"), "")
    if female == "1":
        g = "女性"
    elif female == "0":
        g = "男性"
    else:
        g = ""
    if not g:                       # 性别未知时年龄段也别硬贴（"中年行人"尚可，"小孩行人"不通）
        return seg_txt if seg_txt == "小孩" else ""
    if seg_txt == "小孩":
        return "小" + g
    return seg_txt + g


def canon_query(entry, lexicon):
    """评测口径：全属性、词表序，不做任何随机化。正属性<2 -> None。"""
    pa = pos_attrs(entry, lexicon)
    if len(pa) < 2:
        return None
    return render(pa, gender_age_of(entry))


def variant_queries(entry, lexicon, rng, k=2, keep_ratio=0.6, min_keep=2):
    """训练变体 x k：随机保留 >=keep_ratio 的正属性（至少 min_keep 个）+ 子句乱序。
    正属性 < max(min_keep, 2) 时返回空列表。"""
    pa = pos_attrs(entry, lexicon)
    need = max(min_keep, 2)
    if len(pa) < need:
        return []
    out = []
    lo = max(min_keep, int(math.ceil(len(pa) * keep_ratio)))  # docstring「>=keep_ratio」→ 下界取 ceil
    lo = min(lo, len(pa))
    for _ in range(k):
        # 在 [lo, len(pa)] 区间随机取保留个数：原实现用 max() 三值取大、而第三项上界就是
        # len(pa)，导致 n 极大概率=全量，随机降属性形同虚设、变体≈canon。改为区间随机，
        # 才能真正产出属性子集增强（n<len(pa) 时确有空缺）；rng.sample 同时完成子集+乱序。
        n = rng.randint(lo, len(pa))
        keep = rng.sample(pa, n)
        out.append(render(keep, gender_age_of(entry)))
    return out


def attr_combo_key(entry):
    """条目属性向量指纹（词表内列的 0/1/-1 串），同 key = 可生成完全相同的 query。"""
    return tuple(str(entry.get(k, "-1")) for k in entry
                 if k not in NON_ATTR_KEYS and k != "hair_length")


# ---------- span 短 query：长描述切子句（内容天然出词表，治"短风格×词表外"盲区） ----------
# 收紧规则来源：12-18 八库抽样（6k 条/库）实测——裸字级人物词下纯背景错位子句
# 占保留集 8~27%；换"词组级视觉词 + 穿着动词 + 背景黑名单"后观测为 0（真实率<1%）。
SPAN_SPLIT = re.compile(r"[，。；！？]")       # 一级切分
SPAN_SPLIT2 = re.compile(r"[、]")            # 超长段再按顿号细切（MARS 服装罗列）
# 元话语：图注套话/推测引导语，无对齐价值
SPAN_META = re.compile(
    r"这张图片|图片中显示|图片展示|图片描绘|图片显示|根据[他她它这其]|可以判断|整个场景|整体氛围"
    r"|生动地展现|所处?的?环境|画面中|无法看到|没有其他行人|可能是[一家]?")
# 背景/场景词：行人裁剪图里不存在，且句中无穿着动词时判纯背景错位（教错对齐，杀）
SPAN_BG = re.compile(
    r"背景|身后|墙上|墙面|墙边|地面|地板|天花板|门框|楼梯|扶梯|走廊|通道|街道|马路|店铺|商店"
    r"|橱窗|桌子|椅子|沙发|床|汽车|轿车|公交|摩托|自行车|电动车|植物|盆栽|树木|海报|广告牌"
    r"|标志|图案|logo|文字|电梯|远处|窗户|玻璃|栏杆|柱子")
# 人物视觉词（词组级，不用裸字——裸"背"会命中"背景"）
SPAN_VIS = re.compile(
    r"衬衫|T恤|毛衣|卫衣|外套|夹克|风衣|大衣|羽绒服|马甲|背心|吊带|西装|制服|睡衣|婚纱|帽"
    r"|眼镜|墨镜|口罩|围巾|领带|手套|袜|鞋|靴|凉鞋|拖鞋|裤|裙|背包|双肩包|单肩包|手提包|挎包"
    r"|头发|发型|短发|长发|白发|打伞|伞|行李|男|女|童|孩|老人|中年|年轻|行人")
# 穿着/携带动词（"背"排除"背景"）
SPAN_ACT = re.compile(r"穿|戴|提|拿|拎|挎|背(?!景)")
SPAN_COLORS = "黑白红蓝绿黄粉紫棕灰橙米金银褐咖藏青深蓝浅"


def span_candidates(cap, min_len=8, max_len=25):
    """长描述 -> 人物相关子句候选。丢元话语；背景词且无穿着动词=纯背景错位，丢；
    须命中人物视觉词/穿着动词/颜色词才保留。"""
    out = []
    raw = []
    for p in SPAN_SPLIT.split(cap):
        p = p.strip()
        if len(p) > max_len:            # 罗列长句按顿号细切，短段保持整段
            raw.extend(q.strip() for q in SPAN_SPLIT2.split(p))
        else:
            raw.append(p)
    for p in raw:
        if not (min_len <= len(p) <= max_len) or SPAN_META.search(p):
            continue
        if SPAN_BG.search(p) and not SPAN_ACT.search(p):
            continue
        if (SPAN_VIS.search(p) or SPAN_ACT.search(p)
                or any(c in p for c in SPAN_COLORS)):
            out.append(p)
    return out


def span_queries(cap, rng, k=2):
    """随机取 k 个子句作训练变体（去重；候选<k 时全取，0 候选返回空）。"""
    cands = list(dict.fromkeys(span_candidates(cap)))
    if not cands:
        return []
    return rng.sample(cands, min(k, len(cands)))


def downsample_by_attrs(entries, cap_per_combo=100):
    """MARS 等高歧义库：同属性组合最多保留 cap 条，防止同串异 id 冲突噪声淹没 loss。
    -> 允许生成的条目下标集合（set）；不可生成（正属性<2）的条目自然不在其中。"""
    # 准入口径必须与 variant_queries 的 pos_attrs 一致（词表内、非性别/年龄），
    # 否则词表外正属性会让不可生成的条目挤占 cap_per_combo 配额。
    seen, keep = {}, set()
    lex = load_lexicon()
    for i, e in enumerate(entries):
        if len(pos_attrs(e, lex)) < 2:
            continue
        key = attr_combo_key(e)
        c = seen.get(key, 0)
        if c < cap_per_combo:
            keep.add(i)
            seen[key] = c + 1
    return keep
