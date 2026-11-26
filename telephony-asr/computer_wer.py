"""计算单个测试集的 CER/WER（单文件脚本）。

打分前先对参考文本和识别文本做文本规范化（TN），详细说明和示例见 README_TN.md。

一、参考文本和识别文本都做的规范化（按执行顺序）：
  1. 字符统一：NFKC（全角转半角）、繁体转简体、英文转小写。
  2. 删除括号注释及其内容：[笑声]、(背景音乐) /（背景音乐）、<|zh|>、【音乐】。
  3. 数字后的英文单位转中文：5kg -> 五千克，100km/h -> 一百千米每小时，36℃ -> 三十六摄氏度；
     kb/mb/gb/tb 保留字母；2g~6g 视为网络制式（5G），不转"克"。
  4. 国家码逐位读：+86 13812345678 -> 加八六 一三八一二三四五六七八。
  5. 年份逐位读：1998年 -> 一九九八年，98年 -> 九八年；10年、20年等时长按数值读。
  6. 分数：1/2 -> 二分之一（2025/11/02 这类连续斜杠不算分数）。
  7. 百分数：50% -> 百分之五十，2.5% -> 百分之二点五。
  8. 时间：6:30 -> 六点三十分，8:00 -> 八点。
  9. 带单位/量词的数字按数值读：12000元 -> 一万两千元，10000人 -> 一万人（年、号、路、室等编号类除外）。
  10. 小数：2.5 -> 二点五（小数部分逐位读）。
  11. 其余整数：五位以上或带前导零逐位读（10086 -> 一零零八六，007 -> 零零七），四位及以下按数值读（1200 -> 一千两百）。
      数值读法中，百/千/万/亿前的二读两：200 -> 两百，2万 -> 两万（2千克、2千米仍读二）。
  12. 标点等非字母数字字符换成空格；连续单个字母合并：P M -> pm。

二、只对识别文本做的读法对齐（参考文本和字数不变，各模型的 CER 分母一致）：
  - 识别文本中的数字、时间、运算符生成多种读法，取与参考文本最接近的一种：
    2025 -> 两千零二十五 / 二零二五，6:30 -> 六点三十分 / 六点三十 / 六点半，8:00 -> 八点 / 八点整 / 八点钟，
    + - × ÷ = ~ / -> 加 / 减、杠、到 / 乘 / 除以 / 等于 / 到 / 每。
  - 两≡二、幺≡一：与参考对应位置的等价字改写成参考文本的写法，不计错误。

三、计分：汉字逐字、英文和数字串按词对齐；errs-<hyp文件名>.txt 第一行的 %WER 对中文即逐字 CER。
    缺失的识别结果按整句删除计入；加 --common-only 只评测两边都有的 uttid。

依赖：pip install kaldialign opencc

用法：
  python computer_wer.py --ref-text <ref text> --hyp-text <hyp text> --exp-dir <输出目录>
"""

import argparse
import itertools
import logging
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, TextIO, Tuple

try:
    import kaldialign
    from opencc import OpenCC
except ImportError:
    raise SystemExit("缺少依赖，请先运行: python -m pip install kaldialign opencc")

# 繁体统一转简体；粤语用字（嘅、喺、啲、冇）不受影响。
T2S = OpenCC("t2s")
DIGITS = "零一二三四五六七八九"
UNITS = ["", "十", "百", "千"]


# ---------------------------------------------------------------- 数字读法
def read_digits(digits: str) -> str:
    """逐位读：2025 -> 二零二五。"""
    return "".join(DIGITS[int(character)] for character in digits)


def read_under_10k(number: int) -> str:
    if number == 0:
        return "零"
    parts: List[str] = []
    zero_pending = False
    for power in range(3, -1, -1):
        digit = number // (10**power) % 10
        if digit == 0:
            if parts:
                zero_pending = True
            continue
        if zero_pending:
            parts.append("零")
            zero_pending = False
        parts.append(DIGITS[digit] + UNITS[power])
    text = "".join(parts)
    # 10~19 读作"十X"而不是"一十X"
    return text[1:] if text.startswith("一十") else text


def _read_value(number: int) -> str:
    if number < 10000:
        return read_under_10k(number)
    for base, name in ((10**8, "亿"), (10**4, "万")):
        if number >= base:
            high, low = divmod(number, base)
            text = _read_value(high) + name
            if low:
                text += ("零" if low < base // 10 else "") + _read_value(low)
            return text


def read_number_value(digits: str) -> str:
    """按数值读：12 -> 十二，105 -> 一百零五，200 -> 两百，20000 -> 两万。"""
    number = int(digits)
    if number >= 10**16:
        return read_digits(digits)
    text = _read_value(number)
    # 与 cn_tn 一致：百/千/万/亿 前、位于开头或紧跟百/千/万之后的"二"读"两"（两百、一千两百、两万；二十、一万零二百不变）
    return re.sub(r"(?<![^百千万亿])二(?=[百千万亿])", "两", text)


def read_number(digits: str) -> str:
    # 长串数字（电话号码、编号）或前导零按位读，其余按数值读。
    if len(digits) >= 5 or (len(digits) > 1 and digits.startswith("0")):
        return read_digits(digits)
    return read_number_value(digits)


def read_decimal(match: re.Match) -> str:
    return read_number(match.group(1)) + "点" + read_digits(match.group(2))


def read_time(match: re.Match) -> str:
    hour, minute = match.group(1), match.group(2)
    text = read_number_value(hour) + "点"
    if minute != "00":
        text += ("零" if minute.startswith("0") else "")
        text += read_number_value(minute) + "分"
    return text


# ---------------------------------------------------------------- 文本规范化规则（参考和识别文本都做，按 text_normalize 的执行顺序）
# ① 括号注释连内容删除：[笑声]、(背景音乐)、<|zh|>、【音乐】；NFKC 之后全角括号（）［］＜＞ 也命中。
_BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>|【[^】]*】")

# ② 数字后的英文单位转中文：5kg -> 5千克、36℃ -> 36摄氏度（NFKC 已把 ℃ 变成 °c）。
#    kb/mb/gb/tb 等数据单位保留字母；2g~6g 视为网络制式（5g 手机），不转"克"。
EN_UNIT_NAMES = {
    "km/h": "千米每小时", "m/s": "米每秒",
    "kg": "千克", "g": "克", "mg": "毫克", "t": "吨",
    "km": "千米", "m": "米", "cm": "厘米", "mm": "毫米", "nm": "纳米",
    "l": "升", "ml": "毫升",
    "kwh": "千瓦时", "kw": "千瓦", "w": "瓦", "mah": "毫安时", "v": "伏",
    "hz": "赫兹", "khz": "千赫兹", "mhz": "兆赫兹", "ghz": "吉赫兹",
    "°c": "摄氏度", "°f": "华氏度", "°": "度",
}
_EN_UNIT = re.compile(
    r"(?<![\da-z.])(\d+(?:\.\d+)?)\s*("
    + "|".join(re.escape(unit) for unit in sorted(EN_UNIT_NAMES, key=len, reverse=True))
    + r")(?![a-z])"
)

# ③ 国家码逐位读：+86 138... -> 加八六 138...（后面须跟 5 位以上号码，8+8 等算式不受影响）。
_PHONE_PLUS = re.compile(r"(?<!\d)(?<!\d )\+(\d{1,4})(?=[ -]?\d{5})")

# ④ 年份逐位读：1998年 -> 一九九八年，98年 -> 九八年；10年、20年（时长）按数值读。
_YEAR = re.compile(r"(?<!\d)(\d{4}|[089]\d)年")

# ⑤ 分数：1/2 -> 二分之一；2025/11/02 这类连续斜杠不算分数。
_FRACTION = re.compile(r"(?<![\d/.])(\d+)/(\d+)(?![\d/.])")

# ⑧ 带单位/量词的数字按数值读：12000元 -> 一万两千元（年除外）；紧跟在字母后的编号（g1234次、pm2.5）不算。
#    量词表 = 常用单位 + cn_tn 的常用量词（去掉卮、簋、锱等古旧量词）；号、路、室等编号类不放进来。
_CN_UNITS = (
    "元|块|角|毛|分|美元|美金|欧元|英镑|日元|韩元|港币|港元|人民币|万|亿|千|百|"
    "个|人|位|名|次|岁|天|小时|秒|周|季|刻|时|日|月|旬|钟|代|辈|世纪|"
    "米|公里|千米|厘米|毫米|分米|微米|纳米|公斤|千克|克|毫克|微克|斤|两|吨|升|毫升|平方|平米|亩|公顷|丈|尺|寸|里|"
    "度|摄氏度|华氏度|瓦|千瓦|伏|赫兹|毫安|倍|"
    "户|家|件|台|部|辆|架|艘|套|张|条|只|本|页|层|栋|座|间|瓶|杯|碗|盒|包|袋|箱|项|篇|首|场|届|批|份|种|款|"
    "颗|粒|株|棵|头|匹|票|笔|例|起|所|支|根|双|对|打|口|片|面|道|段|节|堂|课|回|出|顶|群|队|盘|碟|罐|桶|盆|锅|"
    "壶|盏|担|捆|扎|枝|线|针|管"
)
_LETTER_UNITS = "kb|mb|gb|tb|mbps|gbps"  # 保留字母的单位，前面的数字同样按数值读
_UNIT_NUMBER = re.compile(
    rf"(?<![\da-z.])(\d+)(?:\.(\d+))?(?=[多余几]?(?:{_CN_UNITS}|(?:{_LETTER_UNITS})(?![a-z])))"
)


def read_en_unit(match: re.Match) -> str:
    number, unit = match.group(1), match.group(2)
    if unit == "g" and number in ("2", "3", "4", "5", "6"):
        return match.group(0)
    return number + EN_UNIT_NAMES[unit]


def read_unit_number(match: re.Match) -> str:
    integer, decimal = match.group(1), match.group(2)
    text = read_digits(integer) if len(integer) > 1 and integer.startswith("0") else read_number_value(integer)
    if decimal:
        return text + "点" + read_digits(decimal)
    # 2万 -> 两万、2千 -> 两千、2百元 -> 两百元（与数内的两百、两万一致）；2千克、2千米、2千瓦 仍为二
    following = match.string[match.end():].lstrip("多余几")[:2]
    liang = following[:1] in ("万", "亿") or (following[:1] in ("千", "百") and following not in ("千克", "千米", "千瓦", "百分"))
    return "两" if text == "二" and liang else text


def pre_normalize(text: str) -> str:
    """text_normalize 与识别文本读法候选共用的前置步骤：NFKC/繁转简/小写，然后 ①~⑤。"""
    text = T2S.convert(unicodedata.normalize("NFKC", text)).lower()
    text = _BRACKETS.sub(" ", text)
    text = _EN_UNIT.sub(read_en_unit, text)
    text = _PHONE_PLUS.sub(lambda match: "加" + read_digits(match.group(1)), text)
    text = _YEAR.sub(lambda match: read_digits(match.group(1)) + "年", text)
    return _FRACTION.sub(
        lambda match: read_number_value(match.group(2)) + "分之" + read_number_value(match.group(1)), text
    )


def text_normalize(text: str) -> str:
    """文本规范化：参考文本只做这一步，识别文本还要再做读法对齐。"""
    text = pre_normalize(text)
    # ⑥ 百分数：50% -> 百分之五十，2.5% -> 百分之二点五
    text = re.sub(
        r"(\d+(?:\.\d+)?)%",
        lambda match: "百分之" + re.sub(r"(\d+)\.(\d+)", read_decimal, match.group(1)),
        text,
    )
    # ⑦ 时间：6:30 -> 六点三十分，8:00 -> 八点
    text = re.sub(r"(\d{1,2}):(\d{2})", read_time, text)
    # ⑧ 带单位/量词的数字按数值读
    text = _UNIT_NUMBER.sub(read_unit_number, text)
    # ⑨ 小数：2.5 -> 二点五（小数部分逐位读）
    text = re.sub(r"(\d+)\.(\d+)", read_decimal, text)
    # ⑩ 其余整数：五位以上或前导零逐位读，其余按数值读
    text = re.sub(r"\d+", lambda match: read_number(match.group(0)), text)
    # ⑪ 标点等非字母数字字符变空格
    text = "".join(character if character.isalnum() else " " for character in text)
    # ⑫ 参考文本把缩写拆成单字母（"P M"），模型输出连写（"PM"）：连续单个 ASCII 字母合并。
    text = re.sub(
        r"\b[a-z](?: [a-z]\b)+",
        lambda match: match.group(0).replace(" ", ""),
        text,
        flags=re.ASCII,
    )
    return " ".join(text.split())


def is_chinese(character: str) -> bool:
    code_point = ord(character)
    return (
        0x3400 <= code_point <= 0x4DBF
        or 0x4E00 <= code_point <= 0x9FFF
        or 0xF900 <= code_point <= 0xFAFF
        or 0x20000 <= code_point <= 0x2FA1F
    )


def tokenize(text: str) -> List[str]:
    """汉字逐字成词，字母数字串成词。"""
    tokens: List[str] = []
    buffer: List[str] = []

    def flush() -> None:
        if buffer:
            tokens.append("".join(buffer))
            buffer.clear()

    for character in text:
        if character.isspace():
            flush()
        elif is_chinese(character):
            flush()
            tokens.append(character)
        elif character.isalnum() or character in "'-":
            buffer.append(character)
        else:
            flush()
    flush()
    return tokens


# ---------------------------------------------------------------- 识别文本读法对齐：数字/时间/符号的多种读法
_NUMBER_TOKEN = re.compile(
    # x/* 只有夹在两个数字之间才当乘号（避免误伤 next、expect 等英文单词）
    r"(\d{1,2}):(\d{2})|(\d+)\.(\d+)|\d+|[+×÷=~]|(?<=\d)[xX*](?=\d)|(?<=[\da-z])[-/](?=[\da-z])", re.I
)
_SYMBOL_CANDIDATES = {
    "+": ["加"], "×": ["乘", "乘以"], "x": ["乘", "乘以"], "*": ["乘", "乘以"], "÷": ["除以", "除"],
    "=": ["等于"], "~": ["到", "至"], "-": ["减", "杠", "到"], "/": ["除以", "每"],
}
MAX_CANDIDATES = 64


def _number_readings(digits: str) -> List[str]:
    readings = [read_number(digits)]  # 第一个与 text_normalize 一致
    for alternative in (read_digits(digits), read_number_value(digits) if len(digits) < 9 else None):
        if alternative and alternative not in readings:
            readings.append(alternative)
    return readings


def _token_candidates(match: re.Match) -> List[str]:
    token = match.group(0)
    if match.group(1):  # 时间
        hour, minute = read_number_value(match.group(1)), match.group(2)
        if minute == "00":
            return [hour + "点", hour + "点整", hour + "点钟"]
        minute_text = ("零" if minute.startswith("0") else "") + read_number_value(minute)
        candidates = [hour + "点" + minute_text + "分", hour + "点" + minute_text]
        candidates += {"30": [hour + "点半"], "15": [hour + "点一刻"], "45": [hour + "点三刻"]}.get(minute, [])
        return candidates
    if match.group(3):  # 小数
        return [integer + "点" + read_digits(match.group(4)) for integer in _number_readings(match.group(3))]
    if token.isdigit():
        return _number_readings(token)
    # 运算符：第一个候选为空格（与 text_normalize 删除标点一致）
    return [" "] + _SYMBOL_CANDIDATES.get(token.lower(), [])


def hypothesis_candidates(hypothesis: str) -> List[str]:
    """识别文本的规范化结果及其数字/时间/符号的其他读法，第一个元素等于 text_normalize 结果。"""
    text = pre_normalize(hypothesis)
    text = re.sub(r"(\d+(?:\.\d+)?)%", lambda match: "百分之" + match.group(1), text)
    matches = list(_NUMBER_TOKEN.finditer(text))
    # 第一个候选固定为 text_normalize 结果，保证读法对齐后逐句不会变差
    candidates: List[str] = [text_normalize(hypothesis)]
    if not matches:
        return candidates
    options = [_token_candidates(match) for match in matches]
    for combo in itertools.islice(itertools.product(*options), MAX_CANDIDATES):
        parts, last = [], 0
        for match, choice in zip(matches, combo):
            parts += [text[last:match.start()], choice]
            last = match.end()
        parts.append(text[last:])
        normalized = text_normalize("".join(parts))
        if normalized not in candidates:
            candidates.append(normalized)
    return candidates


# ---------------------------------------------------------------- 识别文本读法对齐：等价字（双向）
EQUIVALENT_CHARS = {"两": "二", "幺": "一"}


def _canonical(tokens: List[str]) -> List[str]:
    return [EQUIVALENT_CHARS.get(token, token) for token in tokens]


def rewrite_equivalent_chars(ref_tokens: List[str], hyp_tokens: List[str]) -> List[str]:
    """与参考对齐后，识别文本中和参考位置对应的等价字（两/二、幺/一）改成参考的写法。"""
    eps = "<eps>"
    out, i, j = [], 0, 0
    for ref_token, hyp_token in kaldialign.align(_canonical(ref_tokens), _canonical(hyp_tokens), eps):
        if hyp_token != eps:
            out.append(ref_tokens[i] if ref_token == hyp_token else hyp_tokens[j])
            j += 1
        if ref_token != eps:
            i += 1
    return out


def normalize_hypothesis_tokens(ref_tokens: List[str], hypothesis: str) -> List[str]:
    """读法对齐：在所有数字/符号读法候选中，取与参考编辑距离最小的一种（平局保留 text_normalize 结果），
    再把等价字改成参考的写法。"""
    canonical_ref = _canonical(ref_tokens)
    best_tokens, best_cost = None, None
    for candidate in hypothesis_candidates(hypothesis):
        tokens = tokenize(candidate)
        cost = kaldialign.edit_distance(canonical_ref, _canonical(tokens))["total"]
        if best_cost is None or cost < best_cost:
            best_tokens, best_cost = tokens, cost
    return rewrite_equivalent_chars(ref_tokens, best_tokens)


def read_text_file(file_path: str) -> Dict[str, str]:
    """读取 uttid text 格式的文件，返回 {uttid: 原始文本}。"""
    results = {}
    with open(file_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)
            if not parts:
                continue
            results[parts[0]] = parts[1] if len(parts) == 2 else ""
    return results


def apply_tn(ref_text: str, hyp_text: str) -> Tuple[List[str], List[str]]:
    """参考和识别文本规范化（识别文本另做读法对齐）后切分为 token（汉字逐字、字母数字串成词）。"""
    ref_tokens = tokenize(text_normalize(ref_text))
    return ref_tokens, normalize_hypothesis_tokens(ref_tokens, hyp_text)


def write_error_stats(
    f: TextIO,
    test_set_name: str,
    results: List[Tuple[str, List[str], List[str]]],
    enable_log: bool = True,
    sclite_mode: bool = False,
) -> float:
    """写出 WER、错误统计和逐句对齐细节。

    逐句细节示例：
        THE ASSOCIATION OF (EDISON->ADDISON) ILLUMINATING COMPANIES   替换
        FOR THE FIRST DAY (SIR->*) I THINK                            删除
    """
    subs: Dict[Tuple[str, str], int] = defaultdict(int)
    ins: Dict[str, int] = defaultdict(int)
    dels: Dict[str, int] = defaultdict(int)

    # `words` stores counts per word, as follows:
    #   corr, ref_sub, hyp_sub, ins, dels
    words: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    num_corr = 0
    ERR = "*"

    for cut_id, ref, hyp in results:
        ali = kaldialign.align(ref, hyp, ERR, sclite_mode=sclite_mode)
        for ref_word, hyp_word in ali:
            if ref_word == ERR:
                ins[hyp_word] += 1
                words[hyp_word][3] += 1
            elif hyp_word == ERR:
                dels[ref_word] += 1
                words[ref_word][4] += 1
            elif hyp_word != ref_word:
                subs[(ref_word, hyp_word)] += 1
                words[ref_word][1] += 1
                words[hyp_word][2] += 1
            else:
                words[ref_word][0] += 1
                num_corr += 1
    ref_len = sum([len(r) for _, r, _ in results])
    sub_errs = sum(subs.values())
    ins_errs = sum(ins.values())
    del_errs = sum(dels.values())
    tot_errs = sub_errs + ins_errs + del_errs
    tot_err_rate = "%.2f" % (100.0 * tot_errs / ref_len if ref_len else 0.0)

    if enable_log:
        logging.info(
            f"[{test_set_name}] %WER {tot_err_rate}% "
            f"[{tot_errs} / {ref_len}, {ins_errs} ins, "
            f"{del_errs} del, {sub_errs} sub ]"
        )

    print(f"%WER = {tot_err_rate}", file=f)
    print(
        f"Errors: {ins_errs} insertions, {del_errs} deletions, "
        f"{sub_errs} substitutions, over {ref_len} reference "
        f"words ({num_corr} correct)",
        file=f,
    )
    print(
        "Search below for sections starting with PER-UTT DETAILS:, "
        "SUBSTITUTIONS:, DELETIONS:, INSERTIONS:, PER-WORD STATS:",
        file=f,
    )

    print("", file=f)
    print("PER-UTT DETAILS: corr or (ref->hyp)  ", file=f)
    for cut_id, ref, hyp in results:
        ali = kaldialign.align(ref, hyp, ERR, sclite_mode=sclite_mode)

        num_ref_words = len(ref)
        num_errors = sum(1 for ref_word, hyp_word in ali if ref_word != hyp_word)
        wer = num_errors / num_ref_words if num_ref_words > 0 else 0

        # 合并相邻的连续错误，如 (A->*) (B->C) 合并为 (A B->C)
        ali = [[[x], [y]] for x, y in ali]
        for i in range(len(ali) - 1):
            if ali[i][0] != ali[i][1] and ali[i + 1][0] != ali[i + 1][1]:
                ali[i + 1][0] = ali[i][0] + ali[i + 1][0]
                ali[i + 1][1] = ali[i][1] + ali[i + 1][1]
                ali[i] = [[], []]
        ali = [
            [
                list(filter(lambda a: a != ERR, x)),
                list(filter(lambda a: a != ERR, y)),
            ]
            for x, y in ali
        ]
        ali = list(filter(lambda x: x != [[], []], ali))
        ali = [
            [
                ERR if x == [] else " ".join(x),
                ERR if y == [] else " ".join(y),
            ]
            for x, y in ali
        ]

        print(
            f"{cut_id} ||  {wer*100:.2f}%  || "
            + " ".join(
                (
                    ref_word if ref_word == hyp_word else f"({ref_word}->{hyp_word})"
                    for ref_word, hyp_word in ali
                )
            ),
            file=f,
        )
    print("", file=f)
    print("SUBSTITUTIONS: count ref -> hyp", file=f)

    for count, (ref, hyp) in sorted([(v, k) for k, v in subs.items()], reverse=True):
        print(f"{count}   {ref} -> {hyp}", file=f)

    print("", file=f)
    print("DELETIONS: count ref", file=f)
    for count, ref in sorted([(v, k) for k, v in dels.items()], reverse=True):
        print(f"{count}   {ref}", file=f)

    print("", file=f)
    print("INSERTIONS: count hyp", file=f)
    for count, hyp in sorted([(v, k) for k, v in ins.items()], reverse=True):
        print(f"{count}   {hyp}", file=f)

    print("", file=f)
    print("PER-WORD STATS: word  corr tot_errs count_in_ref count_in_hyp", file=f)
    for _, word, counts in sorted(
        [(sum(v[1:]), k, v) for k, v in words.items()], reverse=True
    ):
        (corr, ref_sub, hyp_sub, ins_count, del_count) = counts
        word_errs = ref_sub + hyp_sub + ins_count + del_count
        ref_count = corr + ref_sub + del_count
        hyp_count = corr + hyp_sub + ins_count

        print(f"{word}   {corr} {word_errs} {ref_count} {hyp_count}", file=f)
    return float(tot_err_rate)


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--ref-text", type=str, required=True, help="包含参考文本的文件路径，格式为 uttid txt。"
    )
    parser.add_argument(
        "--hyp-text", type=str, required=True, help="包含识别文本的文件路径，格式为 uttid txt。"
    )
    parser.add_argument(
        "--exp-dir", type=str, default="wer_res", help="实验结果保存的目录。"
    )
    parser.add_argument(
        "--common-only",
        action="store_true",
        help="只评测 ref 与 hyp 都有的 uttid；默认评测全部 ref，缺失的 hyp 按空串计（全删除）。",
    )
    args = parser.parse_args()

    exp_dir = Path(args.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        filename=f"{exp_dir}/log-wer-calculation.log",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    logging.info("开始计算 CER/WER")
    logging.info(args)

    suffix = Path(args.hyp_text).stem

    ref_results = read_text_file(args.ref_text)
    hyp_results = read_text_file(args.hyp_text)
    print(f"ref_results: {len(ref_results)}; hyp_results: {len(hyp_results)}")
    if args.common_only:
        uttids = sorted(set(ref_results) & set(hyp_results))
    else:
        uttids = sorted(ref_results)
    missing = len(set(ref_results) - set(hyp_results))
    print(f"len uttid list: {len(uttids)}; missing hyp: {missing}")
    logging.info(f"scored uttids: {len(uttids)}; missing hyp: {missing}")

    results = []
    for uttid in uttids:
        ref_tokens, hyp_tokens = apply_tn(ref_results[uttid], hyp_results.get(uttid, ""))
        results.append((uttid, ref_tokens, hyp_tokens))

    errs_filename = exp_dir / f"errs-{suffix}.txt"
    with open(errs_filename, "w", encoding="utf-8") as f:
        wer = write_error_stats(f, "test-set", results, enable_log=True)
        print(f"词错误率 (WER): {wer}", file=f)
    print(f"词错误率 (WER): {wer}")

    logging.info(f"详细的错误统计信息已写入 {errs_filename}")
    logging.info(f"词错误率 (WER): {wer}")
    logging.info("完成!")


if __name__ == "__main__":
    main()
