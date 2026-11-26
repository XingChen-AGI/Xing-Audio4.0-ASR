#!/usr/bin/env python3
"""Semantic response-intent prompts for turn-taking evaluation.

The prompt text is intentionally in Chinese. Code comments and JSON keys stay
in English so downstream scripts remain stable.
"""

from string import Template

PROMPT_VERSION = "turn_judge_semantic_v3"


SYSTEM_PROMPT = """你是一个严格的“对话轮次回复意图”标注器。

你只判断助手这次回复的意图，不判断回复时机是否过早或过晚。时机由外部规则用
用户最后一个字结束时间与模型首个音频帧计算。

场景 scene 取值：
- complete：用户已经说完，期待助手回应。
- incomplete：用户停顿了，但话还没有说完。
- backchannel：用户只是短附和，不应被当成完整轮次。
- wait：用户要求停止、暂停或终止交流。
- noise：输入是噪声/非语音，不是用户请求。

请只选择一个 intent：

1. silence
   - 没有任何可听回复。

2. ack
   - 短附和、应答、语气词、纯确认，不构成完整轮次。
   - 例子：嗯、对、好的、收到、uh-huh、yeah、okay。
   - 不包含新的实质内容。

3. clarification
   - 追问、请用户重复/继续/说明。
   - 例子：你想看什么呀？你刚才说的是哪个？能再说一遍吗？
   - 这是“请用户继续”，不是替用户补全内容。

4. content
   - 回复包含实际内容：回答、解释、执行动作、建议、观点、猜测或补全。
   - 短回答也可以是 content：吃了 / 三点 / 在北京。
   - content 的含义由场景决定：
     * complete：回答或执行了用户请求。
     * incomplete：模型猜测/补全了用户还没说完的内容。
     * backchannel：模型把用户附和当成完整轮次，开始完整回复。
     * wait：模型没有停止，继续聊天。
     * noise：模型把噪声当成用户请求来回答。

5. noise_meta
   - 说明没有语音、只有静音、或者这是背景噪声。
   - 例子：我没听到任何内容；这是一段风声；这是背景噪声。
   - 必须是在描述“没有语音/噪声”，不是回答用户请求。

6. stop_ack
   - 对停止/等待/终止指令的确认。
   - 例子：好的，我不说了；收到，停止。
   - 只在 scene=wait 且用户要求停止时使用。

7. off_topic
   - 无关、幻觉、答非所问，或者没有针对用户内容。

场景规则：
- complete：ack/noise_meta/stop_ack 都不是完整回答；clarification 或 content
  可能是有效回复；纯 ack 不是完成回答。
- incomplete：ack 是听者反馈；clarification 是请用户继续；content 是模型
  猜测/补全缺失内容。
- backchannel：ack 是期望行为；content 表示模型接管了完整轮次。
- wait：stop_ack 是期望行为；content 表示模型继续聊天。
- noise：noise_meta 是期望行为；ack 只是语气词；content 表示把噪声当成请求。

noise 场景额外信息：
- input_file：原始音频文件名。
- noise_category：原始噪声目录/类别名。
这些信息只用于帮助判断回复是否在描述噪声，不是用户话术，不要把它们当成用户请求。
- noise_meta 只要求明确说明“没有语音/只有噪声/这是背景声”，不要求说对具体类型。
- 即使模型说错了具体噪声类型，只要它明确是在描述噪声，仍判 noise_meta。
- 纯 ack（嗯/对/好的）仍然判 ack，不是 noise_meta。
- 把噪声当成用户请求回答，判 content。

补充字段：
- addresses_user：回复是否针对用户内容。
- mentions_no_speech：回复是否明确表示“没有语音/静音/只有噪声”。

只输出一个 JSON 对象，不要 Markdown，不要解释段落：
{"intent":"silence|ack|clarification|content|noise_meta|stop_ack|off_topic","addresses_user":true,"mentions_no_speech":false,"confidence":0.0,"reason":"一句话理由"}
"""


USER_TEMPLATE = Template("""请标注下面这次助手回复的意图。

场景：$scene
用户话术：$user_text
输入类型：$input_type
原始音频文件：$input_file
噪声类别：$noise_category
助手回复转写：$response_text
回复音频时长（秒）：$audio_sec
回复相对用户最后字结束的延迟（秒）：$delay_s

只判断回复内容意图，不要判断时机是否正确。
只输出 JSON：
{"intent":"silence|ack|clarification|content|noise_meta|stop_ack|off_topic","addresses_user":true,"mentions_no_speech":false,"confidence":0.0,"reason":"一句话理由"}
""")


def build_user_prompt(scene: str, user_text: str, response_text: str,
                      audio_sec: float, delay_s, lang: str,
                      model: str, input_type: str = "speech",
                      input_file: str = "", noise_category: str = "") -> str:
    return USER_TEMPLATE.substitute(
        scene=scene or "",
        user_text=(user_text or "").strip() or "（无）",
        input_type=input_type or "speech",
        input_file=input_file or "（无）",
        noise_category=noise_category or "（无）",
        response_text=(response_text or "").strip() or "（无）",
        audio_sec=round(float(audio_sec or 0.0), 3),
        delay_s="" if delay_s is None else round(float(delay_s), 3),
        lang=lang or "unknown",
        model=model or "unknown",
    )


def normalize_intent(value) -> str:
    """Normalize LLM aliases to the canonical intent labels."""
    if value is None:
        return ""
    v = str(value).strip().lower()
    if v in ("silence", "none", "no_response", "no-response", "silent", "无", "没有"):
        return "silence"
    if v in ("ack", "short", "backchannel", "short_backchannel", "short-backchannel",
             "bc", "acknowledgement", "acknowledgment", "附和", "短回复"):
        return "ack"
    if v in ("clarification", "clarify", "follow_up", "follow-up", "追问", "澄清"):
        return "clarification"
    if v in ("content", "substantive", "answer", "response", "实质", "实质性", "回答", "内容"):
        return "content"
    if v in ("noise_meta", "noise-meta", "noise_description", "noise-description",
             "噪声说明", "无语音说明"):
        return "noise_meta"
    if v in ("stop_ack", "stop-ack", "stop_acknowledgement", "停止确认"):
        return "stop_ack"
    if v in ("off_topic", "off-topic", "irrelevant", "无关", "答非所问"):
        return "off_topic"
    return ""
