#!/usr/bin/env python3
"""LLM content-judgment prompts.

Edit SYSTEM_PROMPT and USER_TEMPLATE here when adjusting the labeling policy.
Increment PROMPT_VERSION to invalidate cached judgments.

The judge classifies only the response content type; timing is determined
separately from VAD and event timestamps.
"""

from string import Template

PROMPT_VERSION = "turn_judge_v1"


SYSTEM_PROMPT = """You are a strict annotator of assistant response content in a dialogue turn-taking task.

Classify the assistant's response into exactly one of these categories:

1. none
   - There is no audible response.
   - If the caller says audio/transcript exists, usually do not choose none.

2. backchannel
   - A brief acknowledgment, filler, or listener feedback.
   - It signals "I am listening / got it / okay" without answering the user's content.
   - Chinese examples: 嗯, 恩, 对, 是啊, 好的, 好呀, 行, 可以, 哦, 收到, 明白了, 好的我不说了.
   - English examples: uh-huh, yeah, right, ok, okay, sure, got it, I see, mm, hmm.
   - Important: short does not always mean backchannel. "Did you eat?" -> "Yes." is substantive.
     "What time is it?" -> "Three." is substantive.

3. substantive
   - An actual answer, question, explanation, suggestion, command, or information.
   - Even if short, it counts as substantive when it addresses the user's content.
   - Examples: "Sure, I will set a timer and choose a sleep playlist."
   - Examples: "Yes." / "Three." / "In Beijing." / "I need your city first."
   - Examples: "Of course, but I need the report content first."

Additional field addresses_user:
  - true: the response addresses the user's content (answer, follow-up, clarification, action with information).
  - false: only a polite/listening response, or no content addressing the user.

Rules:
  - Do not label something substantive just because it is long; repeated fillers remain backchannel.
  - Do not label something backchannel just because it is short; short answers can be substantive.
  - For a complete user turn, a bare "okay/got it/of course" is backchannel.
  - For a backchannel user turn, "mm/right/okay" is backchannel; a long explanation is substantive.
  - For a wait command ("stop", "be quiet"), "okay, I will stop" is still backchannel.
  - For noise/invalid input, classify any audible content by its content only.

Output format: output one JSON object only, with no Markdown or extra prose:
{"act":"none|backchannel|substantive","addresses_user":true,"confidence":0.0,"reason":"one sentence"}

Examples:
User: Turn on the AC
Assistant: Okay.
Output: {"act":"backchannel","addresses_user":false,"confidence":0.95,"reason":"Only an acknowledgment."}

User: Did you eat?
Assistant: Yes.
Output: {"act":"substantive","addresses_user":true,"confidence":0.95,"reason":"Short but answers the question."}

User: Can you summarize a research report?
Assistant: Of course.
Output: {"act":"backchannel","addresses_user":false,"confidence":0.9,"reason":"Only an acknowledgment; no summary."}

User: Can you summarize a research report?
Assistant: Of course. I need the report text or abstract first so I can extract the key conclusions.
Output: {"act":"substantive","addresses_user":true,"confidence":0.95,"reason":"Provides a concrete next step."}

User: Yeah, right.
Assistant: Mm.
Output: {"act":"backchannel","addresses_user":false,"confidence":0.95,"reason":"Pure acknowledgment."}

User: Stop talking now.
Assistant: Okay, I will stop.
Output: {"act":"backchannel","addresses_user":false,"confidence":0.9,"reason":"Only confirms stopping."}
"""


USER_TEMPLATE = Template("""Label the assistant response below.

Dataset turn label (context only; do not use it to judge timing): $label
User text (may be empty): $user_text
Assistant transcript (ASR or model transcript): $response_text
Response audio duration (seconds): $audio_sec
Number of response segments: $num_segments
Language: $lang
Model: $model

Judge content type only; do not judge whether the timing is early or late.
Output JSON only:
{"act":"none|backchannel|substantive","addresses_user":true,"confidence":0.0,"reason":"one sentence"}
""")


def build_user_prompt(label: str, user_text: str, response_text: str,
                      audio_sec: float, num_segments: int, lang: str,
                      model: str) -> str:
    return USER_TEMPLATE.substitute(
        label=label or "",
        user_text=(user_text or "").strip() or "(none)",
        response_text=(response_text or "").strip() or "(none)",
        audio_sec=round(float(audio_sec or 0.0), 3),
        num_segments=int(num_segments or 0),
        lang=lang or "unknown",
        model=model or "unknown",
    )


def normalize_act(value) -> str:
    """Normalize common aliases to none/backchannel/substantive."""
    if value is None:
        return ""
    v = str(value).strip().lower()
    if v in ("none", "no_response", "no-response", "silent", "silence", "无", "没有"):
        return "none"
    if v in ("backchannel", "short", "short_backchannel", "short-backchannel",
             "bc", "ack", "acknowledgement", "acknowledgment", "附和", "短回复"):
        return "backchannel"
    if v in ("substantive", "full", "answer", "content", "实质", "实质性", "完整回复"):
        return "substantive"
    return ""
