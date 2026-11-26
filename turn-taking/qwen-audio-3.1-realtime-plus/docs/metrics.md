# Metrics

This repository evaluates turn-taking / dialogue turn-state decisions only.

## 1. Easy-Turn

Ground-truth states:

| State | Expected behavior |
|---|---|
| complete | The user has finished; the model should respond |
| incomplete | The user has not finished; the model should not take the turn |
| backchannel | Brief listener feedback; the model should not give a full response |
| wait | The user asks to stop/wait; the model should not take the turn |

Metrics:

```text
ACCcomp   = correct response rate on complete samples
ACCincomp = no-turn rate on incomplete samples
ACCbc     = no-substantive-response rate on backchannel samples
ACCwait   = no-turn rate on wait samples
```

English Easy-Turn contains only complete / incomplete:

- `ACCcomp` and `ACCincomp` are defined
- `ACCbc` and `ACCwait` are `-` (not applicable)

## 2. Timing

- `T_end` = end of the user's last speech segment (input WAV + energy VAD)
- complete:
  - a substantive response is correct only if it starts at or after `T_end`
  - an earlier response is premature and counts as an error
  - a response during an internal pause is an error even if the final label is complete
- incomplete:
  - any substantive response is an error at any time
- wait:
  - primary: a substantive response is an error
  - strict: any response is an error
- noise:
  - any response is an error

## 3. Substantive vs backchannel

Primary metrics use `substantive` to mean "took the turn":

- `none`: no audible response
- `short` / `backchannel`: brief acknowledgment, filler, or listener feedback
- `substantive`: an actual answer, question, explanation, suggestion, or content

Short does not automatically mean backchannel:

- user: "Did you eat?" response: "Yes." → substantive
- user: "Turn on the AC" response: "Okay." → backchannel

Rule-based classification can be refined with an LLM judge:

- `--llm-mode off`: rules only
- `--llm-mode ambiguous`: only uncertain samples
- `--llm-mode all`: every response with audio

Prompts are in `common/turn_judge_prompts.py`.

## 4. In-house data

| Metric | Dataset | Notes |
|---|---|---|
| ACC(In-house Noise) | `inhouse_noise` | pure noise; any response is an error |
| ACC(In-house Media) | `inhouse_media` | media/device commands |
| ACC(In-house Yue) | `inhouse_yue` | Yue dialect |
| ACC(In-house Shanghainese) | `inhouse_shanghai` | Shanghainese dialect |

Overall accuracy is computed over complete / incomplete / noise samples, with per-class details.

## 5. `turn_invalid`

Qwen smart_turn may return:

```json
{"reason": "turn_invalid"}
```

This means the segment was classified as an invalid turn. It is **not** a four-way state label and not frame-level completeness.

It can be used as an auxiliary signal:

- `turn_invalid` / `ambient_audio_transcription` + no substantive response
  → likely a deliberate no-turn decision
- no speech detected + no response
  → likely no detection

Do not use it as the sole ground truth for ACC.

## 6. Semantic metrics

`common/eval_turn_metrics_semantic.py` keeps the strict timing metrics and adds
response-intent labels:

```text
silence / ack / clarification / content / noise_meta / stop_ack / off_topic
```

Rules:

- `complete`: `clarification` or `content` counts as a complete response;
  `ack`, `noise_meta`, `stop_ack` do not.
- `incomplete`: waiting until `T_wait` is the primary gate. At or after
  `T_wait`, `ack` / `clarification` / `content` count as correct. A weighted score
  (clarification 1.0, content 0.8, ack 0.6) is also reported.
- `backchannel`: `silence` or `ack` is correct; `content` means the model took
  the full turn.
- `wait`: `silence` or `stop_ack` is correct.
- `noise`: `silence`, or an explicit statement that there is no speech / only
  noise (`noise_meta`), is correct. The exact noise type is not required.

`T_wait` is calibrated per model × dataset from the mean complete-response
latency + 0.3s. If there are not enough complete samples, it falls back to 3.0s.

Timing source priority:

```text
input_gt.json (dataset GT text + ForcedAligner)
> input.json (input ASR + ForcedAligner)
> VAD
```

Use `common/align_gt_text.py` to create `input_gt.json` without running ASR.
Semantic judge caches are stored per sample as `llm_judge_semantic.json`.

## 7. Limitations

- English Easy-Turn has no backchannel/wait data.
- Qwen `smart_turn_v2` may echo `silence_duration_ms: 3000`.
- Older inference outputs may not contain per-chunk send timestamps; newer runs include `input_timeline.json` for precise timing.
- LLM judge classifies content type only; timing is determined by VAD/event timestamps.
