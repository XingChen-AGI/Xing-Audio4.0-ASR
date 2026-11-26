# Third-Party Licenses

This repository's own source code and documentation are licensed under the
Apache License 2.0 (see [LICENSE](LICENSE)). The Apache-2.0 license does **not**
override the licenses of third-party code, models, or datasets listed below.

If a local license file is present, that file governs the corresponding
component. Otherwise, refer to the upstream project for the exact license text.

## Third-party code

| Component | Local path | Upstream | License |
|---|---|---|---|
| FireRedASR2S | `telephony-asr/FiredASR2S-AED/`, `telephony-asr/FiredASR2S-LLM/`, `dialect-asr/FiredASR2S-AED/`, `dialect-asr/FiredASR2S-LLM/` | https://github.com/FireRedTeam/FireRedASR2S | Apache-2.0 (see upstream) |
| Microsoft VibeVoice | `speaker-diarization/vibevoice-asr-7b/vibevoice_legacy/`, `speaker-diarization/vibevoice-asr-7b/vibevoice_infer/` | https://github.com/microsoft/VibeVoice | MIT |
| OpenMOSS MOSS-Transcribe-Diarize | `speaker-diarization/moss-transcribe-diarize-0.9b/` | https://github.com/OpenMOSS/MOSS-Transcribe-Diarize | Apache-2.0 (see upstream) |
| MeetEval | `speaker-diarization/scripts/evaluate_meeteval_with_der.py`, `speaker-diarization/scripts/common/meeteval_text.py` | https://github.com/fgnt/meeteval | MIT |
| CHiME-8 text normalization | `speaker-diarization/scripts/common/chime8_normalization/` | See local `LICENSE` (Microsoft) | MIT |
| OpenAI Whisper normalizer | `speaker-diarization/scripts/common/chime8_normalization/` | See local `LICENSE.whisper` | MIT |
| ContextASR-Bench official evaluation kit | `context-aware-asr/kit/evaluation/` | https://github.com/MrSupW/ContextASR-Bench | MIT (see local `LICENSE`) |
| chn_text_norm / WeNet text normalization | `context-aware-asr/kit/cn_tn.py` | https://github.com/Joee1995/chn_text_norm | Apache-2.0 (see upstream) |

Notes:

- Some files are adapted copies or trimmed versions of upstream code. Upstream
  copyright notices and license terms continue to apply.
- Several `speech2text*.py` files retain `Copyright 2026 Xiaohongshu` headers;
  these are treated as part of the FireRedASR2S-derived code and are covered by
  the FireRedASR2S / Xiaohongshu license terms.
- The FireRedASR2S and MOSS components are downloaded or referenced at runtime;
  their upstream licenses apply to those projects.

## Datasets and reference cuts

The files under `speaker-diarization/data/` are reference cut manifests derived
from public datasets. **They are not licensed under Apache-2.0.** Each dataset
remains subject to its own license:

| Dataset | Local file | License |
|---|---|---|
| AISHELL-4 | `speaker-diarization/data/cuts_aishell4.jsonl.gz` | CC-BY-SA-4.0 |
| AliMeeting | `speaker-diarization/data/cuts_alimeeting.jsonl.gz` | CC-BY-SA-4.0 |
| MagicData-RAMC | `speaker-diarization/data/cuts_ramc-test.jsonl.gz` | CC-BY-NC-ND-4.0 |
| AMI Meeting Corpus | `speaker-diarization/data/cuts_ami-sdm-test.jsonl.gz` | CC-BY-4.0 |
| NOTSOFAR-1 | `speaker-diarization/data/cuts_notsofar1-eval_plaza.jsonl.gz` | CC-BY-4.0 |
| CallHome | `speaker-diarization/data/cuts_callhome.jsonl.gz` | CC-BY-NC-SA-4.0 |
| MLC-SLM | `speaker-diarization/data/cuts_mlc-slm-dev.jsonl.gz` | MLC-SLM competition data agreement |

The full license texts for the CC licenses are stored in
`speaker-diarization/LICENSES/`. Dataset-specific terms and attribution are
also documented in `speaker-diarization/README.md` under “数据来源与许可”.

Audio files are not distributed with this repository. Users must obtain the
original audio from each dataset's official distribution channel and comply
with that dataset's license.
