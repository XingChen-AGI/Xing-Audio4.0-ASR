# Xing-Audio4.0-ASR

Inference and evaluation scripts for benchmarking speech APIs on **regular ASR** and **General Speech Recognition (GSR)** tasks. The internal **Xing-Audio4.0-ASR API** (deployed as **GSR 2.0**) is evaluated side by side with public APIs (Alibaba Cloud Bailian, ByteDance Doubao, Tencent Cloud, ElevenLabs, ...) and open-source models (FireRedASR2, Qwen3-ASR, VibeVoice, MOSS, ...).

Tasks fall into two groups:

- **Regular ASR** — plain transcription: `telephony-asr`, `dialect-asr`
- **GSR tasks** — everything beyond plain transcription: dialect translation, smart transcription, context understanding, speaker diarization, and turn state detection

## Directory Overview

Each task directory is self-contained: one subdirectory per system holds its inference script(s), and the evaluation / scoring code lives in the same task directory. See the README inside each task directory for detailed usage.

### Regular ASR

| Directory | Task | Systems evaluated | Metrics |
|---|---|---|---|
| [`telephony-asr/`](telephony-asr/) | Telephony ASR (mainly 8 kHz audio) | Doubao SeedASR 2.0 (recording-file) · Qwen-Audio-3.1-ASR-Flash (HTTP / WebSocket) · Hy-ASR-3.0-preview · XingChenASR3.3 (TeleAI) · FireRedASR2-AED / -LLM (local) · Qwen3-ASR-1.7B (local) | WER / CER |
| [`dialect-asr/`](dialect-asr/) | Mandarin-dialect ASR | same model set as `telephony-asr` | WER / CER |

### GSR tasks

| Directory | Task | Systems evaluated | Metrics |
|---|---|---|---|
| [`dialect-trans/`](dialect-trans/) | Dialect speech → Mandarin translation | Xing-Audio4.0 (GSR 2.0) · Qwen-Audio-3.1-ASR-Flash | BLEU · DeepSeek score · dialect consistency |
| [`smart_text/`](smart_text/) | Smart transcription / speech smoothing (filler & stutter removal, punctuation) | Xing-Audio4.0 (GSR 2.0) · Qwen-Audio-3.1-ASR-Flash | DeepSeek 3-dimension score (fidelity / fluency / readability, 0–5) |
| [`context-aware-asr/`](context-aware-asr/) | Context-aware ASR on ContextASR-Bench Speech_Mandarin (fine / coarse / no context + wrong-context robustness) | Xing-Audio4.0 (GSR 2.0) · Qwen-Audio-3.1-ASR-Flash · Doubao SeedASR 2.0 · Hy-ASR-3.0-preview | WER · NE-WER · NE-FNR |
| [`speaker-diarization/`](speaker-diarization/) | Speaker diarization + transcription (SD-Benchmarks, with archived results) | mai-2-transcribe · ElevenLabs Scribe v2 · Doubao SeedASR 2.0 · Qwen-Audio-3.1-ASR-Flash (filetrans) · VibeVoice-ASR-7B · MOSS-Transcribe-Diarize 0.9B | DER · WER · cpWER · tcpWER |
| [`turn-taking/`](turn-taking/) | Turn state detection / turn-taking decisions (not ASR accuracy, not response content) | Qwen-Audio-3.1-Realtime-Plus · StepAudio-3-Realtime · EasyTurn · smart-turn-v3 · X2-Turn · TailTurn · Qwen3-ASR + TEN-Turn | timing-aware turn-taking metrics · label accuracy |

## GSR capability coverage

Which APIs support which GSR tasks (regular ASR, supported by all systems above, is not listed):

| API | Dialect Translate | Smart Text | Context Understanding | Speaker Diarization | Turn State Detection |
|---|---|---|---|---|---|
| Xing-Audio4.0-ASR API (internal, GSR 2.0) | ✅ | ✅ | ✅ | ✅ | ✅ |
| Qwen-Audio-3.1-ASR-Flash | ✅ | ✅ | ✅ | ✅ | ✅ |
| Doubao 录音文件识别 2.0 (SeedASR 2.0) | ❌ | ✅ | ✅ | ✅ | ❌ |
| Hy-ASR-3.0-preview | ❌ | ❌ | ✅ | ❌ | ❌ |

## Typical Workflow

1. **Pick a task directory**, then a system subdirectory inside it.
2. **Fill in credentials.** Most API subdirectories keep keys in a `config.json` with `YOUR_` placeholders; some toolkits read environment variables instead (`DASHSCOPE_API_KEY`, `DEEPSEEK_API_KEY`, ...). See the README in the subdirectory.
3. **Run inference, then scoring.** Most task directories provide a `run.sh` that chains both:

   ```bash
   cd telephony-asr/ByteDance-Doubao-SeedASR-2.0-Standard-api
   pip install -r requirements.txt
   # fill in config.json first
   bash run.sh /path/to/wav.scp /path/to/text ./results
   ```

   Inference outputs are resumable: utterances already present in the output file are skipped on re-run.

## Notes

- **Data distribution.** Audio files are not included. Reference cuts and evaluation scripts are provided for reproducibility; download the original audio from each dataset's official source under its own license. See [`speaker-diarization/data/README.md`](speaker-diarization/data/README.md).
- **Scoring rules** (text normalization, etc.) are documented per task, e.g. [`telephony-asr/README_TN.md`](telephony-asr/README_TN.md).
- **Internal API.** The `GSR2.0*` directories (dialect-trans, smart_text, context-aware-asr) must run inside the container with the GSR 2.0 service started; they do not ship an endpoint.
- **Local models** (FireRedASR2, Qwen3-ASR, VibeVoice, MOSS) require GPUs.

## License

- Source code and documentation authored by this project: **Apache License 2.0**. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
- Third-party code, models, and their licenses: see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).
- Reference cuts under `speaker-diarization/data/`: **not** Apache-2.0; each file remains under its original dataset license. See [`speaker-diarization/data/README.md`](speaker-diarization/data/README.md) and [`speaker-diarization/README.md`](speaker-diarization/README.md#数据来源与许可).