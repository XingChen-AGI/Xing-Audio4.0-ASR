#!/usr/bin/env python3
"""Rebuild tables from archived metrics, preferring norm directories."""
from pathlib import Path
import csv
import json
import re

ROOT = Path(__file__).resolve().parent
METRICS = {'DER': 'mdeval', 'WER': 'wer', 'cpWER': 'cpwer', 'tcpWER': 'tcpwer'}
ALIASES = {
    'ami': 'ami-sdm-test', 'ramc': 'ramc-test',
    'alimeeting-full-truech0fix': 'alimeeting', 'aishell4-chunk': 'aishell4',
}
PUBLIC_DATASETS = ['aishell4', 'alimeeting', 'ramc-test', 'ami-sdm-test', 'notsofar1-eval', 'mlc-slm-dev', 'callhome']
DATASETS = [*PUBLIC_DATASETS, 'InternalSet1', 'InternalSet2']
DER_ONLY_DATASETS = {'mlc-slm-dev', 'callhome', 'InternalSet1', 'InternalSet2'}


def rate(path, metric):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    overall = [r for r in rows if r.get('scope') == 'overall' or r.get('cut_id') == '__overall__']
    if len(overall) > 1:
        raise ValueError(f'Multiple overall records: {path}')
    if overall:
        value = overall[0].get(metric)
        return None if value is None else value * 100
    length = sum(r['length'] for r in rows)
    return 100 * sum(r['errors'] for r in rows) / length if length else None


def table(rows, base):
    lines = ['| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |', '| --- | ---: | ---: | ---: | ---: | --- |']
    for row in rows:
        if row['dataset'] not in PUBLIC_DATASETS:
            continue
        values = ['—' if row[m] is None else f'{row[m]:.2f}' for m in METRICS]
        source = row['source']
        label = row['status'].replace('norm 原始结果', '归一化评测').replace('原始结果', '评测结果')
        lines.append('| ' + ' | '.join([row['dataset'], *values, f"[{label}]({base}{source})"]) + ' |')
    return '\n'.join(lines) + '\n'


def main():
    models = json.loads((ROOT / 'models.json').read_text())
    all_rows = []
    for model in models:
        result_root = ROOT / model / 'results'
        # Prefer canonical dataset directories over legacy aliases, independent
        # of filesystem iteration order (e.g. aishell4 over aishell4-chunk).
        directories = sorted(
            (p for p in result_root.iterdir() if p.is_dir()),
            key=lambda p: (p.name not in ALIASES, p.name),
        )
        by_dataset = {ALIASES.get(p.name, p.name): p for p in directories}
        rows = []
        for ds in DATASETS:
            row = dict(model=model, dataset=ds, **{m: None for m in METRICS}, source=f'{model}/results/', status='缺失')
            if ds in by_dataset:
                directory = by_dataset[ds]
                norms = sorted(p for p in directory.rglob('*') if p.is_dir() and 'norm' in p.name.lower())
                if len(norms) > 1:
                    raise ValueError(f'Ambiguous norm directories: {norms}')
                selected = norms[0] if norms else directory
                status = 'norm 原始结果' if norms else '原始结果'
                if ds == 'notsofar1-eval':
                    status = 'Plaza 子集'
                row.update(source=str(selected.relative_to(ROOT))+'/', status=status)
                metrics = {'DER': METRICS['DER']} if ds in DER_ONLY_DATASETS else METRICS
                for label, metric in metrics.items():
                    file = selected / f'{metric}.jsonl'
                    if file.exists():
                        row[label] = rate(file, metric)
                if row['DER'] is None:
                    logs = sorted(selected.glob('der*.log'))
                    for log in logs:
                        matches = re.findall(r'OVERALL SPEAKER DIARIZATION ERROR\s*=\s*([\d.]+)\s*percent[^\n]*\(ALL\)', log.read_text())
                        if matches:
                            row['DER'] = float(matches[-1])
                            row['status'] += '（DER 来自日志）'
                            break
                if all(row[m] is None for m in METRICS):
                    row['status'] = '有转写；指标缺失' if any(directory.glob('cuts_hyp*')) else '空结果目录；指标缺失'
            rows.append(row)
        readme = ROOT / model / 'README.md'
        text = readme.read_text()
        content = (
            '\n单位为百分比。MLC-SLM 和 CallHome 汇总 DER。'
            '`—` 表示对应指标未归档。\n\n' + table(rows, '../')
        )
        text = re.sub(r'(?<=<!-- RESULTS_START -->).*?(?=<!-- RESULTS_END -->)', lambda _:content, text, flags=re.S)
        readme.write_text(text)
        all_rows.extend(rows)
    with (ROOT/'results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=['model','dataset',*METRICS,'status','source'])
        writer.writeheader(); writer.writerows(all_rows)
    (ROOT/'results.json').write_text(json.dumps(all_rows, ensure_ascii=False, indent=2)+'\n')
    text='''# SD-Benchmarks

模型调用、测评及结果归档。

## 文档索引

'''
    text+=''.join(f'- [{m}]({m}/README.md)\n' for m in models)
    text+='''
- [统一测评脚本及命令](scripts/README.md)
- [归档与推理验证](VALIDATION.md)
- [参考 cuts 索引](data/README.md)
- [完整汇总 CSV](results.csv) / [JSON](results.json)

## 数据来源与许可

多通道语料在本基准中以单通道音频输入模型。[参考 cuts 索引](data/README.md)

| 数据集 | 发行入口 | 本基准的音频 | 发行版许可 |
| --- | --- | --- | --- |
| AISHELL-4 | [AISHELL · OpenSLR SLR111](https://www.openslr.org/111/) | 测试集，单通道输入（参考 cuts 记录全部 8 个声道） | [CC-BY-SA-4.0](LICENSES/CC-BY-SA-4.0.txt) |
| AliMeeting | [阿里巴巴 · OpenSLR SLR119](https://www.openslr.org/119/) | 测试集，远场单通道（SDM） | [CC-BY-SA-4.0](LICENSES/CC-BY-SA-4.0.txt) |
| MagicData-RAMC | [Magic Data · OpenSLR SLR123](https://www.openslr.org/123/) | 测试集，单通道 | [CC-BY-NC-ND-4.0](LICENSES/CC-BY-NC-ND-4.0.txt) |
| AMI Meeting Corpus | [AMI 语料库](https://groups.inf.ed.ac.uk/ami/corpus/) | SDM 测试集，`Array1-01` 单通道 | [CC-BY-4.0](LICENSES/CC-BY-4.0.txt) |
| NOTSOFAR-1 | [Microsoft · Hugging Face](https://huggingface.co/datasets/microsoft/NOTSOFAR) | 评估集 Plaza 子集，129 条，`ch0` 单通道 | [CC-BY-4.0](LICENSES/CC-BY-4.0.txt) |
| MLC-SLM | [Nexdata MLC-SLM](https://www.nexdata.ai/competition/mlc-slm) | 开发集，单通道 | 赛事数据使用协议，见发行页的 Data Access and Usage |
| CallHome | [TalkBank · Hugging Face](https://huggingface.co/datasets/talkbank/callhome) | 5 种语言，660 条单通道录音 | [CC-BY-NC-SA-4.0](LICENSES/CC-BY-NC-SA-4.0.txt) |

标准许可原文按 SPDX 标识符命名并存放在 [LICENSES/](LICENSES/)。[REUSE 许可文件规范](https://reuse.software/spec/#license-files) · [SPDX 许可原文](https://github.com/spdx/license-list-data/tree/main/text)

## 商业 API

| 模型 | 官方文档 | 提交地址 |
| --- | --- | --- |
| `mai-2-transcribe`[^mai-openrouter] | [Microsoft AI · MAI-Transcribe-2](https://microsoft.ai/models/mai-transcribe-2/) | `POST https://openrouter.ai/api/v1/audio/transcriptions` |
| `elevenlab-scribe-v2` | [ElevenLabs · Speech to Text](https://elevenlabs.io/docs/api-reference/speech-to-text/convert) | `POST https://api.elevenlabs.io/v1/speech-to-text` |
| `doubao-seedasr-2.0` | [火山引擎 · 录音文件识别标准版](https://docs.volcengine.com/docs/doubao-voice/large-model-recording-file-recognition-standard-version-api?lang=zh) | `POST https://openspeech.bytedance.com/api/v3/auc/bigmodel/submit` |
| `qwen-3.1-asr-flash-filetrans` | [阿里云百炼 · Qwen-Audio-ASR-Filetrans](https://help.aliyun.com/zh/model-studio/qwen-audio-asr-filetrans-http-api) | `POST https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/api/v1/services/audio/asr/transcription`（北京） |
| `moss-trans-diar-pro` | [MOSS API · 音频转写](https://platform.moss.cn/docs/reference/transcriptions/) | `POST https://api.mosi.cn/v1/audio/transcriptions` |

[^mai-openrouter]: 本次 MAI-Transcribe-2 测评通过 OpenRouter 调用，模型 ID 为 `microsoft/mai-transcribe-2`。[OpenRouter 模型页](https://openrouter.ai/microsoft/mai-transcribe-2)

## 目录与复现

评测文件位于各模型的 `results/<数据集>` 目录。通过 `--metrics mdeval wer cpwer tcpwer` 可一次计算四项指标。[统一测评脚本](scripts/evaluate_meeteval_with_der.py)
汇总表优先使用标准数据集目录。Qwen 的 `ami`、`ramc` 分别对应 `ami-sdm-test`、`ramc-test`。各模型 README 提供调用和重测命令。

命令中的 `python` 使用当前环境。测评依赖见 `scripts/requirements-eval.txt`，可通过 `python -m pip install -r SD-Benchmarks/scripts/requirements-eval.txt` 安装。
API 调用另需 httpx、lhotse、numpy、soundfile 等原脚本依赖；MAI 的 MP3 编码需要 ffmpeg。开源模型测试环境：NVIDIA A800、CUDA 12.8、PyTorch 2.11、vLLM 0.26.0。

```bash
# 在本仓库根目录重新生成汇总表
python summarize_results.py
```

## 本地推理产物

转写（`cuts_hyp.jsonl.gz`）和说话人分段（`*.rttm`）保存在本地。

## 结果口径

- Notsofar1 的七组归档均使用 129 条 Plaza 录音。`results/notsofar1-eval` 下的本地转写和 `wer`、`cpwer`、`tcpwer`、`mdeval`、`dscore` 使用相同的 cut ID。[Plaza 参考 cuts](data/cuts_notsofar1-eval_plaza.jsonl.gz)
- VibeVoice 和 MOSS 0.9B 的 Plaza 指标从逐条记录汇总。
- Notsofar1 的 `greedy_orcwer.jsonl` 和 `hallucinated_hyp.jsonl` 来自全量运行。
- AliMeeting 已有 `zh-norm` 的模型以该目录的指标为准。MOSS Pro 的 AliMeeting 和 RAMC 使用数据集目录的主评测。
- MLC-SLM（`mlc-slm-dev`）和 CallHome（`callhome`）汇总 DER 指标。
- 从指标 JSONL 的 overall 行读取结果；无 overall 时按总 errors / 总 length 加权，避免重复计算 overall 或简单平均各录音。
- DER 汇总采用 `mdeval.jsonl`。`dscore.jsonl` 保存使用 dscore 计算的 DER。
- WER/cpWER/tcpWER 对中文通常为字符错误率；不能直接将不同数据集结果混成跨数据集总分。
- 所有总表数值均来自评测指标文件或 DER 日志。
- `—` 表示对应指标未归档。

## 总测试结果

全部数值为百分比；每行来源可追溯，越低越好。

'''
    for model in models:
        text+=f'### [{model}]({model}/README.md)\n\n'+table([r for r in all_rows if r['model']==model], '')+'\n'
    (ROOT/'README.md').write_text(text)
    print(f'Wrote {len(all_rows)} dataset/model rows (norm preferred).')

if __name__ == '__main__':
    main()
