# mai-2-transcribe

[返回总览](../README.md)

[Microsoft AI 官方模型页](https://microsoft.ai/models/mai-transcribe-2/)[^openrouter]

## 调用

先设置环境变量 `OPENROUTER_API_KEY`。 以下命令从仓库根目录执行，输出到新运行目录。

```bash
python SD-Benchmarks/mai-2-transcribe/infer_mai_2_transcribe.py \
  --cuts SD-Benchmarks/data/cuts_alimeeting.jsonl.gz \
  --output SD-Benchmarks/mai-2-transcribe/runs/alimeeting/cuts_hyp.jsonl.gz --audio-format mp3 --mp3-bitrate 80
```

更多参数和示例见 [调用说明](source_README.md)。

## 测评

所有模型统一使用 [scripts/evaluate_meeteval_with_der.py](../scripts/evaluate_meeteval_with_der.py)。一次调用计算 DER（mdeval）、WER、cpWER、tcpWER。
中文使用 `--normalization mlc-slm --lang zh`；AMI 使用 `kaldi-ami --lang en`；NOTSOFAR 使用 `chime8 --lang en`；MLC-SLM 使用 `mlc-slm --lang auto`。
DER collar 为 0.25 秒、tcpWER collar 为 5 秒。
中文文本指标按字符计算，沿用 WER、cpWER 和 tcpWER 的名称。

```bash
python SD-Benchmarks/scripts/evaluate_meeteval_with_der.py \
    --ref SD-Benchmarks/data/cuts_alimeeting.jsonl.gz \
    --hyp SD-Benchmarks/mai-2-transcribe/runs/alimeeting/cuts_hyp.jsonl.gz \
    --output-dir SD-Benchmarks/mai-2-transcribe/runs/alimeeting/zh-norm \
    --normalization mlc-slm --lang zh --der-collar 0.25 --tcpwer-collar 5 \
    --metrics mdeval wer cpwer tcpwer
```

重算归档结果时，将 `--hyp` 指向本地的 `results/<数据集>/cuts_hyp.jsonl.gz`，将重测指标写入 `runs`。归档指标和日志见 [results](results/)。

## 测评结果

Notsofar1 使用 129 条 Plaza 录音。

<!-- RESULTS_START -->
单位为百分比。MLC-SLM 和 CallHome 汇总 DER。`—` 表示对应指标未归档。

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 19.64 | 14.67 | 36.82 | 38.71 | [评测结果](../mai-2-transcribe/results/aishell4/) |
| alimeeting | 19.35 | 23.74 | 28.40 | 29.28 | [归一化评测](../mai-2-transcribe/results/alimeeting/zh-norm/) |
| ramc-test | 7.29 | 11.51 | 15.00 | 15.81 | [评测结果](../mai-2-transcribe/results/ramc-test/) |
| ami-sdm-test | 27.89 | 23.70 | 35.43 | 38.26 | [评测结果](../mai-2-transcribe/results/ami-sdm-test/) |
| notsofar1-eval | 20.08 | 24.29 | 29.65 | 30.94 | [Plaza 子集](../mai-2-transcribe/results/notsofar1-eval/) |
| mlc-slm-dev | 12.50 | — | — | — | [评测结果](../mai-2-transcribe/results/mlc-slm-dev/) |
| callhome | 18.46 | — | — | — | [评测结果](../mai-2-transcribe/results/callhome/) |
<!-- RESULTS_END -->

[^openrouter]: 本次测评通过 OpenRouter 调用，模型 ID 为 `microsoft/mai-transcribe-2`。[OpenRouter 模型页](https://openrouter.ai/microsoft/mai-transcribe-2)
