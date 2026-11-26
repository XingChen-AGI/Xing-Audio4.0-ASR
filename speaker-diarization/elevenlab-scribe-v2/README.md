# elevenlab-scribe-v2

[返回总览](../README.md)

## 调用

先设置 `ELEVENLABS_API_KEY` 和 `ELEVENLABS_BASE_URL`，服务地址也可通过 `--base-url` 指定。以下命令从仓库根目录执行，输出到新运行目录。

```bash
python SD-Benchmarks/elevenlab-scribe-v2/infer_elevenlabs_scribe_v2.py \
  --cuts SD-Benchmarks/data/cuts_alimeeting.jsonl.gz \
  --output SD-Benchmarks/elevenlab-scribe-v2/runs/alimeeting/cuts_hyp.jsonl.gz 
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
    --hyp SD-Benchmarks/elevenlab-scribe-v2/runs/alimeeting/cuts_hyp.jsonl.gz \
    --output-dir SD-Benchmarks/elevenlab-scribe-v2/runs/alimeeting/zh-norm \
    --normalization mlc-slm --lang zh --der-collar 0.25 --tcpwer-collar 5 \
    --metrics mdeval wer cpwer tcpwer
```

重算归档结果时，将 `--hyp` 指向本地的 `results/<数据集>/cuts_hyp.jsonl.gz`，将重测指标写入 `runs`。归档指标和日志见 [results](results/)。

## 测评结果

<!-- RESULTS_START -->
单位为百分比。MLC-SLM 和 CallHome 汇总 DER。`—` 表示对应指标未归档。

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 18.40 | 15.76 | 32.91 | 35.25 | [评测结果](../elevenlab-scribe-v2/results/aishell4/) |
| alimeeting | 22.49 | 25.52 | 33.20 | 34.94 | [归一化评测](../elevenlab-scribe-v2/results/alimeeting/zh-norm/) |
| ramc-test | 8.91 | 12.22 | 18.47 | 19.50 | [评测结果](../elevenlab-scribe-v2/results/ramc-test/) |
| ami-sdm-test | 28.81 | 22.48 | 35.82 | 37.70 | [评测结果](../elevenlab-scribe-v2/results/ami-sdm-test/) |
| notsofar1-eval | 22.41 | 24.28 | 33.63 | 35.09 | [Plaza 子集](../elevenlab-scribe-v2/results/notsofar1-eval/) |
| mlc-slm-dev | 36.50 | — | — | — | [评测结果](../elevenlab-scribe-v2/results/mlc-slm-dev/) |
| callhome | 33.14 | — | — | — | [评测结果](../elevenlab-scribe-v2/results/callhome/) |
<!-- RESULTS_END -->
