# doubao-seedasr-2.0

[返回总览](../README.md)

## 调用

先设置环境变量 `DOUBAO_API_KEY`。 以下命令从仓库根目录执行，输出到新运行目录。

```bash
python SD-Benchmarks/doubao-seedasr-2.0/infer_doubao_asr_filetrans.py \
  --cuts SD-Benchmarks/data/cuts_alimeeting.jsonl.gz \
  --output SD-Benchmarks/doubao-seedasr-2.0/runs/alimeeting/cuts_hyp.jsonl.gz 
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
    --hyp SD-Benchmarks/doubao-seedasr-2.0/runs/alimeeting/cuts_hyp.jsonl.gz \
    --output-dir SD-Benchmarks/doubao-seedasr-2.0/runs/alimeeting/zh-norm \
    --normalization mlc-slm --lang zh --der-collar 0.25 --tcpwer-collar 5 \
    --metrics mdeval wer cpwer tcpwer
```

重算归档结果时，将 `--hyp` 指向本地的 `results/<数据集>/cuts_hyp.jsonl.gz`，将重测指标写入 `runs`。归档指标和日志见 [results](results/)。

## 测评结果

<!-- RESULTS_START -->
单位为百分比。MLC-SLM 和 CallHome 汇总 DER。`—` 表示对应指标未归档。

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 13.35 | 13.58 | 24.37 | 26.85 | [评测结果](../doubao-seedasr-2.0/results/aishell4/) |
| alimeeting | 21.90 | 26.67 | 29.37 | 31.03 | [归一化评测](../doubao-seedasr-2.0/results/alimeeting/zh-norm/) |
| ramc-test | 17.75 | 10.25 | 27.70 | 29.98 | [评测结果](../doubao-seedasr-2.0/results/ramc-test/) |
| ami-sdm-test | 44.51 | 42.77 | 53.11 | 59.26 | [评测结果](../doubao-seedasr-2.0/results/ami-sdm-test/) |
| notsofar1-eval | 34.47 | 38.79 | 57.81 | 64.37 | [Plaza 子集](../doubao-seedasr-2.0/results/notsofar1-eval/) |
| mlc-slm-dev | 51.39 | — | — | — | [评测结果](../doubao-seedasr-2.0/results/mlc-slm-dev/) |
| callhome | 55.86 | — | — | — | [评测结果](../doubao-seedasr-2.0/results/callhome/) |
<!-- RESULTS_END -->
