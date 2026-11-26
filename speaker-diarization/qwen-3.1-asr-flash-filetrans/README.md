# qwen-3.1-asr-flash-filetrans

[返回总览](../README.md)

## 调用

先设置环境变量 `DASHSCOPE_API_KEY`。 以下命令从仓库根目录执行，输出到新运行目录。

```bash
python SD-Benchmarks/qwen-3.1-asr-flash-filetrans/infer_qwen_asr_filetrans.py \
  --cuts SD-Benchmarks/data/cuts_alimeeting.jsonl.gz \
  --output SD-Benchmarks/qwen-3.1-asr-flash-filetrans/runs/alimeeting/cuts_hyp.jsonl.gz --bailian-upload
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
    --hyp SD-Benchmarks/qwen-3.1-asr-flash-filetrans/runs/alimeeting/cuts_hyp.jsonl.gz \
    --output-dir SD-Benchmarks/qwen-3.1-asr-flash-filetrans/runs/alimeeting/zh-norm \
    --normalization mlc-slm --lang zh --der-collar 0.25 --tcpwer-collar 5 \
    --metrics mdeval wer cpwer tcpwer
```

重算归档结果时，将 `--hyp` 指向本地的 `results/<数据集>/cuts_hyp.jsonl.gz`，将重测指标写入 `runs`。归档指标和日志见 [results](results/)。

## 测评结果

<!-- RESULTS_START -->
单位为百分比。MLC-SLM 和 CallHome 汇总 DER。`—` 表示对应指标未归档。

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 11.56 | 16.22 | 19.43 | 20.09 | [评测结果](../qwen-3.1-asr-flash-filetrans/results/aishell4/) |
| alimeeting | 20.28 | 26.77 | 31.97 | 33.08 | [归一化评测](../qwen-3.1-asr-flash-filetrans/results/alimeeting/zh-norm/) |
| ramc-test | 9.00 | 11.04 | 18.03 | 19.27 | [评测结果](../qwen-3.1-asr-flash-filetrans/results/ramc/) |
| ami-sdm-test | 26.04 | 31.78 | 36.44 | 37.59 | [评测结果](../qwen-3.1-asr-flash-filetrans/results/ami/) |
| notsofar1-eval | 22.42 | 27.74 | 42.72 | 45.01 | [Plaza 子集](../qwen-3.1-asr-flash-filetrans/results/notsofar1-eval/) |
| mlc-slm-dev | 14.47 | — | — | — | [评测结果](../qwen-3.1-asr-flash-filetrans/results/mlc-slm-dev/) |
| callhome | 25.86 | — | — | — | [评测结果](../qwen-3.1-asr-flash-filetrans/results/callhome/) |
<!-- RESULTS_END -->
