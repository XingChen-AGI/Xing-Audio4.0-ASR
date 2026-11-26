# 统一测评脚本

各模型使用 `evaluate_meeteval_with_der.py` 测评。`common/meeteval_text.py` 和 `common/chime8_normalization/` 是该实现的必要文本归一化依赖。

从仓库根目录运行以下命令。`--hyp` 指向本地保留的转写文件。

```bash
python SD-Benchmarks/scripts/evaluate_meeteval_with_der.py \
  --ref SD-Benchmarks/data/cuts_alimeeting.jsonl.gz \
  --hyp SD-Benchmarks/moss-transcribe-diarize-0.9b/results/alimeeting/cuts_hyp.jsonl.gz \
  --output-dir SD-Benchmarks/moss-transcribe-diarize-0.9b/runs/alimeeting/zh-norm \
  --normalization mlc-slm --lang zh --der-collar 0.25 --tcpwer-collar 5 \
  --metrics mdeval wer cpwer tcpwer
```

输出 `mdeval.jsonl`（DER）、`wer.jsonl`、`cpwer.jsonl` 和 `tcpwer.jsonl`。单项测评只传对应 metric；需要 dscore 时额外加入 `dscore`。AMI 使用 `--normalization kaldi-ami --lang en`，NOTSOFAR 使用 `--normalization chime8 --lang en`，MLC-SLM 使用 `--normalization mlc-slm --lang auto`。指标写入 `--output-dir` 指定的目录。

重测 MLC-SLM 和 CallHome 的 DER 时使用 `--metrics mdeval`，可加入 `dscore` 计算另一套 DER 指标。

## Notsofar1 Plaza

在本仓库根目录运行以下命令，用相同的 129 条 cut ID 配对参考和转写。替换 `--hyp` 和 `--output-dir` 可重测其他模型。[Plaza 参考 cuts](../data/cuts_notsofar1-eval_plaza.jsonl.gz)

```bash
python scripts/evaluate_meeteval_with_der.py \
  --ref data/cuts_notsofar1-eval_plaza.jsonl.gz \
  --hyp moss-trans-diar-pro/results/notsofar1-eval/cuts_hyp.jsonl.gz \
  --output-dir moss-trans-diar-pro/runs/notsofar1-eval \
  --normalization chime8 --lang en --der-collar 0.25 --tcpwer-collar 5 \
  --metrics mdeval dscore wer cpwer tcpwer
```

[返回总览](../README.md)
