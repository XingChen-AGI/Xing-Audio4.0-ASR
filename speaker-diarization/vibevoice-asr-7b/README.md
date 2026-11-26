# vibevoice-asr-7b

[返回总览](../README.md)

## 测试环境

NVIDIA A800、CUDA 12.8、PyTorch 2.11、vLLM 0.26.0。

## 调用

将 `--model` 替换为已下载模型的本地目录；推理需要 GPU 和原项目支持的运行环境。 以下命令从仓库根目录执行，输出到新运行目录。

```bash
python SD-Benchmarks/vibevoice-asr-7b/infer_vibevoice_asr.py \
  --cuts SD-Benchmarks/data/cuts_alimeeting.jsonl.gz \
  --output SD-Benchmarks/vibevoice-asr-7b/runs/alimeeting/cuts_hyp.jsonl.gz --model /path/to/VibeVoice-ASR-7B
```

脚本使用 vLLM 后端，推理模块位于本模型目录。

保留 `vibevoice_infer` 中的 pipeline、音频处理、分布式、数据类型、解析、解码控制及 vLLM 运行模块，以及 `vibevoice_legacy` 的模型注册、配置、权重映射和音频编码模块；这些模块均在推理路径使用。保留 `prepare_tokenizer.py`，用于按原流程准备 tokenizer。依赖版本见 [requirements.txt](requirements.txt)。

支持 cuts/wav 输入、full-cut/chunk、torchrun 以及 STM、cuts 和 RTTM 输出。[推理参数与示例](source_README.md)。

AliMeeting 的汇总优先使用 `zh-norm` 目录中的指标。

## 测评

所有模型统一使用 [scripts/evaluate_meeteval_with_der.py](../scripts/evaluate_meeteval_with_der.py)。一次调用计算 DER（mdeval）、WER、cpWER、tcpWER。
中文使用 `--normalization mlc-slm --lang zh`；AMI 使用 `kaldi-ami --lang en`；NOTSOFAR 使用 `chime8 --lang en`；MLC-SLM 使用 `mlc-slm --lang auto`。
DER collar 为 0.25 秒、tcpWER collar 为 5 秒。
中文文本指标按字符计算，沿用 WER、cpWER 和 tcpWER 的名称。

```bash
python SD-Benchmarks/scripts/evaluate_meeteval_with_der.py \
    --ref SD-Benchmarks/data/cuts_alimeeting.jsonl.gz \
    --hyp SD-Benchmarks/vibevoice-asr-7b/runs/alimeeting/cuts_hyp.jsonl.gz \
    --output-dir SD-Benchmarks/vibevoice-asr-7b/runs/alimeeting/zh-norm \
    --normalization mlc-slm --lang zh --der-collar 0.25 --tcpwer-collar 5 \
    --metrics mdeval wer cpwer tcpwer
```

重算归档结果时，将 `--hyp` 指向本地的 `results/<数据集>/cuts_hyp.jsonl.gz`，将重测指标写入 `runs`。归档指标和日志见 [results](results/)。

## 测评结果

Notsofar1 使用 129 条 Plaza 录音，五项指标从对应的逐条记录汇总。

<!-- RESULTS_START -->
单位为百分比。MLC-SLM 和 CallHome 汇总 DER。`—` 表示对应指标未归档。

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 12.90 | 18.84 | 23.41 | 23.87 | [评测结果](../vibevoice-asr-7b/results/aishell4/) |
| alimeeting | 27.50 | 34.04 | 37.39 | 37.60 | [归一化评测](../vibevoice-asr-7b/results/alimeeting/zh-norm/) |
| ramc-test | 13.29 | 14.58 | 17.61 | 18.50 | [评测结果](../vibevoice-asr-7b/results/ramc-test/) |
| ami-sdm-test | 35.33 | 29.78 | 42.68 | 43.62 | [评测结果](../vibevoice-asr-7b/results/ami-sdm-test/) |
| notsofar1-eval | 19.41 | 30.75 | 36.67 | 37.86 | [Plaza 子集](../vibevoice-asr-7b/results/notsofar1-eval/) |
| mlc-slm-dev | 14.36 | — | — | — | [评测结果](../vibevoice-asr-7b/results/mlc-slm-dev/) |
| callhome | 18.99 | — | — | — | [评测结果](../vibevoice-asr-7b/results/callhome/) |
<!-- RESULTS_END -->
