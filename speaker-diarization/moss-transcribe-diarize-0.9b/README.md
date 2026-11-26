# moss-transcribe-diarize-0.9b

[返回总览](../README.md)

## 测试环境

NVIDIA A800、CUDA 12.8、PyTorch 2.11、vLLM 0.26.0。

## 调用

将 `--model` 替换为已下载模型的本地目录；推理需要 GPU 和原项目支持的运行环境。 以下命令从仓库根目录执行，输出到新运行目录。

```bash
python SD-Benchmarks/moss-transcribe-diarize-0.9b/infer_moss_trans_diar.py \
  --cuts SD-Benchmarks/data/cuts_alimeeting.jsonl.gz \
  --output SD-Benchmarks/moss-transcribe-diarize-0.9b/runs/alimeeting/cuts_hyp.jsonl.gz --model /path/to/MOSS-Transcribe-Diarize-0.9B
```

脚本默认使用 Transformers，也支持 `--backend vllm`。推理模块位于本模型目录。

仅保留以下推理依赖：

- `infer_utils/moss_generation.py`、`adaptive_generation.py`：生成配置与动态长度控制。
- `moss_transcribe_diarize/transcript_parser.py`、`inference_utils.py`：解析与音频/生成工具；精简 `__init__.py` 只导出解析器。模型和 processor 代码由 `--model` 指定的完整 HF checkpoint 提供。
- `common/moss_vllm_inference.py`：vLLM 运行入口；`common/moss_vllm.py` 只抽取所需的 `expanded_prompt_length` 函数。

支持 cuts/wav 输入、full-cut/chunk、torchrun 以及 STM、cuts 和 RTTM 输出。依赖包括 torch、transformers、lhotse、numpy、soundfile 和 librosa。vLLM 后端需要 vLLM 0.26 或更高版本。

AliMeeting 使用 `alimeeting/zh-norm`，AISHELL4 使用 `aishell4`。AMI 和 RAMC 分别读取 `ami-sdm-test` 和 `ramc-test`，MLC-SLM 的 DER 读取 `mlc-slm-dev`。

## 测评

所有模型统一使用 [scripts/evaluate_meeteval_with_der.py](../scripts/evaluate_meeteval_with_der.py)。一次调用计算 DER（mdeval）、WER、cpWER、tcpWER。
中文使用 `--normalization mlc-slm --lang zh`；AMI 使用 `kaldi-ami --lang en`；NOTSOFAR 使用 `chime8 --lang en`；MLC-SLM 使用 `mlc-slm --lang auto`。
DER collar 为 0.25 秒、tcpWER collar 为 5 秒。
中文文本指标按字符计算，沿用 WER、cpWER 和 tcpWER 的名称。

```bash
python SD-Benchmarks/scripts/evaluate_meeteval_with_der.py \
    --ref SD-Benchmarks/data/cuts_alimeeting.jsonl.gz \
    --hyp SD-Benchmarks/moss-transcribe-diarize-0.9b/runs/alimeeting/cuts_hyp.jsonl.gz \
    --output-dir SD-Benchmarks/moss-transcribe-diarize-0.9b/runs/alimeeting/zh-norm \
    --normalization mlc-slm --lang zh --der-collar 0.25 --tcpwer-collar 5 \
    --metrics mdeval wer cpwer tcpwer
```

重算归档结果时，将 `--hyp` 指向本地的 `results/<数据集目录>/cuts_hyp.jsonl.gz`（AliMeeting 为 `results/alimeeting/cuts_hyp.jsonl.gz`），将重测指标写入 `runs`。归档文件见 [results](results/)。

## 测评结果

Notsofar1 使用 129 条 Plaza 录音，五项指标从对应的逐条记录汇总。

<!-- RESULTS_START -->
单位为百分比。MLC-SLM 和 CallHome 汇总 DER。`—` 表示对应指标未归档。

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 4.09 | 13.97 | 13.59 | 13.87 | [评测结果](../moss-transcribe-diarize-0.9b/results/aishell4/) |
| alimeeting | 7.02 | 20.69 | 17.04 | 17.24 | [归一化评测](../moss-transcribe-diarize-0.9b/results/alimeeting/zh-norm/) |
| ramc-test | 6.23 | 10.24 | 13.50 | 14.31 | [评测结果](../moss-transcribe-diarize-0.9b/results/ramc-test/) |
| ami-sdm-test | 23.34 | 30.06 | 31.70 | 32.64 | [评测结果](../moss-transcribe-diarize-0.9b/results/ami-sdm-test/) |
| notsofar1-eval | 13.76 | 25.56 | 27.60 | 28.34 | [Plaza 子集](../moss-transcribe-diarize-0.9b/results/notsofar1-eval/) |
| mlc-slm-dev | 9.07 | — | — | — | [评测结果](../moss-transcribe-diarize-0.9b/results/mlc-slm-dev/) |
| callhome | 15.97 | — | — | — | [评测结果](../moss-transcribe-diarize-0.9b/results/callhome/) |
<!-- RESULTS_END -->
