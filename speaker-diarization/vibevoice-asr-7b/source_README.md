# VibeVoice-ASR vLLM 推理

本目录提供推理脚本和可导入的 `VibeVoiceASR` 类，使用官方原始权重
`microsoft/VibeVoice-ASR`，适配 **vllm==0.26.0 / transformers==5.20.2**。
音频处理、并发调度和输入输出代码均在本目录内，不引用其他模型工程。

在仓库根目录设置路径即可导入，无需安装本目录：

```bash
export PYTHONPATH="$PWD/vibevoice-asr-7b:$PYTHONPATH"
```

`requirements.txt` 只列运行依赖。已有兼容环境可直接复用；需要补齐依赖时使用：

```bash
uv pip install \
  --python python \
  -r vibevoice-asr-7b/requirements.txt
```

## Python 调用

```python
from infer_vibevoice_asr import VibeVoiceASR

if __name__ == "__main__":
    asr = VibeVoiceASR(
        "/path/to/VibeVoice-ASR",
        tokenizer="/path/to/tokenizer",
        max_new_tokens=32768,
        max_new_token_offset=32768,
        repetition_penalty=1.1,
        max_retries=3,
    )
    segments = asr.transcribe("/path/to/audio.wav")
    for segment in segments:
        print(segment.start, segment.end, segment.speaker, segment.text)
```

同一个实例复用一份模型。`transcribe()` 也接受单声道数组，使用
`sampling_rate=16000` 等参数指定数组采样率；文件的采样率自动读取。
构造函数的其他选项与命令行一致，参数名中的 `-` 改为 `_`，例如
`inference_mode="chunk"`、`chunk_duration_seconds=600`。

## 脚本调用

原始权重目录若没有适配后的 tokenizer，可先生成。旧文档中的
`python -m vllm_plugin.tools.generate_tokenizer_files` 已替换为下面的本地脚本，
无需安装旧 `vllm_plugin`。在仓库根目录执行：

```bash
python vibevoice-asr-7b/prepare_tokenizer.py \
  --output ./vibevoice-asr-7b/tokenizer
```

默认从 `Qwen/Qwen2.5-7B` 获取 tokenizer 文件，添加并校验原始 ASR 语音 token ID，
保存 tokenizer 和供 vLLM 识别类型的 `config.json`，不加载 7B 模型参数，
也不修改原始权重目录。该 `config.json` 仅记录 `model_type: qwen2` 和生成所用 Transformers 版本；
模型架构和 attention heads 始终读取 `--model` 目录中的真实配置。输出目录需不存在或为空。
已有本地 Qwen2.5-7B tokenizer 时，可离线生成：

```bash
python vibevoice-asr-7b/prepare_tokenizer.py \
  --base-tokenizer /path/to/local/Qwen2.5-7B \
  --output ./vibevoice-asr-7b/tokenizer
```

生成后，推理命令使用 `--tokenizer ./vibevoice-asr-7b/tokenizer`；
Python 调用则传入 `tokenizer="./vibevoice-asr-7b/tokenizer"`。
文件路径相对于启动命令时的工作目录，`PYTHONPATH` 只影响代码导入，不改变路径解析。
出现 “not a local folder” 时，确认已在运行推理的机器生成该目录，并改用绝对路径
`--tokenizer "$PWD/vibevoice-asr-7b/tokenizer"`。`tokenizer/` 是本地生成产物，不随 Git 同步，
换机器运行需重新生成或复制已有文件；仅修改路径写法不会生成缺失文件。

旧脚本生成的目录若报 “Unrecognized model ... Should have a `model_type` key”，
更新本目录代码后执行以下离线修复；只补 `config.json`，校验并保留已有 tokenizer，
不下载文件，也不修改模型目录：

```bash
python vibevoice-asr-7b/prepare_tokenizer.py \
  --output "$PWD/vibevoice-asr-7b/tokenizer" --config-only
```

```bash
# wav.scp -> STM，同时写同目录的 RTTM。
CUDA_VISIBLE_DEVICES=0 python \
  vibevoice-asr-7b/infer_vibevoice_asr.py \
  --model /path/to/VibeVoice-ASR --tokenizer ./vibevoice-asr-7b/tokenizer \
  --wav-scp /path/to/wav.scp --output /path/to/hyp.stm --rttm

# 多卡数据并行：每卡一份模型，CPU 音频预取与 GPU 批量生成重叠。
CUDA_VISIBLE_DEVICES=0,1 python \
  -m torch.distributed.run --standalone --nproc_per_node=2 \
  vibevoice-asr-7b/infer_vibevoice_asr.py \
  --model /path/to/VibeVoice-ASR --tokenizer ./vibevoice-asr-7b/tokenizer \
  --cuts /path/to/cuts.jsonl.gz --output /path/to/hyp.jsonl.gz \
  --batch-size 4 --loader-workers 2 --prefetch-items 8 \
  --max-new-tokens 32768 --max-new-token-offset 32768
```

原始 7B 权重的 decoder 有 **28 个 Q heads、4 个 KV heads，FFN 中间维度为 18944**。
根据 [vLLM 0.26 的分片规则](https://github.com/vllm-project/vllm/blob/v0.26.0/vllm/model_executor/layers/linear.py)，
可用 TP 值为 **1、2、4**；**TP=8 不支持**。这由模型结构决定，注册原始权重不会改变该约束，
也不能修改 `num_attention_heads` 来绕过检查。脚本在启动 vLLM 前检查并提示兼容值。
四卡张量并行使用单进程，并显式传入 TP 参数：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python \
  vibevoice-asr-7b/infer_vibevoice_asr.py \
  --model /path/to/VibeVoice-ASR --tokenizer "$PWD/vibevoice-asr-7b/tokenizer" \
  --vllm-tensor-parallel-size 4 \
  --cuts /path/to/cuts.jsonl.gz --output /path/to/hyp.jsonl.gz
```

八卡需要提高批量吞吐时，可将前面的数据并行示例改为
`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`、`--nproc_per_node=8`，
并保持 `--vllm-tensor-parallel-size 1`；每卡各放一份模型，输入自动分片并按顺序合并输出。
数据并行需要单卡能容纳模型和目标上下文。
当前入口不支持 `torchrun` 与 TP>1 组合，也没有提供两组 TP=4 的自动调度。

支持 `--wav-scp`、`--wav-list` 和 `--cuts`。
`.jsonl` / `.jsonl.gz` 输出 Lhotse cuts，其余后缀输出六列 STM；`--rttm`
输出同 stem RTTM，`--save-raw-output` 输出 `raw.jsonl`。
STM 使用 cut 局部时间；Lhotse 转 RTTM 使用 recording 时间。

full-cut 保留有界线程预取、token 预算组批、失败批次二分重试和按输入顺序合并。
支持 `full-cut` / `full` / `chunk` 以及 `--energy`；分块之间不做全局说话人对齐。

`--max-length` 默认 65536，输出 token 预算为
`min(max_new_tokens, input_length + max_new_token_offset, max_length - input_length)`。
长音频应适当增大 `--max-new-tokens` 与 `--max-new-token-offset`。

## 采样与重复重试

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--decoding` | `greedy` | `sample` 启用 temperature、top-p、top-k、min-p；greedy 的实际 temperature 为 0 |
| `--temperature` / `--top-p` / `--top-k` | `1.0` / 不过滤 / 不过滤 | 首次生成的采样参数；top-k 设为 0 或 -1 也表示不限制 |
| `--min-p` | `0.0` | 相对最高概率的采样阈值，范围 [0, 1] |
| `--repetition-penalty` | `1.0` | 重复惩罚，必须大于 0；大于 1 抑制重复，1 不惩罚；greedy 同样生效 |
| `--presence-penalty` / `--frequency-penalty` | `0.0` / `0.0` | 出现惩罚与频率惩罚，范围 [-2, 2] |
| `--max-retries` | `3` | 检测到重复后额外重试的轮数，默认最多初次生成 + 3 次重试 |
| `--retry-temperature` / `--retry-temperature-step` | `0.2` / `0.1` | 重试起始温度及每轮增量 |
| `--retry-top-p` | `0.95` | 重试时的 top-p |
| `--retry-top-k` | `50 100 200` | 各轮重试的 top-k，超过列表长度后沿用最后一个值 |

例如，在原命令中增加：

```bash
--decoding sample --temperature 0.2 --top-p 0.95 --top-k 50 \
--repetition-penalty 1.1 --max-retries 3 --retry-top-k 50 100 200
```

重复检测与升温策略参考[官方 auto-recover 示例](https://github.com/microsoft/VibeVoice/blob/main/vllm_plugin/tests/test_api_auto_recover.py)：
检查连续 10 次的字符周期或短语循环。离线版本扫描完整回答，能发现 JSON 字符串中的循环；
另使用 vLLM 0.26 的 token 重复检测提前终止明显循环。官方示例重试使用
temperature=0.2/0.3/0.4、top-p=0.95；这里额外提供 top-k 序列，重复惩罚保持用户设置。
若首次采样温度更高，首轮重试从两者的较大值开始，温度上限为 vLLM 允许的 2.0；
每轮使用由原 seed 确定的新 seed。

重试只提交当前 batch 中仍失败的条目，复用已加载、重采样和归一化的音频；
不重读 dataloader、不重算成功条目、不改变输入顺序，后台有界预取继续运行。
重试耗尽后单条记错，不将重复文本作为正常转写 fallback：STM 跳过该条，Lhotse 保留 cut
并清空 supervisions。chunk 模式沿用 cut 级失败处理。`raw.jsonl` 记录最后一次生成的文本。
运行日志记录每轮重试的参数和原因。

`--max-retries 0` 仍检测重复但不重试；`--no-repetition-check` 关闭检测、提前停止及重试。

## 24 kHz 音频处理

- wav 路径和虚拟音频切片由 loader 读取原采样率，再转为单声道 24 kHz。
- Lhotse cuts 在 `load_audio()` 后按 cut 的采样率转为 24 kHz，之后才计算 prompt 长度和组批预算。
- 提交给 vLLM 的音频为 `(waveform, 24000)`；多模态 parser 配置了 `target_sr=24000`，
  并显式使用已有的 soxr 后端，无需额外安装可选的 PyAV 重采样依赖。
  自定义 processor 直接接收其他采样率的 `(waveform, sr)` 时也会转换；24 kHz 输入不重复重采样。
- 裸数组不携带原始采样率。类接口使用 `asr.transcribe(waveform, sampling_rate=16000)`
  等方式明确指定；默认 `sampling_rate=24000`。

## 原始权重兼容

`vibevoice_legacy` 将原始配置、架构及参数名适配到目标版本，直接加载原始
config/safetensors；不转换成 `VibeVoice-ASR-HF`，也不依赖微软旧版 Python 包。
启动时显式注册，配置传到 vLLM engine/worker 并反序列化时恢复注册；
子进程继承 `PYTHONPATH` 即可，无需安装本地插件或创建包元数据。
已安装的旧版 `vibevoice` 插件会被排除，其他插件选择保留。

音频使用单声道 24 kHz 和原始 RMS/峰值归一化。编码器保留因果缓存、尾部补零及
latent 采样规则，`VIBEVOICE_USE_MEAN=1` 可关闭 latent 采样用于数值对照。
原始权重需为完整 ASR 权重；此入口不支持转换版 HF、TTS、Streaming 或单独 LoRA。
