# 腾讯混元 Hy-ASR 上下文测试包

本目录用于调用腾讯云实时语音识别 `Hy-ASR-3.0-preview`，测试 target/error 音频在不同上下文条件下的转录结果。脚本支持进度、ETA、失败重试、结果实时落盘和断点续跑。

密钥和音频不包含在分享包中。

## 1. 数据目录

准备如下结构，两个 WAV 目录中的文件名需要与 JSONL 的 `key` 一致：

```text
target-error/
├── injector_mass_3000.jsonl
├── target_wav/
│   ├── scenario_000_r0.wav
│   └── ...
└── wav/
    ├── scenario_000_r0.wav
    └── ...
```

元数据每行是一个 JSON 对象，完整字段示例见 `metadata.example.jsonl`。各实验读取：

- 参考文本：`target_text`
- 长上下文：`long_context`
- 领域信息：`domain_tag`
- 对话历史：`dialogue_history`
- 热词：`hotwords`

## 2. 安装和账号配置

```bash
cd hy_asr_context_share
bash setup.sh
```

编辑自动生成的 `.env`：

```dotenv
TENCENT_SECRET_ID=你的SecretId
TENCENT_SECRET_KEY=你的SecretKey
TENCENT_APP_ID=你的APPID
TENCENT_ENGINE_MODEL_TYPE=Hy-ASR-3.0-preview
TENCENT_CONCURRENCY=12
```

`TENCENT_APP_ID` 可以留空，脚本会尝试通过 CAM 接口查询。建议明确填写，避免账号缺少 CAM 查询权限。

## 3. 先跑两条验证

```bash
TARGET_ERROR_ROOT=/绝对路径/target-error \
RESULTS_ROOT="$PWD/results" \
CONCURRENCY=2 \
bash run_context_tests.sh smoke all
```

`smoke` 每个场景只取前两条。确认成功后再全量运行。

## 4. 全量运行

```bash
TARGET_ERROR_ROOT=/绝对路径/target-error \
RESULTS_ROOT="$PWD/results" \
CONCURRENCY=12 \
TIMEOUT=45 \
RETRIES=3 \
bash run_context_tests.sh all all
```

第二个参数可选择测试组：

```bash
bash run_context_tests.sh all noctx  # target/error 无上下文基线
bash run_context_tests.sh all long   # target/error + long_context
bash run_context_tests.sh all types  # error + domain/dialogue_history/hotword
```

重复同一命令会跳过成功项并重试失败或缺失项。若希望保留失败项、不再重试：

```bash
RETRY_ERRORS=0 bash run_context_tests.sh all all
```

## 5. 实际注入格式

上下文不是拼在普通 ASR 文本提示词后面，而是在 WebSocket 建连后、发送音频前，通过腾讯接口的 `writeContent` JSON 结构发送。

长上下文和领域信息形式如下：

```json
{
  "context_type": "context",
  "prompt": [
    {
      "context_type": "scene",
      "context_data": [{"text": "上下文文本"}]
    }
  ]
}
```

`domain` 和 `dialogue_history` 会把内层 `context_type` 分别改为对应类型。热词使用：

```json
{
  "context_type": "context",
  "hotword_list": "薪易贷|10,风险敞口|10"
}
```

具体实现位于 `tencent_cloud_asr.py` 的 `build_context_message()` 和 `transcribe_once()`。

## 6. 输出

```text
results/
├── target_noctx/
├── error_noctx/
├── target_longctx/
├── error_longctx/
├── error_domain/
├── error_dialogue/
└── error_hotword/
```

每个目录包含：

- `items/*.json`：逐条请求、上下文类型、预测文本和错误信息
- `uttid_text.tsv`：`uttid` 与转录文本
- `summary.json`：成功/失败统计
- `target_error_comparison.tsv`：逐条 CER 对比
- `target_error_comparison_summary.json`：汇总指标

遇到中断时，已完成 JSON 会保留；再次执行相同命令即可继续。
