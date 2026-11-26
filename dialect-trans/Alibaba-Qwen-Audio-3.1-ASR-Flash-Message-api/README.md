# 1. Alibaba-Qwen-Audio-3.1-ASR-Flash-Message-api · 方言ASR能力

阿里云百炼实时识别（WebSocket），模型 `qwen-audio-3.1-asr-flash-message`，按 100ms 分片实时发送；每把 Key 开 `--streams-per-key` 路并发。每条结果另存 `<output-dir>/items/<uttid>.json`。

密钥为配置文件传入、输入支持 wav.list / wav.scp / 单个音频、输出可选 text / json。

## 目录

| 文件 | 说明 |
|---|---|
| `aliyun_qwen_message_asr.py` | 调用脚本（依赖同目录 `aliyun_qwen_asr.py`） |
| `aliyun_qwen_asr.py` | Message 脚本依赖的公共代码（凭据池、结果文件等） |
| `asr_io.py` | 输入/输出公共模块：wav.list / wav.scp / 单个音频；text / json 输出 |
| `config.json` | **接口配置**（`YOUR_` 占位符换成自己的密钥） |
| `run.sh` | 一键运行：识别（stage 0）+ CER（stage 1），本场景参数已写好 |
| `requirements.txt` | 依赖 |

## 方言ASR能力的处理

加 `--keep-dialect` 保留方言用字；不加时粤语"系啊"会被改写成"是啊"。

## 配置 `config.json`

```json
{
  "accounts": [
    {
      "name": "account_1",
      "base_url": "https://YOUR_WORKSPACE_ID.cn-beijing.maas.aliyuncs.com/api/v1",
      "api_keys": [
        "YOUR_DASHSCOPE_API_KEY"
      ]
    }
  ]
}
```

| 字段 | 说明 |
|---|---|
| `accounts` | 可配多个账号/多把 Key；base_url 必须是开通了 Message 模型的业务空间地址（`YOUR_WORKSPACE_ID` 换成自己的业务空间，如 ws-xxxx） |

`YOUR_` 开头的值是占位符，换成自己的密钥；没换时脚本会提示未填写。填好密钥后不要把 `config.json` 提交到代码仓库或发给无关人员。

## 输入与输出

- 输入 `--input`：`wav.list`（每行一个音频路径，uttid 取文件名）、`wav.scp`（每行 `uttid 路径`）、或单个音频路径；列表中的相对路径按列表所在目录解析。
- 输出：`--output` 指定的结果文件，`--format text|json`。text 每行 `uttid 识别结果`；json 每行一个 JSON 对象 `{"uttid", "wav", "text"}`（JSON Lines）。
- 断点续跑：结果文件里已有的 uttid 再次运行时跳过。

## 运行

`run.sh` 分 stage 执行：**stage 0** 解码 → **stage 1** 计算 CER。默认两个 stage 都跑，`--stage N --stop_stage M` 指定范围。

```bash
pip install -r requirements.txt
# 先在 config.json 填写密钥
bash run.sh /path/to/test_set/wav.scp /path/to/test_set/text ./results   # 测试集 + CER
bash run.sh --stage 1 /path/to/test_set/wav.scp /path/to/test_set/text ./results   # 只重算 CER
```

直接调用脚本：

```bash
python aliyun_qwen_message_asr.py --config config.json --streams-per-key 8 [--keep-dialect] --input wav.scp --output-dir work --output hyp.txt --format text
```

## CER 计算

`../computer_wer.py`（上一级目录，各模型共用）先对参考和识别文本做文本规范化（繁转简、数字/单位/年份读法统一、去标点等，规则见 `../README_TN.md`），再按汉字逐字、英文按词对齐，`errs-hyp.txt` 第一行的 `%WER` 对中文即逐字 CER。缺失的识别结果按整句删除计入。


# 2. 单一测试集方言翻译评测脚本

针对**单个测试集**计算三个指标：BLEU / qwen 一致性 / ds 分数。三个输入均为
`key<空白>文本` 的纯文本，**无需 jsonl、无需测试集名映射表**。

| 脚本 | 用法 | 产物 |
|---|---|---|
| `eval_bleu.sh` | `bash eval_bleu.sh <待测> <普通话标注> <输出.bleu>` | `<输出>.bleu` |
| `eval_consistency.sh` | 有方言：`bash eval_consistency.sh <待测> <方言标注> <普通话标注> <输出前缀>`<br>无方言：`bash eval_consistency.sh <待测> <普通话标注> <输出前缀>` | `<前缀>.eval_dialect_consistency.{jsonl,summary.json}` |
| `eval_ds.sh` | 有方言：`bash eval_ds.sh <待测> <方言标注> <普通话标注> <输出前缀>`<br>无方言：`bash eval_ds.sh <待测> <普通话标注> <输出前缀>` | `<前缀>.eval_ds.{tsv,score.tsv}` |

## 输入

- **待测文档**：每行 `<key> <机器译文>`
- **方言标注**：每行 `<key> <方言原文>`（评委上下文；ds 的 source 列）
- **普通话标注**：每行 `<key> <参考普通话译文>`

`eval_consistency.sh` 与 `eval_ds.sh` 都**可不传方言标注**（此时评判 prompt 不含方言原文，
—— 一致性不传 `--source-file`、ds 换用无方言原文版评委）：

```bash
bash eval_consistency.sh <待测> <普通话标注> <输出前缀>
bash eval_ds.sh          <待测> <普通话标注> <输出前缀>
```

## 从 ASR 结果生成评测输入

本目录 ASR 脚本的输出（`uttid 识别结果` 纯文本 / `--format json` 的 `.jsonl` /
输出目录里的 `uttid_text.tsv` / `items/` 明细）用 `asr_to_eval_input.py` 转成上面的
`key<空白>文本`，并做最简 key 规范化（默认去音频扩展名、去 `_16k` 后缀）：

```bash
python asr_to_eval_input.py -i results/hyp.txt -o pred.txt   # 文本结果(默认识别)
python asr_to_eval_input.py -i results/hyp.jsonl             # JSON Lines
python asr_to_eval_input.py -i results/work/items            # items/ 明细目录
python asr_to_eval_input.py -i results/uttid_text.tsv        # ASR 的 TSV
python asr_to_eval_input.py -i hyp.txt --prefix-add seg_ --no-normalize
```

`pred.txt` 即可作为 `eval_*.sh` 的 `<待测>`（或 `<方言标注>`）输入。

## 示例

```bash
PRED=/path/to/pred.txt DIAL=/path/to/dialect.txt REF=/path/to/mandarin.txt
bash eval_bleu.sh        $PRED $REF       /path/out/xxx.bleu
bash eval_consistency.sh $PRED $DIAL $REF /path/out/xxx   # 有方言标注
bash eval_ds.sh          $PRED $DIAL $REF /path/out/xxx   # 有方言标注
bash eval_consistency.sh $PRED $REF       /path/out/xxx   # 无方言标注
bash eval_ds.sh          $PRED $REF       /path/out/xxx   # 无方言标注
```

运行前请激活含 `sacrebleu / requests / tqdm` 的环境（`dst` 或 `slm_vllm_qwen3.5` 均可）。
qwen 一致性 / ds 均调用外部 API，需联网。

## 底层工具

一致性 / ds 的原始工具只吃 jsonl source，故提供了可直接读 `key+文本` 的版本
（自动识别 jsonl 或纯文本，**无需转换**）：

| 文件 | 作用 |
|---|---|
| `tools/compute-bleu.py` | BLEU 计算（sacrebleu, tokenize=zh） |
| `tools/eval_dialect_consistency_txt.py` | qwen 一致性评测（Qwen3.8-Max API 评委, 0-10 分制, 阈值 6），source 支持纯文本 |
| `tools/build_ast_eval_tsv_txt.py` | ds 的 4 列 TSV 构建，source 支持纯文本 |
| `tools/eval_score_ds.py` | ds 评委（DeepSeek, 1-5 分制） |
| `tools/build_ast_eval_tsv_nodialect.py` | 无方言原文版 ds 的 3 列 TSV 构建（仅参考+待测） |
| `tools/eval_score_ds_nodialect.py` | 无方言原文版 ds 评委 |

## 注意事项

1. **样本集驱动**：BLEU 由**普通话标注**驱动；一致性 / ds 由**方言标注**（source）驱动，
   三方的 key 需一致（本模式不做 key 对齐）。
2. **ds 分文件列布局**（脚本按表头定位 `score` 列取均值，已处理）：
   - 有方言原文版（6 列）：`id source_dialect reference_mandarin machine_translation score reason`
   - 无方言原文版（5 列）：`id reference_mandarin machine_translation score reason`
3. 脚本内**不 activate conda**，运行前请自行激活环境。
