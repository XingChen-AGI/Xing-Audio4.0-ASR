# moss-trans-diar-pro

[返回总览](../README.md)

评测文件见 [结果目录](results/)。

- Notsofar1 的转写和五项指标均对应 129 条 Plaza 录音。重测使用 Plaza 参考 cuts 和 `chime8` 英文归一化。[Plaza 测评命令](../scripts/README.md#notsofar1-plaza)
- AliMeeting 和 RAMC 的总表读取各自目录下的主评测。[AliMeeting](results/alimeeting/) · [RAMC](results/ramc-test/)

## 测评结果

<!-- RESULTS_START -->
单位为百分比。MLC-SLM 和 CallHome 汇总 DER。`—` 表示对应指标未归档。

| 数据集 | DER (%) | WER (%) | cpWER (%) | tcpWER (%) | 来源 |
| --- | ---: | ---: | ---: | ---: | --- |
| aishell4 | 6.57 | 13.71 | 17.86 | 18.30 | [评测结果](../moss-trans-diar-pro/results/aishell4/) |
| alimeeting | 5.68 | 19.18 | 15.30 | 15.49 | [评测结果](../moss-trans-diar-pro/results/alimeeting/) |
| ramc-test | 17.48 | 20.03 | 21.16 | 21.24 | [评测结果](../moss-trans-diar-pro/results/ramc-test/) |
| ami-sdm-test | 13.27 | 21.52 | 21.26 | 22.17 | [评测结果](../moss-trans-diar-pro/results/ami-sdm-test/) |
| notsofar1-eval | 16.66 | 25.86 | 27.92 | 28.48 | [Plaza 子集](../moss-trans-diar-pro/results/notsofar1-eval/) |
| mlc-slm-dev | 9.83 | — | — | — | [评测结果](../moss-trans-diar-pro/results/mlc-slm-dev/) |
| callhome | 18.13 | — | — | — | [评测结果](../moss-trans-diar-pro/results/callhome/) |
<!-- RESULTS_END -->
