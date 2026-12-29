# SinoPhono Core

**汉语方言单音节记音工具** · Python 3.10+ · MIT

SinoPhono Core normalizes IPA transcriptions and citation tones for Chinese dialect research. It maps a syllable to six segment slots and a separate tone, and flags ambiguous alignments for review. The core runs offline using only the Python standard library.

同一条记音可能用不同字符表示。比如 `t͡sʰ` 带有连音符，`tsʰ` 没有，调值 `˥˩` 也可写作 `51`。本工具可以统一这些写法。遇到无法唯一判断音节结构的输入，它会返回歧义原因，供研究者复核。

## 快速开始 · Quick start

下载 [v0.1.0 源码](https://github.com/Zhuchen00123/SinoPhono-Core/releases/tag/v0.1.0) 并解压，或克隆仓库。进入源码根目录后即可离线运行演示和测试。无需安装第三方库或下载数据。

```sh
python -B -S -X utf8 demo.py
python -B -S -X utf8 test_core.py
```

如需在其他项目中导入，请在有 setuptools 构建环境的虚拟环境里，从源码目录运行 `python -m pip install .`。本仓库使用导入名 `sinophono_core`。

## 拆解一条读音

```python
from sinophono_core import SiniticIMVEV4Schema

schema = SiniticIMVEV4Schema()
r = schema.encode_split("t͡sʰ", "ɿ", "˥˩")
print(r.status, r.slots, r.tone)
# OK ('tsʰ', '<PAD>', '<PAD>', 'ɿ', '<PAD>', '<PAD>') 51
```

`encode_split(initial, final, tone)` 接收已经分开的声母、韵母和本调。下表以 `t / ian / 21` 为例。音段按位置记录，调值单独保存为字符串。

| I0 | I1 | M | N0 | N1 | E | tone |
| --- | --- | --- | --- | --- | --- | --- |
| t | `<PAD>` | i | a | `<PAD>` | n | 21 |

I0、I1 是声母位置，M 是介音，N0、N1 是韵核，E 是韵尾。`<PAD>` 表示该位置未用，`<ZERO>` 表示零声母。即使音段可解析，未提供本调时 `tone` 仍可能是 `None`。

## 保留歧义

```python
from sinophono_core import SiniticIMVEV4Schema

r = SiniticIMVEV4Schema().encode_split("t", "iuŋ", "35")
print(r.status, r.failure_code, r.slots)
# AMBIGUOUS AMBIGUOUS_FINAL_ALIGNMENT None
```

在默认规则下，`iuŋ` 的介音与韵核归属需要额外证据。演示中的 `iɔŋ` 是独立输入，不能用它自动改写原始记音。批量处理时先检查 `status`，保留 `AMBIGUOUS`、`UNKNOWN`、`REJECTED` 和相应的 `failure_code`，再决定哪些读法能进入后续分析。

## 版本范围 · Scope

v0.1.0 从 SinoPhono-bench 提取记音核心。它提供 132 个基础音标、音段修饰符解析、调值规范化和音节结构化。示例和测试均为合成输入。仓库不提供方言调查资料、模型权重、完整评测系统或跨方言预测结果。测试证明示例行为可复现，不代表所有方言或记音习惯都已覆盖。

See the [inventory sources](docs/native_table_provenance.md), [attribution notes](NOTICE) and [MIT license](LICENSE). To cite this release, use *SinoPhono Core*, version 0.1.0, and the [versioned repository URL](https://github.com/Zhuchen00123/SinoPhono-Core/tree/v0.1.0).
