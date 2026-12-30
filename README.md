# 医学视觉问答最小自我改进闭环

深度学习课程实验。冻结本地 Qwen2.5-VL-7B-Instruct，自动优化回答与修订提示。开发集提供错误反馈，验证集选择策略，更新后的提示参与下一轮。仅为受限 Harness 自我改进，不宣称外层优化算法自演化。

## 真实结果

开发/验证各32题，测试200题。两轮、每轮两个候选。

| 方法 | 验证准确率 | 测试准确率 | 首次回答测试准确率 |
|---|---:|---:|---:|
| 固定策略 | 62.50% | 82.00% | 83.00% |
| 错误反馈闭环 | 71.88% | 80.50% | 80.50% |
| 无反馈搜索 | 71.88% | 82.00% | 82.00% |

反馈闭环一次接受、一次拒绝更新。验证收益未迁移至测试。无反馈对照在首次测试后补充，属于探索性分析。只运行一次随机种子，不作显著提升/退化结论。

## 一分钟复核现有结果 无需 GPU

Python 3.10+，只用标准库；不需要图像、模型、网络或安装依赖。在仓库目录执行：

```bash
python verify_results.py
```

输出应为固定164/200、反馈161/200、无反馈164/200。程序检查原文件 SHA-256、原脚本语法、预测与答案一致性、两阶段统计、候选分数和接受规则，生成 verification/summary.csv 与 summary.json。

此步骤复核已保存结果，不等同于重新推理、训练或保证 GPU 运行可复现。

## 目录

- `engine/`：原始 V2 有反馈与无反馈搜索代码，内容保持不变。
- `run.py`：跨目录入口，通过配置路径调用原搜索逻辑；测试入口对两套冻结策略重新推理。
- `results/`：完整历史预测、策略、开发/验证/测试清单和失败 V1 记录。
- `archive/`：服务器原始代码、结果和机制分析的独立保留副本。
- `environment/original_freeze.txt`：服务器实际环境快照，含旧机器本地构建路径，仅供追溯，不能直接 pip install。
- `requirements.txt`：抽取的主要运行依赖；PyTorch 单独安装。
- `original_files.sha256.json`：保留记录的校验值。

## 重新推理所需环境与外部资源

原环境：Linux、Python3.12.3、RTX4090 24GB、torch2.8.0+cu128、torchvision0.23.0+cu128。V2搜索日志峰值已分配显存约16.10GB。不同驱动、设备和软件版本可能改变输出。

先安装适配机器的 GPU PyTorch，再执行：

```bash
python -m pip install -r requirements.txt
```

数据需自行取得原 SLAKE 目录，包含 train.json、validate.json、test.json 和 imgs/xmlab*/source.jpg；按原发布方使用条件获取。模型需自行取得完整 Qwen2.5-VL-7B-Instruct 权重、分词器与处理器文件。官方信息：

- SLAKE：https://www.med-vqa.com/slake/
- 模型：https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct

本仓库不附原始图像和模型。`results` 含实验问题、答案与预测，不表示拥有将源数据重新许可的权利。课程提交之外公开发布前，需核对相关数据条款。

## 搜索运行

先替换以下示例路径。每次使用新的输出目录，避免覆盖实验。

```bash
python run.py feedback --data-root /path/Slake1.0 --model-root /path/Qwen2.5-VL-7B-Instruct --output runs/feedback_01 --check-only
python run.py feedback --data-root /path/Slake1.0 --model-root /path/Qwen2.5-VL-7B-Instruct --output runs/feedback_01
python run.py no-feedback --data-root /path/Slake1.0 --model-root /path/Qwen2.5-VL-7B-Instruct --output runs/control_01
```

`--check-only` 只检查目录与策略格式，不验证全部数据内容、权重完整性或 GPU 能力。真实运行才按原逻辑筛选英文yes/no、排除KG、固定种子42，并检查抽中图像的分组与哈希交叉。

## 冻结后的测试

```bash
python run.py test --data-root /path/Slake1.0 --model-root /path/Qwen2.5-VL-7B-Instruct --output runs/test_feedback_01 --policy runs/feedback_01/final_policy.json
python run.py test --data-root /path/Slake1.0 --model-root /path/Qwen2.5-VL-7B-Instruct --output runs/test_control_01 --policy runs/control_01/final_policy.json
```

可选 `--baseline-policy` 指定初始策略，否则使用原初始提示。新版入口每次测试都重新评估基线和最终策略，最多800次生成；历史无反馈测试复用了基线，仅400次。因此新版不承诺复现历史调用总数。

输出路径与输入路径已配置化；核心生成、评分、候选与选择逻辑保留。运行会保存来源脚本及标注哈希。GPU重新运行尚未在整理后的入口上验证；本地已执行的验证范围见 VALIDATION.md。

## 机制与限制

固定输出协议在两阶段一致应用；策略只可修改两个提示字段。候选先在开发集前4题检查最终输出格式，再在验证集比较，严格提高才接受，同分保留。缓存可减少重复生成。最多12个开发错误传给改进器，不含对应图像。候选采样temperature0.7、top_p0.9；问答贪婪解码、每阶段最多16token。

小验证集、同图多问、患者独立性未知、仅一个种子、无图像依赖对照限制了结论。无反馈组和反馈组并非严格token等预算。不要根据已有测试成绩继续选择策略。完整最终提示见各搜索目录的final_policy.json。

## 提交

代码可作为本地 Git 仓库提交；上传远端需自行选择平台与可见范围。综述和实验技术报告单独提交。历史 `archive` 脚本保留服务器绝对路径，只作原始证据；新运行使用 `run.py`。这里不附许可证声明，避免对源数据或第三方模型作未经核实的授权。
