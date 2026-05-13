# 诊断费用画像比对器

按 DRG/DIP 主诊断分组，对比同诊断下不同科室/医生的检查检验费用，发现系统性偏高案例，输出异常诊断组清单供科主任核查。

## 项目背景

在 DRG/DIP 付费模式下，同一诊断组内的费用异常可能意味着过度检查、漏诊或资源浪费。本工具帮助医院管理者快速定位可疑案例，实现精准核查。

## 核心功能

- **数据加载**：支持 CSV/Excel 格式的医嘱和诊断数据
- **诊断分组**：按 DRG/DIP 主诊断 ICD 编码归类
- **费用计算**：统计检查费、检验费各项指标（均值、标准差、中位数）
- **异常检测**：Z-score、IQR、百分位法多维检测
- **科室对比**：同诊断下不同科室费用画像对比
- **医生画像**：同诊断下不同医生费用差异分析
- **报告导出**：Excel/CSV 格式异常清单和对比表

## 技术栈

- Python 3.10+
- pandas / numpy：数据处理
- scikit-learn：统计异常检测
- matplotlib：可视化
- rich：CLI 美化

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 生成示例数据
python -m src.data_generator

# 运行分析
python -m src.cli analyze --input data/sample_orders.csv

# 交互式查询
python -m src.cli interactive
```

## 命令行参数说明

### analyze - 费用异常分析

```bash
python -m src.cli analyze -i <输入文件> [-o <输出目录>] [选项]
```

| 参数 | 缩写 | 说明 | 默认值 |
|------|------|------|--------|
| --input | -i | 医嘱数据文件路径 (CSV/Excel) | 必需 |
| --output-dir | -o | 输出目录 | output |
| --zscore-threshold | -z | Z-score阈值 (0.1-5.0) | 2.0 |
| --iqr-multiplier | -q | IQR倍数 (0.1-5.0) | 1.5 |
| --percentile-threshold | -p | 百分位阈值 (50.0-99.9) | 90.0 |
| --min-samples | -m | 每诊断组最小样本数 | 5 |

### load - 数据加载

```bash
python -m src.cli load -o <医嘱文件> -d <诊断文件> [-f <费用汇总文件>]
```

### visualize - 可视化报表

```bash
python -m src.cli visualize -i <输入文件> [-o <输出目录>] [-f html|png|both]
```

### export - 导出结果

```bash
python -m src.cli export -i <输入文件> -o <输出文件> [-f excel|csv] [-t anomaly|dept|doctor|all]
```

### trend - 趋势分析

```bash
python -m src.cli trend -i <输入文件> [-o <输出目录>] [-p monthly|quarterly] [-m <最小样本数>]
```

## 输出文件说明

| 文件类型 | 命名规则 | 说明 |
|----------|----------|------|
| 异常清单 | anomaly_list_YYYYMMDD_HHMMSS.csv | 所有检测到的异常明细 |
| 异常摘要 | anomaly_summary_YYYYMMDD_HHMMSS.csv | 按诊断组汇总的异常统计 |
| HTML报告 | report_YYYYMMDD_HHMMSS.html | 交互式可视化报表 |
| 费用分布图 | fee_distribution_YYYYMMDD_HHMMSS.png | 费用分布直方图 |
| 箱线图 | boxplot_YYYYMMDD_HHMMSS.png | 按诊断组分组的箱线图 |
| 趋势摘要 | trend_summary_YYYYMMDD_HHMMSS.csv | 月度/季度费用趋势统计 |
| 持续异常清单 | sustained_anomalies_YYYYMMDD_HHMMSS.csv | 连续多期异常的诊断组 |

## 目录结构

```
diagnosis-fee-profiler/
├── src/
│   ├── data_loader.py
│   ├── diagnosis_grouper.py
│   ├── fee_calculator.py
│   ├── anomaly_detector.py
│   ├── dept_profiler.py
│   ├── doctor_profiler.py
│   ├── visualizer.py
│   ├── exporter.py
│   └── cli.py
├── data/
├── output/
├── tests/
├── config.yaml
└── README.md
```

## 输出示例

| 诊断组 | 科室 | 平均费用 | Z-score | 异常等级 |
|--------|------|----------|---------|----------|
| G39-A | 呼吸内科 | ¥8,520 | 2.8 | 高 |
| K55-B | 消化内科 | ¥6,230 | 2.1 | 中 |

## 使用场景

- 科主任月度核查
- 医保办费用审计
- 医务科质控分析

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |