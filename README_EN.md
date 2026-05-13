# Diagnosis Fee Profiler

Compare examination and laboratory costs across different departments/doctors within the same DRG/DIP primary diagnosis group to identify systematically elevated cases, outputting an anomaly list for department director review.

## Project Background

Under DRG/DIP payment models, cost anomalies within the same diagnosis group may indicate over-examination, missed diagnosis, or resource waste. This tool helps hospital administrators quickly locate suspicious cases for targeted investigation.

## Core Features

- **Data Loading**: Supports CSV/Excel format for order and diagnosis data
- **Diagnosis Grouping**: Groups by DRG/DIP primary diagnosis ICD codes
- **Fee Calculation**: Computes statistics (mean, std, median) for examination and laboratory costs
- **Anomaly Detection**: Multi-dimensional detection using Z-score, IQR, and percentile methods
- **Department Comparison**: Fee profile comparison across departments within the same diagnosis
- **Doctor Profiling**: Cost variance analysis across doctors within the same diagnosis
- **Report Export**: Excel/CSV format anomaly lists and comparison tables

## Tech Stack

- Python 3.10+
- pandas / numpy: data processing
- scikit-learn: statistical anomaly detection
- matplotlib: visualization
- rich: CLI美化

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate sample data
python -m src.data_generator

# Run analysis
python -m src.cli analyze --input data/sample_orders.csv

# Interactive query
python -m src.cli interactive
```

## Command Line Arguments

### analyze - Fee Anomaly Analysis

```bash
python -m src.cli analyze -i <input_file> [-o <output_dir>] [options]
```

| Parameter | Abbr | Description | Default |
|------|------|------|--------|
| --input | -i | Order data file path (CSV/Excel) | Required |
| --output-dir | -o | Output directory | output |
| --zscore-threshold | -z | Z-score threshold (0.1-5.0) | 2.0 |
| --iqr-multiplier | -q | IQR multiplier (0.1-5.0) | 1.5 |
| --percentile-threshold | -p | Percentile threshold (50.0-99.9) | 90.0 |
| --min-samples | -m | Minimum samples per diagnosis group | 5 |

### load - Data Loading

```bash
python -m src.cli load -o <order_file> -d <diagnosis_file> [-f <fee_summary_file>]
```

### visualize - Visual Report

```bash
python -m src.cli visualize -i <input_file> [-o <output_dir>] [-f html|png|both]
```

### export - Export Results

```bash
python -m src.cli export -i <input_file> -o <output_file> [-f excel|csv] [-t anomaly|dept|doctor|all]
```

### trend - Trend Analysis

```bash
python -m src.cli trend -i <input_file> [-o <output_dir>] [-p monthly|quarterly] [-m <min_samples>]
```

## Output File Description

| File Type | Naming Convention | Description |
|----------|------|------|
| Anomaly List | anomaly_list_YYYYMMDD_HHMMSS.csv | All detected anomaly details |
| Anomaly Summary | anomaly_summary_YYYYMMDD_HHMMSS.csv | Anomaly statistics by diagnosis group |
| HTML Report | report_YYYYMMDD_HHMMSS.html | Interactive visualization report |
| Fee Distribution Chart | fee_distribution_YYYYMMDD_HHMMSS.png | Fee distribution histogram |
| Box Plot | boxplot_YYYYMMDD_HHMMSS.png | Box plot grouped by diagnosis |
| Trend Summary | trend_summary_YYYYMMDD_HHMMSS.csv | Monthly/quarterly fee trend statistics |
| Sustained Anomaly List | sustained_anomalies_YYYYMMDD_HHMMSS.csv | Diagnosis groups with consecutive multi-period anomalies |

## Directory Structure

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

## Output Example

| Diagnosis Group | Department | Average Fee | Z-score | Anomaly Level |
|--------|------|------|---------|------|
| G39-A | Respiratory Medicine | ¥8,520 | 2.8 | High |
| K55-B | Gastroenterology | ¥6,230 | 2.1 | Medium |

## Use Cases

- Monthly review by department directors
- Medical insurance office fee audit
- Medical quality control analysis by medical affairs department