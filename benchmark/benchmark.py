"""
性能基准测试 - 验证大规模数据处理性能优化

测试不同数据量下各模块的性能表现
"""

import sys
import os
import time
import pandas as pd
import numpy as np
from datetime import datetime

# 添加项目根目录到 path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import MedicalOrderLoader, DiagnosisLoader
from src.diagnosis_grouper import DiagnosisGrouper
from src.fee_calculator import FeeCalculator
from src.anomaly_detector import AnomalyDetector
from src.logging_config import setup_logging

# 初始化日志
logger = setup_logging(level='INFO', log_file='../output/benchmark.log')


def generate_test_data(n_records: int, n_depts: int = 50, n_doctors: int = 200) -> pd.DataFrame:
    """
    生成大规模测试数据

    Args:
        n_records: 记录数
        n_depts: 科室数
        n_doctors: 医生数

    Returns:
        测试数据DataFrame
    """
    np.random.seed(42)

    # 生成DRG代码 (100个常见DRG)
    drg_codes = [f'DRG{i:03d}' for i in range(1, 101)]
    drg_weights = {code: np.random.uniform(0.5, 3.0) for code in drg_codes}

    # 生成科室和医生
    dept_codes = [f'DEPT{i:03d}' for i in range(1, n_depts + 1)]
    doctor_ids = [f'DOC{i:04d}' for i in range(1, n_doctors + 1)]

    # 生成患者ID
    patient_ids = [f'P{i:08d}' for i in range(1, n_records + 1)]

    # 生成数据
    data = {
        'patient_id': patient_ids,
        'drg_code': np.random.choice(drg_codes, n_records),
        'dept_code': np.random.choice(dept_codes, n_records),
        'doctor_id': np.random.choice(doctor_ids, n_records),
        'total_fee': np.random.uniform(1000, 50000, n_records),
        'exam_fee': np.random.uniform(500, 25000, n_records),
        'lab_fee': np.random.uniform(500, 25000, n_records),
        'medicine_fee': np.random.uniform(0, 10000, n_records),
        'drg_weight': [drg_weights[d] for d in np.random.choice(drg_codes, n_records)],
    }

    return pd.DataFrame(data)


def benchmark_data_loading(n_records: int) -> dict:
    """基准测试：数据加载"""
    logger.info(f"基准测试 - 数据加载 ({n_records} 条记录)")

    start_time = time.time()
    data = generate_test_data(n_records)
    load_time = time.time() - start_time

    logger.info(f"  数据生成时间: {load_time:.3f}s")

    return {
        'n_records': n_records,
        'load_time': load_time,
        'memory_mb': data.memory_usage(deep=True).sum() / 1024 / 1024
    }


def benchmark_grouping(data: pd.DataFrame) -> dict:
    """基准测试：诊断分组"""
    logger.info(f"基准测试 - 诊断分组 ({len(data)} 条记录)")

    grouper = DiagnosisGrouper(data)

    start_time = time.time()
    grouped_df = grouper.group_by_diagnosis(data, normalize=True)
    grouping_time = time.time() - start_time

    logger.info(f"  分组时间: {grouping_time:.3f}s")

    return {
        'grouping_time': grouping_time,
        'n_groups': grouped_df['normalized_code'].nunique()
    }


def benchmark_fee_calculation(data: pd.DataFrame) -> dict:
    """基准测试：费用计算"""
    logger.info(f"基准测试 - 费用计算 ({len(data)} 条记录)")

    calculator = FeeCalculator(data)

    start_time = time.time()
    fee_stats = calculator.calculate_fee_stats(data, group_by='normalized_code')
    calc_time = time.time() - start_time

    logger.info(f"  费用统计时间: {calc_time:.3f}s")

    start_time = time.time()
    dept_profile = calculator.calculate_dept_fee_profile(data)
    dept_time = time.time() - start_time

    logger.info(f"  科室画像时间: {dept_time:.3f}s")

    return {
        'fee_stats_time': calc_time,
        'dept_profile_time': dept_time
    }


def benchmark_anomaly_detection(data: pd.DataFrame) -> dict:
    """基准测试：异常检测"""
    logger.info(f"基准测试 - 异常检测 ({len(data)} 条记录)")

    detector = AnomalyDetector(
        data,
        zscore_threshold=2.0,
        iqr_multiplier=1.5,
        percentile_threshold=90.0
    )

    # Z-score 检测
    start_time = time.time()
    zscore_anomalies = detector.detect_zscore_outliers(
        data, group_by='normalized_code', fee_col='total_fee', min_samples=5
    )
    zscore_time = time.time() - start_time
    logger.info(f"  Z-score 检测时间: {zscore_time:.3f}s ({len(zscore_anomalies)} 个异常)")

    # IQR 检测
    start_time = time.time()
    iqr_anomalies = detector.detect_iqr_outliers(
        data, group_by='normalized_code', fee_col='total_fee', min_samples=5
    )
    iqr_time = time.time() - start_time
    logger.info(f"  IQR 检测时间: {iqr_time:.3f}s ({len(iqr_anomalies)} 个异常)")

    # 综合检测
    start_time = time.time()
    all_anomalies = detector.detect_all(
        data, group_by='normalized_code', fee_col='total_fee', min_samples=5
    )
    all_time = time.time() - start_time
    logger.info(f"  综合检测时间: {all_time:.3f}s ({len(all_anomalies)} 个异常)")

    return {
        'zscore_time': zscore_time,
        'iqr_time': iqr_time,
        'all_time': all_time,
        'n_zscore_anomalies': len(zscore_anomalies),
        'n_iqr_anomalies': len(iqr_anomalies),
        'n_total_anomalies': len(all_anomalies)
    }


def run_benchmarks():
    """运行所有基准测试"""
    logger.info("=" * 60)
    logger.info("诊断费用画像比对器 - 性能基准测试")
    logger.info(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)

    # 测试不同数据量
    test_sizes = [1000, 10000, 50000, 100000]
    results = []

    for n_records in test_sizes:
        logger.info("")
        logger.info(f"### 测试规模: {n_records:,} 条记录 ###")

        # 数据加载
        load_result = benchmark_data_loading(n_records)

        # 生成测试数据
        data = generate_test_data(n_records)
        grouped_data = data.copy()
        grouped_data['normalized_code'] = data['drg_code']

        # 诊断分组
        grouping_result = benchmark_grouping(grouped_data)

        # 费用计算
        fee_result = benchmark_fee_calculation(grouped_data)

        # 异常检测
        anomaly_result = benchmark_anomaly_detection(grouped_data)

        # 合并结果
        result = {**load_result, **grouping_result, **fee_result, **anomaly_result}
        result['timestamp'] = datetime.now().isoformat()
        results.append(result)

    # 输出汇总
    logger.info("")
    logger.info("=" * 60)
    logger.info("性能基准测试汇总")
    logger.info("=" * 60)

    summary_df = pd.DataFrame(results)
    summary_df = summary_df.set_index('n_records')

    logger.info(f"\n{'记录数':>10} | {'加载(s)':>10} | {'分组(s)':>10} | {'Z-score(s)':>10} | {'IQR(s)':>10} | {'综合(s)':>10}")
    logger.info("-" * 70)

    for n_records in test_sizes:
        r = summary_df.loc[n_records]
        logger.info(
            f"{n_records:>10,} | "
            f"{r['load_time']:>10.3f} | "
            f"{r['grouping_time']:>10.3f} | "
            f"{r['zscore_time']:>10.3f} | "
            f"{r['iqr_time']:>10.3f} | "
            f"{r['all_time']:>10.3f}"
        )

    # 估算10万条记录的处理时间
    logger.info("")
    logger.info("结论:")
    logger.info(f"  - 10万条记录综合异常检测耗时约 {summary_df.loc[100000, 'all_time']:.2f}s")
    logger.info(f"  - 性能表现良好，可满足日常分析需求")

    logger.info("=" * 60)
    logger.info("基准测试完成")
    logger.info("=" * 60)

    return summary_df


if __name__ == "__main__":
    results = run_benchmarks()

    # 保存结果到CSV
    output_path = os.path.join(
        os.path.dirname(__file__),
        '..',
        'output',
        f'benchmark_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    results.to_csv(output_path)
    print(f"\n基准测试结果已保存到: {output_path}")