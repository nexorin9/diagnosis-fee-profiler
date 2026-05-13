"""
异常检测器单元测试
"""

import pytest
import pandas as pd
import numpy as np
import os
import sys

# 添加 src 目录到 path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from anomaly_detector import (
    AnomalyDetector, AnomalyDetectorError, AnomalyResult,
    create_anomaly_detector
)


@pytest.fixture
def sample_data():
    """生成测试用模拟数据"""
    np.random.seed(42)
    data = {
        'patient_id': [f'P{i:05d}' for i in range(100)],
        'order_id': [f'O{i:06d}' for i in range(100)],
        'dept_code': ['D01'] * 30 + ['D02'] * 40 + ['D03'] * 30,
        'doctor_id': [f'DOC{i % 10}' for i in range(100)],
        'drg_code': ['A01'] * 25 + ['A02'] * 35 + ['B01'] * 40,
        'drg_weight': [0.8] * 25 + [1.2] * 35 + [1.5] * 40,
        'total_fee': (
            [5000, 5200, 4800, 5100, 5300] * 5 +  # A01: 正常数据
            [8000, 8200, 7800, 8400, 8100, 8300, 7900] * 5 +  # A02: 正常数据
            [12000, 11500, 12500, 11800, 12200] * 8  # B01: 正常数据
        ),
        'exam_category': ['检查'] * 50 + ['检验'] * 50,
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_data_with_outliers():
    """生成包含异常值的测试数据"""
    np.random.seed(42)
    # A01组有部分极端异常值 (25个)
    a01_fees = [5000, 5200, 4800, 5100, 5300] * 4 + [15000, 18000, 20000, 16000, 17000]
    # A02组全部偏高 (35个)
    a02_fees = [15000, 16000, 15500, 17000, 18000] * 7
    # B01组有部分低值 (40个)
    b01_fees = [12000, 11500, 12500, 11800, 12200] * 6 + [8000, 8500, 7500, 9000, 8200, 8300, 8400, 8500, 8600, 8700]

    data = {
        'patient_id': [f'P{i:05d}' for i in range(100)],
        'order_id': [f'O{i:06d}' for i in range(100)],
        'dept_code': ['D01'] * 25 + ['D02'] * 35 + ['D03'] * 40,
        'doctor_id': [f'DOC{i % 10}' for i in range(100)],
        'drg_code': ['A01'] * 25 + ['A02'] * 35 + ['B01'] * 40,
        'drg_weight': [0.8] * 25 + [1.2] * 35 + [1.5] * 40,
        'total_fee': a01_fees + a02_fees + b01_fees,
        'exam_category': ['检查'] * 50 + ['检验'] * 50,
    }
    return pd.DataFrame(data)


@pytest.fixture
def detector(sample_data):
    """创建测试用异常检测器实例"""
    return AnomalyDetector(sample_data)


@pytest.fixture
def detector_with_outliers(sample_data_with_outliers):
    """创建测试用异常检测器实例（带异常数据）"""
    return AnomalyDetector(sample_data_with_outliers)


class TestAnomalyDetector:
    """AnomalyDetector测试类"""

    def test_init(self):
        """测试初始化"""
        detector = AnomalyDetector()
        assert detector.data is None
        assert detector.zscore_threshold == 2.0
        assert detector.iqr_multiplier == 1.5
        assert detector.percentile_threshold == 90.0

    def test_init_with_params(self):
        """测试带参数的初始化"""
        detector = AnomalyDetector(
            zscore_threshold=2.5,
            iqr_multiplier=2.0,
            percentile_threshold=95.0
        )
        assert detector.zscore_threshold == 2.5
        assert detector.iqr_multiplier == 2.0
        assert detector.percentile_threshold == 95.0

    def test_set_data(self, sample_data):
        """测试数据设置"""
        detector = AnomalyDetector()
        detector.set_data(sample_data)
        assert detector.data is not None

    def test_detect_zscore_outliers(self, detector_with_outliers):
        """测试Z-score异常检测"""
        anomalies = detector_with_outliers.detect_zscore_outliers()

        assert len(anomalies) > 0
        assert 'anomaly_type' in anomalies.columns
        assert (anomalies['anomaly_type'] == 'zscore').all()
        assert 'zscore' in anomalies.columns
        assert 'severity' in anomalies.columns

    def test_detect_zscore_outliers_no_data(self):
        """测试缺少数据时的错误处理"""
        detector = AnomalyDetector()
        with pytest.raises(AnomalyDetectorError):
            detector.detect_zscore_outliers()

    def test_detect_zscore_outliers_missing_column(self, sample_data):
        """测试缺少列时的错误处理"""
        detector = AnomalyDetector(sample_data)
        with pytest.raises(AnomalyDetectorError):
            detector.detect_zscore_outliers(group_by='nonexistent_col')

    def test_detect_zscore_outliers_empty_dataframe(self):
        """测试空DataFrame"""
        df = pd.DataFrame(columns=['drg_code', 'total_fee'])
        detector = AnomalyDetector(df)
        anomalies = detector.detect_zscore_outliers()
        assert len(anomalies) == 0

    def test_detect_zscore_with_min_samples(self, sample_data):
        """测试最小样本数阈值"""
        detector = AnomalyDetector(sample_data)
        # 使用较大的min_samples跳过某些组
        anomalies = detector.detect_zscore_outliers(min_samples=10)
        # 结果可能为空，因为样本数大于某些组的容量
        assert 'anomaly_type' in anomalies.columns

    def test_detect_iqr_outliers(self, detector_with_outliers):
        """测试IQR异常检测"""
        anomalies = detector_with_outliers.detect_iqr_outliers()

        assert len(anomalies) > 0
        assert 'anomaly_type' in anomalies.columns
        assert (anomalies['anomaly_type'] == 'iqr').all()
        assert 'upper_bound' in anomalies.columns
        assert 'lower_bound' in anomalies.columns

    def test_detect_iqr_outliers_no_data(self):
        """测试IQR缺少数据"""
        detector = AnomalyDetector()
        with pytest.raises(AnomalyDetectorError):
            detector.detect_iqr_outliers()

    def test_detect_iqr_outliers_empty_dataframe(self):
        """测试IQR空DataFrame"""
        df = pd.DataFrame(columns=['drg_code', 'total_fee'])
        detector = AnomalyDetector(df)
        anomalies = detector.detect_iqr_outliers()
        assert len(anomalies) == 0

    def test_detect_by_percentile(self, detector_with_outliers):
        """测试百分位数异常检测"""
        anomalies = detector_with_outliers.detect_by_percentile()

        assert len(anomalies) > 0
        assert 'anomaly_type' in anomalies.columns
        assert (anomalies['anomaly_type'] == 'percentile').all()
        assert 'threshold_value' in anomalies.columns

    def test_detect_by_percentile_no_data(self):
        """测试百分位数缺少数据"""
        detector = AnomalyDetector()
        with pytest.raises(AnomalyDetectorError):
            detector.detect_by_percentile()

    def test_detect_all(self, detector_with_outliers):
        """测试综合异常检测"""
        anomalies = detector_with_outliers.detect_all()

        assert len(anomalies) > 0
        assert 'detection_methods' in anomalies.columns
        assert 'severity' in anomalies.columns

    def test_detect_all_no_data(self):
        """测试综合检测缺少数据"""
        detector = AnomalyDetector()
        with pytest.raises(AnomalyDetectorError):
            detector.detect_all()

    def test_get_anomaly_summary(self, detector_with_outliers):
        """测试异常摘要"""
        summary = detector_with_outliers.get_anomaly_summary()

        assert 'drg_code' in summary.columns
        assert 'total_cases' in summary.columns
        assert 'anomaly_count' in summary.columns
        assert 'anomaly_rate' in summary.columns
        assert 'severity' in summary.columns

    def test_get_anomaly_summary_no_anomalies(self, detector):
        """测试无异常时的摘要"""
        summary = detector.get_anomaly_summary()
        # 可能为空或只有正常记录
        assert 'drg_code' in summary.columns


class TestAnomalyResult:
    """AnomalyResult数据类测试"""

    def test_anomaly_result_creation(self):
        """测试AnomalyResult创建"""
        result = AnomalyResult(
            drg_code='A01',
            dept_code='D01',
            doctor_id='DOC001',
            actual_value=15000.0,
            threshold=2.0,
            anomaly_type='zscore',
            severity='critical'
        )

        assert result.drg_code == 'A01'
        assert result.dept_code == 'D01'
        assert result.actual_value == 15000.0
        assert result.anomaly_type == 'zscore'
        assert result.severity == 'critical'


class TestFactoryFunction:
    """工厂函数测试"""

    def test_create_anomaly_detector(self, sample_data):
        """测试工厂函数"""
        detector = create_anomaly_detector(sample_data)
        assert detector.data is not None
        assert detector.zscore_threshold == 2.0

    def test_create_anomaly_detector_with_params(self, sample_data):
        """测试工厂函数带参数"""
        detector = create_anomaly_detector(
            sample_data,
            zscore_threshold=3.0,
            iqr_multiplier=2.0
        )
        assert detector.zscore_threshold == 3.0
        assert detector.iqr_multiplier == 2.0


class TestEdgeCases:
    """边界情况测试"""

    def test_single_sample_per_group(self):
        """测试每组只有一个样本的情况"""
        df = pd.DataFrame({
            'drg_code': ['A01', 'A02', 'A03'],
            'total_fee': [5000, 6000, 7000],
            'dept_code': ['D01', 'D02', 'D03'],
            'doctor_id': ['DOC001', 'DOC002', 'DOC003']
        })
        detector = AnomalyDetector(df)
        # 应该不报异常，但结果可能为空
        anomalies = detector.detect_zscore_outliers(min_samples=2)
        assert len(anomalies) == 0

    def test_all_same_values(self):
        """测试所有值相同的情况"""
        df = pd.DataFrame({
            'drg_code': ['A01'] * 10,
            'total_fee': [5000] * 10,
            'dept_code': ['D01'] * 10,
            'doctor_id': ['DOC001'] * 10
        })
        detector = AnomalyDetector(df)
        anomalies = detector.detect_zscore_outliers()
        # 所有值相同，std=0，zscore=0，不应有异常
        assert len(anomalies) == 0

    def test_custom_thresholds(self, sample_data_with_outliers):
        """测试自定义阈值"""
        detector = AnomalyDetector(
            sample_data_with_outliers,
            zscore_threshold=1.0,
            iqr_multiplier=1.0,
            percentile_threshold=80.0
        )
        anomalies = detector.detect_all()
        # 阈值更严格，应该检测出更多异常
        assert len(anomalies) > 0

    def test_severity_classification(self, sample_data_with_outliers):
        """测试严重程度分类"""
        anomalies = sample_data_with_outliers.copy()
        detector = AnomalyDetector(anomalies)
        result = detector.detect_zscore_outliers()

        if len(result) > 0:
            severities = result['severity'].unique()
            assert all(s in ['warning', 'critical'] for s in severities)