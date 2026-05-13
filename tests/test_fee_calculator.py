"""
费用计算器单元测试
"""

import pytest
import pandas as pd
import numpy as np
import os
import sys

# 添加 src 目录到 path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fee_calculator import (
    FeeCalculator, FeeCalculatorError, FeeStats
)


@pytest.fixture
def sample_data():
    """生成测试用模拟数据"""
    data = {
        'patient_id': [f'P{i:05d}' for i in range(100)],
        'order_id': [f'O{i:06d}' for i in range(100)],
        'dept_code': ['D01'] * 30 + ['D02'] * 40 + ['D03'] * 30,
        'doctor_id': [f'DOC{i % 10}' for i in range(100)],
        'drg_code': ['A01'] * 25 + ['A02'] * 35 + ['B01'] * 40,
        'drg_weight': [0.8] * 25 + [1.2] * 35 + [1.5] * 40,
        'total_fee': (
            [5000, 5200, 4800, 5100, 5300] * 5 +  # A01: 5人x5组
            [8000, 8200, 7800, 8400, 8100, 8300, 7900] * 5 +  # A02
            [12000, 11500, 12500, 11800, 12200] * 8  # B01
        ),
        'exam_category': ['检查'] * 50 + ['检验'] * 50,
    }
    return pd.DataFrame(data)


@pytest.fixture
def calculator(sample_data):
    """创建测试用计算器实例"""
    return FeeCalculator(sample_data)


class TestFeeCalculator:
    """FeeCalculator测试类"""

    def test_init(self):
        """测试初始化"""
        calc = FeeCalculator()
        assert calc.data is None

    def test_set_data(self, sample_data):
        """测试数据设置"""
        calc = FeeCalculator()
        calc.set_data(sample_data)
        assert calc.data is not None

    def test_calculate_fee_stats(self, calculator):
        """测试费用统计计算"""
        stats = calculator.calculate_fee_stats()

        assert 'drg_code' in stats.columns
        assert 'mean' in stats.columns
        assert 'median' in stats.columns
        assert 'std' in stats.columns
        assert len(stats) == 3  # 3个DRG组

    def test_calculate_fee_stats_missing_data(self):
        """测试缺少数据时的错误处理"""
        calc = FeeCalculator()
        with pytest.raises(FeeCalculatorError):
            calc.calculate_fee_stats()

    def test_calculate_fee_stats_missing_column(self, sample_data):
        """测试缺少列时的错误处理"""
        calc = FeeCalculator(sample_data)
        with pytest.raises(FeeCalculatorError):
            calc.calculate_fee_stats(group_by='nonexistent_col')

    def test_calculate_fee_by_category(self, calculator):
        """测试按类别统计费用"""
        category_stats = calculator.calculate_fee_by_category()

        assert 'drg_code' in category_stats.index.names or \
               len(category_stats) > 0

    def test_calculate_cmi_adjustment(self, calculator):
        """测试CMI校正"""
        result = calculator.calculate_cmi_adjustment()

        assert 'cmi_adjusted_fee' in result.columns
        # 验证计算逻辑
        assert result['cmi_adjusted_fee'].sum() > 0

    def test_calculate_dept_fee_profile(self, calculator):
        """测试科室费用画像"""
        profile = calculator.calculate_dept_fee_profile()

        assert 'dept_code' in profile.columns
        assert 'total_fee' in profile.columns
        assert 'avg_fee' in profile.columns

    def test_calculate_doctor_fee_profile(self, calculator):
        """测试医生费用画像"""
        profile = calculator.calculate_doctor_fee_profile()

        assert 'doctor_id' in profile.columns
        assert 'total_fee' in profile.columns

    def test_get_fee_summary_by_drg(self, calculator):
        """测试诊断组费用摘要"""
        summary = calculator.get_fee_summary_by_drg()

        assert len(summary) == 3  # 3个DRG组
        for drg_code, stats in summary.items():
            assert isinstance(stats, FeeStats)
            assert stats.count > 0
            assert stats.mean > 0

    def test_compare_fee_between_depts(self, calculator):
        """测试科室费用对比"""
        comparison = calculator.compare_fee_between_depts()

        assert 'dept_code' in comparison.columns
        assert 'avg_fee' in comparison.columns
        assert 'vs_hospital_avg' in comparison.columns

    def test_compare_fee_with_drg_filter(self, calculator):
        """测试带诊断筛选的科室费用对比"""
        comparison = calculator.compare_fee_between_depts(drg_code='A01')

        assert len(comparison) > 0
        # 只有A01诊断组的数据

    def test_fee_stats_dataclass(self):
        """测试FeeStats数据类"""
        stats = FeeStats(
            count=10,
            mean=1000.0,
            std=200.0,
            median=950.0,
            total=10000.0,
            min_val=700.0,
            max_val=1500.0,
            p25=850.0,
            p75=1150.0,
        )

        assert stats.count == 10
        assert stats.mean == 1000.0
        assert stats.median == 950.0


class TestFeeCalculatorEdgeCases:
    """边界情况测试"""

    def test_empty_dataframe(self):
        """测试空DataFrame"""
        df = pd.DataFrame(columns=['drg_code', 'total_fee'])
        calc = FeeCalculator(df)
        # 空DataFrame不报错，但结果为空
        stats = calc.calculate_fee_stats()
        assert len(stats) == 0

    def test_single_record(self):
        """测试单条记录"""
        df = pd.DataFrame({
            'drg_code': ['A01'],
            'total_fee': [5000]
        })
        calc = FeeCalculator(df)
        summary = calc.get_fee_summary_by_drg()
        assert 'A01' in summary

    def test_zero_weight(self):
        """测试零权重处理"""
        df = pd.DataFrame({
            'drg_code': ['A01'],
            'drg_weight': [0],
            'total_fee': [5000]
        })
        calc = FeeCalculator(df)
        result = calc.calculate_cmi_adjustment()
        # 零权重应该导致校正费用为0
        assert result['cmi_adjusted_fee'].iloc[0] == 0


class TestFactoryFunction:
    """工厂函数测试"""

    def test_create_fee_calculator(self, sample_data):
        """测试工厂函数"""
        calc = FeeCalculator(sample_data)
        assert calc.data is not None
        stats = calc.calculate_fee_stats()
        assert len(stats) > 0