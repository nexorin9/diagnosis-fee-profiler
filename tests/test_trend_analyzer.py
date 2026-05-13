"""
趋势分析器测试
"""

import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.trend_analyzer import TrendAnalyzer, TrendAnalyzerError


class TestTrendAnalyzer(unittest.TestCase):
    """趋势分析器单元测试"""

    def setUp(self):
        """准备测试数据"""
        # 创建包含日期和费用的测试数据
        dates = pd.date_range('2025-01-01', periods=180, freq='D')
        np.random.seed(42)

        records = []
        for i, date in enumerate(dates):
            for dept in ['D01', 'D02', 'D03']:
                for drg in ['A01', 'B01']:
                    # 添加一些趋势上升的数据用于测试
                    trend_factor = 1 + (i / 180) * 0.3  # 随时间增长30%
                    base_fee = 5000 * np.random.uniform(0.9, 1.1) * trend_factor

                    records.append({
                        'order_date': date.strftime('%Y-%m-%d'),
                        'patient_id': f'P{i:05d}',
                        'dept_code': dept,
                        'drg_code': drg,
                        'total_fee': base_fee
                    })

        self.test_data = pd.DataFrame(records)

    def test_initialization(self):
        """测试趋势分析器初始化"""
        analyzer = TrendAnalyzer()
        self.assertIsNone(analyzer.data)

        analyzer_with_data = TrendAnalyzer(self.test_data)
        self.assertIsNotNone(analyzer_with_data.data)

    def test_set_data(self):
        """测试设置数据"""
        analyzer = TrendAnalyzer()
        analyzer.set_data(self.test_data)
        self.assertIsNotNone(analyzer.data)

    def test_calculate_monthly_trend(self):
        """测试月度趋势计算"""
        analyzer = TrendAnalyzer(self.test_data)
        result = analyzer.calculate_monthly_trend(
            self.test_data,
            drg_col='drg_code',
            dept_col='dept_code',
            fee_col='total_fee',
            date_col='order_date',
            min_cases=3
        )

        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('year_month', result.columns)
        self.assertIn('avg_fee', result.columns)
        self.assertIn('trend_direction', result.columns)
        self.assertIn('is_sustained_anomaly', result.columns)

    def test_calculate_quarterly_trend(self):
        """测试季度趋势计算"""
        analyzer = TrendAnalyzer(self.test_data)
        result = analyzer.calculate_quarterly_trend(
            self.test_data,
            drg_col='drg_code',
            dept_col='dept_code',
            fee_col='total_fee',
            date_col='order_date',
            min_cases=5
        )

        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('year_quarter', result.columns)
        self.assertIn('avg_fee', result.columns)

    def test_detect_sustained_anomaly(self):
        """测试持续异常检测"""
        analyzer = TrendAnalyzer(self.test_data)
        trend_df = analyzer.calculate_monthly_trend(self.test_data)

        anomalies = analyzer.detect_sustained_anomaly(trend_df=trend_df)

        self.assertIsInstance(anomalies, pd.DataFrame)

    def test_get_trend_summary_monthly(self):
        """测试月度趋势摘要"""
        analyzer = TrendAnalyzer(self.test_data)
        summary = analyzer.get_trend_summary(
            self.test_data,
            period='monthly',
            drg_col='drg_code',
            fee_col='total_fee',
            date_col='order_date'
        )

        self.assertIsInstance(summary, dict)
        self.assertIn('total_periods', summary)
        self.assertIn('up_trend_count', summary)
        self.assertIn('down_trend_count', summary)
        self.assertIn('anomaly_count', summary)

    def test_get_trend_summary_quarterly(self):
        """测试季度趋势摘要"""
        analyzer = TrendAnalyzer(self.test_data)
        summary = analyzer.get_trend_summary(
            self.test_data,
            period='quarterly',
            drg_col='drg_code',
            fee_col='total_fee',
            date_col='order_date'
        )

        self.assertIsInstance(summary, dict)
        self.assertIn('total_periods', summary)

    def test_empty_data(self):
        """测试空数据处理"""
        analyzer = TrendAnalyzer(pd.DataFrame())
        result = analyzer.calculate_monthly_trend()
        self.assertTrue(result.empty)

    def test_missing_columns(self):
        """测试缺少必需列时的错误处理"""
        analyzer = TrendAnalyzer()
        # 使用有数据但缺少必需列的DataFrame
        wrong_data = pd.DataFrame({
            'wrong_col': [1, 2, 3],
            'order_date': ['2025-01-01', '2025-01-02', '2025-01-03']
        })
        with self.assertRaises(TrendAnalyzerError):
            analyzer.calculate_monthly_trend(
                wrong_data,
                drg_col='drg_code',
                fee_col='total_fee',
                date_col='order_date'
            )

    def test_trend_direction_classification(self):
        """测试趋势方向分类"""
        analyzer = TrendAnalyzer(self.test_data)
        result = analyzer.calculate_monthly_trend(self.test_data)

        # 检查趋势方向是否只有 up/down/stable 三种值
        if not result.empty:
            valid_directions = {'up', 'down', 'stable'}
            actual_directions = set(result['trend_direction'].unique())
            self.assertTrue(actual_directions.issubset(valid_directions))


if __name__ == '__main__':
    unittest.main()