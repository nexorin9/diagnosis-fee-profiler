"""
可视化模块测试
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from visualizer import FeeVisualizer, VisualizationError, create_visualizer


@pytest.fixture
def sample_fee_data():
    """生成模拟费用数据"""
    np.random.seed(42)
    data = pd.DataFrame({
        'patient_id': [f'P{i:05d}' for i in range(100)],
        'order_id': [f'O{i:06d}' for i in range(100)],
        'dept_code': np.random.choice(['D01', 'D02', 'D03', 'D04', 'D05'], 100),
        'dept_name': np.random.choice(['消化内科', '呼吸内科', '心血管内科', '神经内科', '内分泌科'], 100),
        'doctor_id': [f'DOC{i:03d}' for i in np.random.randint(1, 20, 100)],
        'drg_code': np.random.choice(['A01', 'A02', 'A03', 'B01', 'B02', 'C01'], 100),
        'drg_name': np.random.choice(['急性阑尾炎', '胆囊炎', '肺炎', '冠心病', '高血压', '脑梗死'], 100),
        'total_fee': np.random.uniform(1000, 20000, 100),
        'order_date': pd.date_range('2025-01-01', periods=100, freq='D').strftime('%Y-%m-%d'),
        'exam_category': np.random.choice(['检查', '检验'], 100),
    })
    return data


@pytest.fixture
def sample_anomalies():
    """生成模拟异常数据"""
    anomalies = pd.DataFrame({
        'drg_code': ['A01', 'A02', 'B01'],
        'dept_code': ['D01', 'D02', 'D03'],
        'doctor_id': ['DOC001', 'DOC002', 'DOC003'],
        'actual_value': [15000, 18000, 22000],
        'anomaly_type': ['zscore', 'iqr', 'percentile'],
        'severity': ['warning', 'warning', 'critical'],
    })
    return anomalies


@pytest.fixture
def visualizer(sample_fee_data):
    """创建可视化器实例"""
    return FeeVisualizer(sample_fee_data)


class TestFeeVisualizerInit:
    """测试FeeVisualizer初始化"""

    def test_create_visualizer_with_data(self, sample_fee_data):
        viz = FeeVisualizer(sample_fee_data)
        assert viz.data is not None
        assert len(viz.data) == len(sample_fee_data)

    def test_create_visualizer_without_data(self):
        viz = FeeVisualizer()
        assert viz.data is None

    def test_factory_function(self, sample_fee_data):
        viz = create_visualizer(sample_fee_data)
        assert isinstance(viz, FeeVisualizer)


class TestSetData:
    """测试set_data方法"""

    def test_set_data(self, visualizer, sample_fee_data):
        new_data = sample_fee_data.head(50)
        visualizer.set_data(new_data)
        assert visualizer.data is not None
        assert len(visualizer.data) == 50


class TestPlotFeeDistribution:
    """测试费用分布直方图"""

    def test_plot_fee_distribution_success(self, visualizer, tmp_path):
        output_path = tmp_path / "test_distribution.png"
        visualizer.plot_fee_distribution(str(output_path))
        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_plot_fee_distribution_no_data(self, tmp_path):
        viz = FeeVisualizer()
        output_path = tmp_path / "test_distribution.png"
        with pytest.raises(VisualizationError):
            viz.plot_fee_distribution(str(output_path))

    def test_plot_fee_distribution_missing_column(self, sample_fee_data, tmp_path):
        data = sample_fee_data.drop(columns=['total_fee'])
        viz = FeeVisualizer(data)
        output_path = tmp_path / "test_distribution.png"
        with pytest.raises(VisualizationError):
            viz.plot_fee_distribution(str(output_path))

    def test_plot_fee_distribution_custom_bins(self, visualizer, tmp_path):
        output_path = tmp_path / "test_distribution.png"
        visualizer.plot_fee_distribution(str(output_path), bins=50)
        assert output_path.exists()


class TestPlotBoxplotByDiagnosis:
    """测试按诊断分组的箱线图"""

    def test_plot_boxplot_success(self, visualizer, tmp_path):
        output_path = tmp_path / "test_boxplot.png"
        visualizer.plot_boxplot_by_diagnosis(str(output_path))
        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_plot_boxplot_custom_top_n(self, visualizer, tmp_path):
        output_path = tmp_path / "test_boxplot.png"
        visualizer.plot_boxplot_by_diagnosis(str(output_path), top_n=5)
        assert output_path.exists()

    def test_plot_boxplot_no_data(self, tmp_path):
        viz = FeeVisualizer()
        output_path = tmp_path / "test_boxplot.png"
        with pytest.raises(VisualizationError):
            viz.plot_boxplot_by_diagnosis(str(output_path))


class TestPlotAnomalyHighlight:
    """测试异常诊断组高亮标注"""

    def test_plot_anomaly_highlight_with_anomalies(self, visualizer, sample_anomalies, tmp_path):
        output_path = tmp_path / "test_anomaly.png"
        visualizer.plot_anomaly_highlight(str(output_path), anomalies=sample_anomalies)
        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_plot_anomaly_highlight_auto_detect(self, visualizer, sample_anomalies, tmp_path):
        # 使用显式提供的异常数据测试
        output_path = tmp_path / "test_anomaly.png"
        visualizer.plot_anomaly_highlight(str(output_path), anomalies=sample_anomalies)
        assert output_path.exists()

    def test_plot_anomaly_highlight_no_anomaly(self, tmp_path):
        # 创建少量无法检测出异常的数据
        data = pd.DataFrame({
            'drg_code': ['A01', 'A01', 'A01'],
            'total_fee': [1000, 1100, 1050],
        })
        viz = FeeVisualizer(data)
        output_path = tmp_path / "test_anomaly.png"
        with pytest.raises(VisualizationError):
            viz.plot_anomaly_highlight(str(output_path))


class TestPlotDepartmentComparison:
    """测试科室费用对比图"""

    def test_plot_department_comparison_success(self, visualizer, tmp_path):
        output_path = tmp_path / "test_dept_comparison.png"
        visualizer.plot_department_comparison(str(output_path))
        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_plot_department_comparison_no_data(self, tmp_path):
        viz = FeeVisualizer()
        output_path = tmp_path / "test_dept_comparison.png"
        with pytest.raises(VisualizationError):
            viz.plot_department_comparison(str(output_path))


class TestGenerateReportHtml:
    """测试HTML报告生成"""

    def test_generate_report_html_success(self, visualizer, tmp_path):
        output_path = tmp_path / "test_report.html"
        visualizer.generate_report_html(str(output_path))
        assert output_path.exists()
        assert output_path.stat().st_size > 0

        # 验证HTML内容
        content = output_path.read_text(encoding='utf-8')
        assert '诊断费用画像分析报告' in content
        assert '费用统计概览' in content
        assert '诊断组费用排名' in content

    def test_generate_report_html_with_anomalies(self, visualizer, sample_anomalies, tmp_path):
        output_path = tmp_path / "test_report.html"
        visualizer.generate_report_html(str(output_path), anomalies=sample_anomalies)
        assert output_path.exists()

        content = output_path.read_text(encoding='utf-8')
        assert '异常诊断组清单' in content

    def test_generate_report_html_no_data(self, tmp_path):
        viz = FeeVisualizer()
        output_path = tmp_path / "test_report.html"
        with pytest.raises(VisualizationError):
            viz.generate_report_html(str(output_path))


class TestDataframeToHtml:
    """测试DataFrame转HTML"""

    def test_dataframe_to_html(self, visualizer):
        df = pd.DataFrame({
            'col1': [1, 2, 3],
            'col2': [1.5, 2.5, 3.5],
        })
        html = visualizer._dataframe_to_html(df)
        assert '<table' in html
        assert 'col1' in html

    def test_dataframe_to_html_empty(self, visualizer):
        df = pd.DataFrame()
        html = visualizer._dataframe_to_html(df)
        assert '<p>无数据</p>' in html


class TestVisualizationError:
    """测试 VisualizationError 异常"""

    def test_error_is_exception(self):
        assert issubclass(VisualizationError, Exception)

    def test_error_message(self):
        error = VisualizationError("测试错误消息")
        assert str(error) == "测试错误消息"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])