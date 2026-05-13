"""
报告导出模块测试
"""

import pandas as pd
import pytest
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from exporter import ReportExporter, ReportExporterError


@pytest.fixture
def sample_anomaly_data():
    """创建测试用异常诊断组数据"""
    return pd.DataFrame({
        'drg_code': ['A01', 'A02', 'A03'],
        'drg_name': ['胃癌', '肺炎', '阑尾炎'],
        'case_count': [100, 150, 80],
        'avg_fee': [15000, 12000, 8000],
        'median_fee': [14000, 11000, 7500],
        'std_fee': [3000, 2500, 1500],
        'hospital_avg': [13000, 11000, 7500],
        'z_score': [1.5, 0.8, 0.3],
        'is_high_cost': [True, False, False],
        'is_low_cost': [False, False, False],
    })


@pytest.fixture
def sample_dept_data():
    """创建测试用科室数据"""
    return pd.DataFrame({
        'dept_code': ['D01', 'D02', 'D03'],
        'dept_name': ['消化内科', '呼吸内科', '心血管内科'],
        'case_count': [200, 180, 150],
        'avg_fee': [14000, 12000, 11000],
        'hospital_avg': [12000, 12000, 12000],
        'dept_vs_hospital': [1.17, 1.0, 0.92],
        'is_high_cost': [True, False, False],
        'is_low_cost': [False, False, True],
        'z_score': [1.8, 0.0, -1.2],
    })


@pytest.fixture
def sample_doctor_data():
    """创建测试用医生数据"""
    return pd.DataFrame({
        'doctor_id': ['DOC001', 'DOC002', 'DOC003'],
        'doctor_name': ['张医生', '李医生', '王医生'],
        'dept_code': ['D01', 'D01', 'D02'],
        'dept_name': ['消化内科', '消化内科', '呼吸内科'],
        'case_count': [50, 45, 40],
        'avg_fee': [16000, 11000, 10000],
        'hospital_avg': [12000, 12000, 12000],
        'dept_avg': [14000, 14000, 12000],
        'doctor_vs_hospital': [1.33, 0.92, 0.83],
        'doctor_vs_dept': [1.14, 0.79, 0.83],
        'is_high_cost': [True, False, False],
        'is_low_cost': [False, False, True],
        'z_score': [2.1, -0.5, -1.0],
    })


def test_export_anomaly_list(sample_anomaly_data, tmp_path):
    """测试导出异常诊断组清单"""
    exporter = ReportExporter(output_dir=str(tmp_path))
    filepath = exporter.export_anomaly_list(sample_anomaly_data)

    assert os.path.exists(filepath)
    assert filepath.endswith('.xlsx')


def test_export_dept_comparison(sample_dept_data, tmp_path):
    """测试导出科室对比表"""
    exporter = ReportExporter(output_dir=str(tmp_path))
    filepath = exporter.export_dept_comparison(sample_dept_data)

    assert os.path.exists(filepath)
    assert filepath.endswith('.xlsx')


def test_export_doctor_comparison(sample_doctor_data, tmp_path):
    """测试导出医生对比表"""
    exporter = ReportExporter(output_dir=str(tmp_path))
    filepath = exporter.export_doctor_comparison(sample_doctor_data)

    assert os.path.exists(filepath)
    assert filepath.endswith('.xlsx')


def test_export_summary_csv(sample_anomaly_data, tmp_path):
    """测试导出汇总CSV"""
    exporter = ReportExporter(output_dir=str(tmp_path))
    filepath = exporter.export_summary_csv(sample_anomaly_data)

    assert os.path.exists(filepath)
    assert filepath.endswith('.csv')

    # 验证CSV内容
    df = pd.read_csv(filepath)
    assert len(df) == 3


def test_export_full_report(sample_anomaly_data, sample_dept_data, sample_doctor_data, tmp_path):
    """测试导出完整报告"""
    exporter = ReportExporter(output_dir=str(tmp_path))
    result = exporter.export_full_report(
        anomaly_data=sample_anomaly_data,
        dept_data=sample_dept_data,
        doctor_data=sample_doctor_data
    )

    assert 'anomaly' in result
    assert 'dept' in result
    assert 'doctor' in result

    for path in result.values():
        assert os.path.exists(path)


def test_export_empty_data_raises_error(tmp_path):
    """测试导出空数据时抛出错误"""
    exporter = ReportExporter(output_dir=str(tmp_path))

    with pytest.raises(ReportExporterError):
        exporter.export_anomaly_list(pd.DataFrame())

    with pytest.raises(ReportExporterError):
        exporter.export_summary_csv(pd.DataFrame())


def test_export_custom_filename(sample_anomaly_data, tmp_path):
    """测试自定义文件名"""
    exporter = ReportExporter(output_dir=str(tmp_path))
    filepath = exporter.export_anomaly_list(sample_anomaly_data, filename="custom_name.xlsx")

    assert os.path.basename(filepath) == "custom_name.xlsx"


def test_export_comparison_matrix(sample_doctor_data, tmp_path):
    """测试导出对比矩阵"""
    exporter = ReportExporter(output_dir=str(tmp_path))
    filepath = exporter.export_comparison_matrix(
        sample_doctor_data,
        row_key='dept_code',
        col_key='is_high_cost',
        value_key='avg_fee'
    )

    assert os.path.exists(filepath)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])