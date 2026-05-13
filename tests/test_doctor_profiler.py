"""
医生画像模块测试
"""

import pandas as pd
import pytest
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from doctor_profiler import (
    DoctorProfiler, DoctorProfile, DoctorComparisonResult, DoctorProfilerError
)


@pytest.fixture
def sample_data():
    """创建测试数据"""
    return pd.DataFrame({
        'patient_id': ['P1', 'P2', 'P3', 'P4', 'P5', 'P6'],
        'doctor_id': ['DOC001', 'DOC001', 'DOC002', 'DOC002', 'DOC003', 'DOC003'],
        'doctor_name': ['张医生', '张医生', '李医生', '李医生', '王医生', '王医生'],
        'dept_code': ['D01', 'D01', 'D01', 'D01', 'D02', 'D02'],
        'dept_name': ['消化内科', '消化内科', '消化内科', '消化内科', '呼吸内科', '呼吸内科'],
        'drg_code': ['A01', 'A01', 'A01', 'A02', 'A02', 'A02'],
        'drg_name': ['胃癌', '胃癌', '胃癌', '肺炎', '肺炎', '肺炎'],
        'drg_weight': [1.5, 1.5, 1.5, 1.0, 1.0, 1.0],
        'total_fee': [10000, 12000, 8000, 15000, 18000, 20000],
        'exam_fee': [2000, 2500, 1500, 3000, 4000, 4500],
        'lab_fee': [1500, 1800, 1200, 2000, 2500, 2800],
        'drug_fee': [5000, 6000, 4000, 8000, 9000, 10000],
        'material_fee': [1500, 1700, 1300, 2000, 2500, 2700],
    })


def test_build_doctor_profile(sample_data):
    """测试构建医生画像"""
    profiler = DoctorProfiler(sample_data)
    profiles = profiler.build_doctor_profile()

    assert len(profiles) == 3
    assert 'DOC001' in profiles
    assert 'DOC002' in profiles
    assert 'DOC003' in profiles

    # 验证 DOC001 画像
    doc1_profile = profiles['DOC001']
    assert doc1_profile.doctor_id == 'DOC001'
    assert doc1_profile.case_count == 2
    assert doc1_profile.total_fee == 22000  # 10000 + 12000
    assert doc1_profile.avg_fee == 11000


def test_compare_doctor_fees(sample_data):
    """测试医生费用对比"""
    profiler = DoctorProfiler(sample_data)
    result = profiler.compare_doctor_fees()

    assert len(result) > 0
    assert 'z_score' in result.columns
    assert 'avg_fee' in result.columns
    assert 'is_high_cost' in result.columns


def test_compare_doctor_fees_with_drg_filter(sample_data):
    """测试按诊断组筛选医生费用对比"""
    profiler = DoctorProfiler(sample_data)
    result = profiler.compare_doctor_fees(drg_code='A01')

    assert len(result) == 2  # 只有 DOC001 和 DOC002


def test_generate_doctor_comparison_table(sample_data):
    """测试生成医生对比表格"""
    profiler = DoctorProfiler(sample_data)
    table = profiler.generate_doctor_comparison_table(top_n=2)

    assert len(table) <= 2
    assert 'doctor_id' in table.columns
    assert 'avg_fee' in table.columns


def test_get_high_cost_doctors(sample_data):
    """测试获取高费用医生列表"""
    profiler = DoctorProfiler(sample_data)
    high_cost = profiler.get_high_cost_doctors(threshold=1.0)

    assert isinstance(high_cost, list)


def test_get_low_cost_doctors(sample_data):
    """测试获取低费用医生列表"""
    profiler = DoctorProfiler(sample_data)
    low_cost = profiler.get_low_cost_doctors(threshold=-1.0)

    assert isinstance(low_cost, list)


def test_analyze_doctor_by_drg(sample_data):
    """测试分析特定医生在各诊断组中的表现"""
    profiler = DoctorProfiler(sample_data)
    result = profiler.analyze_doctor_by_drg(doctor_id='DOC001')

    assert len(result) == 1
    assert result.iloc[0]['doctor_id'] == 'DOC001'


def test_doctor_profiler_error():
    """测试错误处理"""
    profiler = DoctorProfiler()

    with pytest.raises(DoctorProfilerError):
        profiler.build_doctor_profile()


def test_get_doctor_ranking(sample_data):
    """测试医生费用排名"""
    profiler = DoctorProfiler(sample_data)
    ranking = profiler.get_doctor_ranking(limit=10)

    assert len(ranking) <= 10
    if len(ranking) > 1:
        # 验证排名按 Z-score 降序
        assert ranking.iloc[0]['z_score'] >= ranking.iloc[1]['z_score']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])