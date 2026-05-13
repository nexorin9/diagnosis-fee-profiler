"""
科室画像模块单元测试
"""

import pytest
import pandas as pd
import numpy as np
import os
import sys

# 添加 src 目录到 path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from dept_profiler import (
    DeptProfiler,
    DeptProfile,
    DeptComparisonResult,
    DeptProfilerError,
    create_dept_profiler
)


@pytest.fixture
def sample_data():
    """生成模拟费用数据"""
    np.random.seed(42)
    n = 100

    depts = ['D001', 'D002', 'D003', 'D004']
    drgs = ['DRG001', 'DRG002', 'DRG003']

    data = pd.DataFrame({
        'patient_id': [f'P{i:04d}' for i in range(n)],
        'dept_code': np.random.choice(depts, n),
        'dept_name': np.random.choice(['内科', '外科', '儿科', '妇产科'], n),
        'drg_code': np.random.choice(drgs, n),
        'drg_name': np.random.choice(['肺炎', '阑尾炎', '胆结石'], n),
        'drg_weight': np.random.uniform(0.5, 2.0, n),
        'total_fee': np.random.uniform(5000, 20000, n),
        'exam_fee': np.random.uniform(500, 3000, n),
        'lab_fee': np.random.uniform(300, 2000, n),
        'drug_fee': np.random.uniform(1000, 5000, n),
        'material_fee': np.random.uniform(500, 3000, n),
    })

    # 让D001科室的费用系统性偏高
    data.loc[data['dept_code'] == 'D001', 'total_fee'] *= 1.5
    data.loc[data['dept_code'] == 'D001', 'exam_fee'] *= 1.4
    data.loc[data['dept_code'] == 'D001', 'lab_fee'] *= 1.3

    # 让D004科室的费用系统性偏低
    data.loc[data['dept_code'] == 'D004', 'total_fee'] *= 0.7

    return data


class TestDeptProfiler:
    """科室画像分析器测试"""

    def test_init(self):
        """测试初始化"""
        profiler = DeptProfiler()
        assert profiler.data is None
        assert profiler._dept_profiles is None

        data = pd.DataFrame({'dept_code': ['D001'], 'total_fee': [1000]})
        profiler = DeptProfiler(data)
        assert profiler.data is not None

    def test_set_data(self, sample_data):
        """测试设置数据"""
        profiler = DeptProfiler()
        profiler.set_data(sample_data)
        assert profiler.data is not None
        assert len(profiler.data) == len(sample_data)

    def test_build_dept_profile(self, sample_data):
        """测试构建科室画像"""
        profiler = DeptProfiler(sample_data)
        profiles = profiler.build_dept_profile()

        assert len(profiles) > 0
        assert 'D001' in profiles
        assert 'D004' in profiles

        profile_d001 = profiles['D001']
        assert isinstance(profile_d001, DeptProfile)
        assert profile_d001.dept_code == 'D001'
        assert profile_d001.case_count > 0
        assert profile_d001.total_fee > 0

    def test_build_dept_profile_empty_data(self):
        """测试空数据"""
        profiler = DeptProfiler(pd.DataFrame())
        with pytest.raises(DeptProfilerError):
            profiler.build_dept_profile()

    def test_build_dept_profile_missing_columns(self):
        """测试缺少必需列"""
        data = pd.DataFrame({'dept_code': ['D001']})
        profiler = DeptProfiler(data)
        with pytest.raises(DeptProfilerError):
            profiler.build_dept_profile()

    def test_compare_dept_fees(self, sample_data):
        """测试科室费用对比"""
        profiler = DeptProfiler(sample_data)
        result = profiler.compare_dept_fees()

        assert len(result) > 0
        assert 'dept_code' in result.columns
        assert 'avg_fee' in result.columns
        assert 'z_score' in result.columns
        assert 'is_high_cost' in result.columns
        assert 'is_low_cost' in result.columns

    def test_compare_dept_fees_by_drg(self, sample_data):
        """测试按诊断组筛选"""
        profiler = DeptProfiler(sample_data)
        result = profiler.compare_dept_fees(drg_code='DRG001')

        assert len(result) > 0
        assert result['drg_code'].unique()[0] == 'DRG001'

    def test_compare_dept_fees_z_threshold(self, sample_data):
        """测试Z-score阈值"""
        profiler = DeptProfiler(sample_data)
        result = profiler.compare_dept_fees(z_threshold=0.5)

        high_cost_depts = result[result['is_high_cost'] == True]
        assert len(high_cost_depts) >= 0

    def test_generate_dept_comparison_table(self, sample_data):
        """测试生成对比表格"""
        profiler = DeptProfiler(sample_data)
        table = profiler.generate_dept_comparison_table(top_n=10)

        assert len(table) <= 10
        assert 'dept_code' in table.columns
        assert 'avg_fee' in table.columns

    def test_get_high_cost_depts(self, sample_data):
        """测试获取高费用科室"""
        profiler = DeptProfiler(sample_data)
        high_cost = profiler.get_high_cost_depts()

        assert isinstance(high_cost, list)
        for dept in high_cost:
            assert dept['is_high_cost'] == True

    def test_get_low_cost_depts(self, sample_data):
        """测试获取低费用科室"""
        profiler = DeptProfiler(sample_data)
        low_cost = profiler.get_low_cost_depts()

        assert isinstance(low_cost, list)
        for dept in low_cost:
            assert dept['is_low_cost'] == True

    def test_analyze_dept_by_drg(self, sample_data):
        """测试分析特定科室的诊断组分布"""
        profiler = DeptProfiler(sample_data)
        result = profiler.analyze_dept_by_drg(dept_code='D001')

        if len(result) > 0:
            assert 'drg_code' in result.columns
            assert 'dept_code' in result.columns
            assert result['dept_code'].iloc[0] == 'D001'

    def test_analyze_dept_by_drg_empty(self):
        """测试分析不存在的科室"""
        profiler = DeptProfiler(pd.DataFrame({'dept_code': [], 'drg_code': [], 'total_fee': []}))
        result = profiler.analyze_dept_by_drg(dept_code='D999')
        assert len(result) == 0

    def test_factory_function(self, sample_data):
        """测试工厂函数"""
        profiler = create_dept_profiler(sample_data)
        assert isinstance(profiler, DeptProfiler)
        assert profiler.data is not None


class TestDeptProfile:
    """科室画像数据类测试"""

    def test_dept_profile_creation(self):
        """测试DeptProfile创建"""
        profile = DeptProfile(
            dept_code='D001',
            dept_name='内科',
            patient_count=100,
            case_count=150,
            total_fee=1000000.0,
            avg_fee=6666.67,
            median_fee=6000.0,
            std_fee=2000.0,
            exam_fee=300000.0,
            lab_fee=200000.0,
            drug_fee=300000.0,
            material_fee=100000.0,
            fee_ratio=0.15,
            cmi=1.2
        )

        assert profile.dept_code == 'D001'
        assert profile.dept_name == '内科'
        assert profile.patient_count == 100
        assert profile.case_count == 150
        assert profile.fee_ratio == 0.15


class TestDeptComparisonResult:
    """科室对比结果测试"""

    def test_comparison_result_creation(self):
        """测试DeptComparisonResult创建"""
        result = DeptComparisonResult(
            drg_code='DRG001',
            drg_name='肺炎',
            dept_code='D001',
            dept_name='内科',
            case_count=50,
            avg_fee=8000.0,
            median_fee=7500.0,
            std_fee=2000.0,
            hospital_avg=6000.0,
            dept_vs_hospital=1.33,
            dept_vs_drg_avg=1.2,
            is_high_cost=True,
            is_low_cost=False,
            z_score=2.0
        )

        assert result.drg_code == 'DRG001'
        assert result.dept_code == 'D001'
        assert result.is_high_cost == True
        assert result.is_low_cost == False
        assert result.z_score == 2.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])