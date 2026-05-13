"""
诊断分组引擎单元测试
"""

import pytest
import pandas as pd
import sys
import os

# 添加src目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from diagnosis_grouper import (
    DiagnosisGrouper,
    normalize_icd_code,
    extract_icd_chapter,
    get_drg_weight,
    ICDNormalizerError,
    DiagnosisGroupingError,
)


class TestNormalizeICDCode:
    """ICD编码归一化测试"""

    def test_drg_format(self):
        """测试DRG格式归一化"""
        assert normalize_icd_code('A01') == 'A01'
        assert normalize_icd_code('B02') == 'B02'
        assert normalize_icd_code('a01') == 'A01'  # 小写转大写

    def test_icd10_format(self):
        """测试ICD-10格式归一化"""
        assert normalize_icd_code('A01.1') == 'A01'
        assert normalize_icd_code('J18.9') == 'J18'
        assert normalize_icd_code('M54.5') == 'M54'

    def test_invalid_code(self):
        """测试无效编码"""
        with pytest.raises(ICDNormalizerError):
            normalize_icd_code('')
        with pytest.raises(ICDNormalizerError):
            normalize_icd_code(None)
        with pytest.raises(ICDNormalizerError):
            normalize_icd_code('INVALID')

    def test_edge_cases(self):
        """测试边界情况"""
        assert normalize_icd_code('  A01  ') == 'A01'  # 前后空白
        assert normalize_icd_code('C001') == 'C00'  # 长数字处理


class TestExtractICDChapter:
    """ICD章节提取测试"""

    def test_valid_chapters(self):
        """测试有效章节"""
        assert extract_icd_chapter('A01') == '某些传染病和寄生虫病'
        assert extract_icd_chapter('J18') == '呼吸系统疾病'
        assert extract_icd_chapter('I21') == '循环系统疾病'

    def test_invalid_code(self):
        """测试无效编码返回None"""
        assert extract_icd_chapter('INVALID') is None


class TestGetDRGWeight:
    """DRG权重获取测试"""

    def test_known_weights(self):
        """测试已知权重"""
        assert get_drg_weight('A01', 1.0) == 0.8
        assert get_drg_weight('A02', 1.0) == 1.0
        assert get_drg_weight('C01', 1.0) == 2.0

    def test_unknown_weight(self):
        """测试未知权重返回默认值"""
        assert get_drg_weight('X99', 1.5) == 1.5
        assert get_drg_weight('UNKNOWN', 2.0) == 2.0


class TestDiagnosisGrouper:
    """诊断分组器测试"""

    @pytest.fixture
    def sample_data(self):
        """创建示例数据"""
        return pd.DataFrame({
            'patient_id': ['P1', 'P2', 'P3', 'P4'],
            'order_id': ['O1', 'O2', 'O3', 'O4'],
            'dept_code': ['D01', 'D01', 'D02', 'D02'],
            'dept_name': ['消化内科', '消化内科', '呼吸内科', '呼吸内科'],
            'doctor_id': ['DOC1', 'DOC2', 'DOC3', 'DOC4'],
            'drg_code': ['A01', 'A01', 'B02', 'C01'],
            'drg_name': ['糖尿病', '糖尿病', '高血压', '脑出血'],
            'drg_weight': [1.1, 1.1, 0.9, 2.0],
            'order_date': ['2025-01-01', '2025-01-02', '2025-01-03', '2025-01-04'],
            'exam_category': ['检验', '检查', '检验', '检查'],
            'item_name': ['血糖', 'CT', '血常规', 'MRI'],
            'item_price': [10.0, 200.0, 20.0, 500.0],
            'total_fee': [100.0, 300.0, 150.0, 800.0],
        })

    def test_initialization(self):
        """测试初始化"""
        grouper = DiagnosisGrouper()
        assert grouper.data is None
        assert grouper._grouped_data is None

    def test_set_data(self, sample_data):
        """测试设置数据"""
        grouper = DiagnosisGrouper()
        grouper.set_data(sample_data)
        assert grouper.data is not None
        assert len(grouper.data) == 4

    def test_group_by_diagnosis(self, sample_data):
        """测试按诊断分组"""
        grouper = DiagnosisGrouper(sample_data)
        result = grouper.group_by_diagnosis()

        assert 'normalized_code' in result.columns
        assert len(result) == 4
        assert result['normalized_code'].iloc[0] == 'A01'

    def test_get_diagnosis_summary(self, sample_data):
        """测试诊断汇总统计"""
        grouper = DiagnosisGrouper(sample_data)
        grouper.group_by_diagnosis()
        summary = grouper.get_diagnosis_summary()

        assert 'patient_count' in summary.columns
        assert 'total_fee' in summary.columns
        assert len(summary) == 3  # 3种不同诊断

    def test_get_top_diagnoses(self, sample_data):
        """测试获取Top诊断"""
        grouper = DiagnosisGrouper(sample_data)
        grouper.group_by_diagnosis()
        top = grouper.get_top_diagnoses(n=2, by='total_fee')

        assert len(top) <= 2
        assert top['total_fee'].iloc[0] >= top['total_fee'].iloc[-1] if len(top) > 1 else True

    def test_filter_by_diagnosis_group(self, sample_data):
        """测试按诊断编码筛选"""
        grouper = DiagnosisGrouper(sample_data)
        grouper.group_by_diagnosis()
        filtered = grouper.filter_by_diagnosis_group(['A01', 'B02'])

        assert len(filtered) == 3
        assert set(filtered['normalized_code'].unique()) == {'A01', 'B02'}

    def test_get_department_diagnosis_matrix(self, sample_data):
        """测试科室-诊断矩阵"""
        grouper = DiagnosisGrouper(sample_data)
        grouper.group_by_diagnosis()
        matrix = grouper.get_department_diagnosis_matrix()

        assert 'D01' in matrix.index
        assert 'D02' in matrix.index
        assert 'A01' in matrix.columns

    def test_merge_with_reference_weight(self, sample_data):
        """测试合并参考权重"""
        grouper = DiagnosisGrouper(sample_data)
        result = grouper.group_by_diagnosis()
        merged = grouper.merge_with_reference_weight()

        assert 'reference_weight' in merged.columns
        assert merged['reference_weight'].notna().all()

    def test_no_data_error(self):
        """测试无数据错误"""
        grouper = DiagnosisGrouper()

        with pytest.raises(DiagnosisGroupingError):
            grouper.group_by_diagnosis()

        with pytest.raises(DiagnosisGroupingError):
            grouper.get_diagnosis_summary()

    def test_missing_column_error(self):
        """测试缺少列错误"""
        df = pd.DataFrame({'patient_id': ['P1'], 'order_id': ['O1']})
        grouper = DiagnosisGrouper(df)

        with pytest.raises(DiagnosisGroupingError):
            grouper.group_by_diagnosis()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])