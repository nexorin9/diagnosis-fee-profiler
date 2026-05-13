"""
数据加载器模块单元测试
"""

import pytest
import pandas as pd
import os
import sys

# 添加 src 目录到 path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import (
    MedicalOrderLoader,
    DiagnosisLoader,
    FeeSummaryLoader,
    DataSchemaError,
    DataLoadError,
    create_loader,
    load_all_data
)


class TestMedicalOrderLoader:
    """医嘱数据加载器测试"""

    @pytest.fixture
    def sample_orders_df(self):
        """创建测试用医嘱数据"""
        return pd.DataFrame({
            "patient_id": ["P00001", "P00002", "P00003"],
            "order_id": ["O000001", "O000002", "O000003"],
            "dept_code": ["D01", "D02", "D03"],
            "dept_name": ["消化内科", "呼吸内科", "心血管内科"],
            "doctor_id": ["DOC001", "DOC002", "DOC003"],
            "drg_code": ["A01", "A02", "A03"],
            "drg_name": ["急性阑尾炎", "胆囊炎", "肺炎"],
            "drg_weight": [0.8, 1.2, 1.0],
            "order_date": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "exam_category": ["检查", "检验", "检查"],
            "item_name": ["CT胸部", "血常规", "X线胸片"],
            "item_price": [350.0, 25.0, 80.0],
            "total_fee": [5000.0, 6000.0, 4500.0],
        })

    @pytest.fixture
    def temp_orders_file(self, sample_orders_df, tmp_path):
        """创建临时医嘱数据文件"""
        file_path = tmp_path / "test_orders.csv"
        sample_orders_df.to_csv(file_path, index=False, encoding="utf-8-sig")
        return str(file_path)

    def test_load_success(self, temp_orders_file):
        """测试成功加载数据"""
        loader = MedicalOrderLoader(temp_orders_file)
        df = loader.load()
        assert len(df) == 3
        assert "patient_id" in df.columns

    def test_load_file_not_found(self):
        """测试文件不存在"""
        loader = MedicalOrderLoader("/nonexistent/path.csv")
        with pytest.raises(DataLoadError, match="文件不存在"):
            loader.load()

    def test_validate_missing_columns(self, tmp_path):
        """测试缺少必需列"""
        # 创建缺少必需列的数据
        df = pd.DataFrame({
            "patient_id": ["P00001"],
            "order_id": ["O000001"],
            # 缺少其他必需列
        })
        file_path = tmp_path / "invalid_orders.csv"
        df.to_csv(file_path, index=False)

        loader = MedicalOrderLoader(str(file_path))
        with pytest.raises(DataSchemaError, match="缺少必需列"):
            loader.load()

    def test_validate_negative_fee(self, tmp_path):
        """测试负数费用检测"""
        df = pd.DataFrame({
            "patient_id": ["P00001"],
            "order_id": ["O000001"],
            "dept_code": ["D01"],
            "dept_name": ["消化内科"],
            "doctor_id": ["DOC001"],
            "drg_code": ["A01"],
            "drg_name": ["急性阑尾炎"],
            "drg_weight": [0.8],
            "order_date": ["2025-01-01"],
            "exam_category": ["检查"],
            "item_name": ["CT胸部"],
            "item_price": [350.0],
            "total_fee": [-100.0],  # 负数费用
        })
        file_path = tmp_path / "negative_fee.csv"
        df.to_csv(file_path, index=False)

        loader = MedicalOrderLoader(str(file_path))
        with pytest.raises(DataSchemaError, match="负数费用"):
            loader.load()

    def test_filter_by_dept(self, temp_orders_file):
        """测试按科室筛选"""
        loader = MedicalOrderLoader(temp_orders_file)
        loader.load()
        result = loader.filter_by_dept("D01")
        assert len(result) == 1
        assert result.iloc[0]["dept_code"] == "D01"

    def test_filter_by_drg(self, temp_orders_file):
        """测试按诊断组筛选"""
        loader = MedicalOrderLoader(temp_orders_file)
        loader.load()
        result = loader.filter_by_drg("A01")
        assert len(result) == 1
        assert result.iloc[0]["drg_code"] == "A01"

    def test_filter_by_date_range(self, temp_orders_file):
        """测试按日期范围筛选"""
        loader = MedicalOrderLoader(temp_orders_file)
        loader.load()
        result = loader.filter_by_date_range("2025-01-01", "2025-01-02")
        assert len(result) == 2


class TestDiagnosisLoader:
    """诊断数据加载器测试"""

    @pytest.fixture
    def sample_diagnosis_df(self):
        """创建测试用诊断数据"""
        return pd.DataFrame({
            "patient_id": ["P00001", "P00002"],
            "visit_id": ["V000001", "V000002"],
            "dept_code": ["D01", "D02"],
            "dept_name": ["消化内科", "呼吸内科"],
            "drg_code": ["A01", "A02"],
            "drg_name": ["急性阑尾炎", "胆囊炎"],
            "drg_weight": [0.8, 1.2],
            "admit_date": ["2025-01-01", "2025-01-02"],
            "discharge_date": ["2025-01-05", "2025-01-08"],
            "main_diagnosis": ["急性阑尾炎", "胆囊炎"],
            "secondary_diagnoses": ["", "肺炎"],
            "discharge_status": ["治愈", "好转"],
            "total_fee": [5000.0, 8000.0],
        })

    @pytest.fixture
    def temp_diagnosis_file(self, sample_diagnosis_df, tmp_path):
        """创建临时诊断数据文件"""
        file_path = tmp_path / "test_diagnosis.csv"
        sample_diagnosis_df.to_csv(file_path, index=False, encoding="utf-8-sig")
        return str(file_path)

    def test_load_success(self, temp_diagnosis_file):
        """测试成功加载诊断数据"""
        loader = DiagnosisLoader(temp_diagnosis_file)
        df = loader.load()
        assert len(df) == 2
        assert "drg_code" in df.columns

    def test_validate_discharge_date_before_admit(self, tmp_path):
        """测试出院日期早于入院日期"""
        df = pd.DataFrame({
            "patient_id": ["P00001"],
            "visit_id": ["V000001"],
            "dept_code": ["D01"],
            "dept_name": ["消化内科"],
            "drg_code": ["A01"],
            "drg_name": ["急性阑尾炎"],
            "drg_weight": [0.8],
            "admit_date": ["2025-01-10"],
            "discharge_date": ["2025-01-05"],  # 出院日期早于入院日期
            "main_diagnosis": ["急性阑尾炎"],
            "total_fee": [5000.0],
        })
        file_path = tmp_path / "invalid_date.csv"
        df.to_csv(file_path, index=False)

        loader = DiagnosisLoader(str(file_path))
        with pytest.raises(DataSchemaError, match="出院日期早于入院日期"):
            loader.load()

    def test_get_department_list(self, temp_diagnosis_file):
        """测试获取科室列表"""
        loader = DiagnosisLoader(temp_diagnosis_file)
        loader.load()
        depts = loader.get_department_list()
        assert "D01" in depts
        assert "D02" in depts

    def test_get_drg_list(self, temp_diagnosis_file):
        """测试获取诊断组列表"""
        loader = DiagnosisLoader(temp_diagnosis_file)
        loader.load()
        drgs = loader.get_drg_list()
        assert "A01" in drgs
        assert "A02" in drgs


class TestFeeSummaryLoader:
    """费用汇总数据加载器测试"""

    @pytest.fixture
    def sample_fee_df(self):
        """创建测试用费用汇总数据"""
        return pd.DataFrame({
            "patient_id": ["P00001", "P00002"],
            "visit_id": ["V000001", "V000002"],
            "dept_code": ["D01", "D02"],
            "dept_name": ["消化内科", "呼吸内科"],
            "drg_code": ["A01", "A02"],
            "drg_name": ["急性阑尾炎", "胆囊炎"],
            "drg_weight": [0.8, 1.2],
            "admit_date": ["2025-01-01", "2025-01-02"],
            "discharge_date": ["2025-01-05", "2025-01-08"],
            "length_of_stay": [4, 6],
            "exam_fee": [500.0, 600.0],
            "lab_fee": [300.0, 400.0],
            "drug_fee": [1000.0, 1500.0],
            "material_fee": [200.0, 300.0],
            "other_fee": [100.0, 150.0],
            "total_fee": [2100.0, 2950.0],
            "cmi_adjusted_fee": [2625.0, 2458.33],
        })

    @pytest.fixture
    def temp_fee_file(self, sample_fee_df, tmp_path):
        """创建临时费用汇总数据文件"""
        file_path = tmp_path / "test_fee.csv"
        sample_fee_df.to_csv(file_path, index=False, encoding="utf-8-sig")
        return str(file_path)

    def test_load_success(self, temp_fee_file):
        """测试成功加载费用汇总数据"""
        loader = FeeSummaryLoader(temp_fee_file)
        df = loader.load()
        assert len(df) == 2
        assert "cmi_adjusted_fee" in df.columns

    def test_validate_negative_sub_fee(self, tmp_path):
        """测试各费用项负数检测"""
        df = pd.DataFrame({
            "patient_id": ["P00001"],
            "visit_id": ["V000001"],
            "dept_code": ["D01"],
            "dept_name": ["消化内科"],
            "drg_code": ["A01"],
            "drg_name": ["急性阑尾炎"],
            "drg_weight": [0.8],
            "admit_date": ["2025-01-01"],
            "discharge_date": ["2025-01-05"],
            "length_of_stay": [4],
            "exam_fee": [-500.0],  # 负数
            "lab_fee": [300.0],
            "drug_fee": [1000.0],
            "material_fee": [200.0],
            "other_fee": [100.0],
            "total_fee": [2100.0],
            "cmi_adjusted_fee": [2625.0],
        })
        file_path = tmp_path / "negative_sub_fee.csv"
        df.to_csv(file_path, index=False)

        loader = FeeSummaryLoader(str(file_path))
        with pytest.raises(DataSchemaError, match="存在负数"):
            loader.load()


class TestFactoryFunctions:
    """工厂函数测试"""

    def test_create_loader_order(self, tmp_path):
        """测试创建医嘱加载器"""
        df = pd.DataFrame({
            "patient_id": ["P00001"],
            "order_id": ["O000001"],
            "dept_code": ["D01"],
            "dept_name": ["消化内科"],
            "doctor_id": ["DOC001"],
            "drg_code": ["A01"],
            "drg_name": ["急性阑尾炎"],
            "drg_weight": [0.8],
            "order_date": ["2025-01-01"],
            "exam_category": ["检查"],
            "item_name": ["CT胸部"],
            "item_price": [350.0],
            "total_fee": [5000.0],
        })
        file_path = tmp_path / "orders.csv"
        df.to_csv(file_path, index=False)

        loader = create_loader(str(file_path), "order")
        assert isinstance(loader, MedicalOrderLoader)

    def test_create_loader_invalid_type(self):
        """测试无效加载器类型"""
        with pytest.raises(ValueError, match="不支持的加载器类型"):
            create_loader("/some/path.csv", "invalid_type")

    def test_load_all_data(self, tmp_path):
        """测试批量加载数据"""
        # 创建医嘱数据
        orders_df = pd.DataFrame({
            "patient_id": ["P00001"],
            "order_id": ["O000001"],
            "dept_code": ["D01"],
            "dept_name": ["消化内科"],
            "doctor_id": ["DOC001"],
            "drg_code": ["A01"],
            "drg_name": ["急性阑尾炎"],
            "drg_weight": [0.8],
            "order_date": ["2025-01-01"],
            "exam_category": ["检查"],
            "item_name": ["CT胸部"],
            "item_price": [350.0],
            "total_fee": [5000.0],
        })
        orders_path = tmp_path / "orders.csv"
        orders_df.to_csv(orders_path, index=False)

        # 创建诊断数据
        diag_df = pd.DataFrame({
            "patient_id": ["P00001"],
            "visit_id": ["V000001"],
            "dept_code": ["D01"],
            "dept_name": ["消化内科"],
            "drg_code": ["A01"],
            "drg_name": ["急性阑尾炎"],
            "drg_weight": [0.8],
            "admit_date": ["2025-01-01"],
            "discharge_date": ["2025-01-05"],
            "main_diagnosis": ["急性阑尾炎"],
            "total_fee": [5000.0],
        })
        diag_path = tmp_path / "diagnosis.csv"
        diag_df.to_csv(diag_path, index=False)

        result = load_all_data(str(orders_path), str(diag_path))
        assert "orders" in result
        assert "diagnosis" in result
        assert len(result["orders"]) == 1
        assert len(result["diagnosis"]) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])