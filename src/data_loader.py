"""
数据加载器模块 - 从CSV/Excel读取医嘱和诊断数据，支持数据验证
"""

import pandas as pd
import os
from typing import Optional, Dict, List

# 尝试相对导入日志模块，失败时提供空实现
try:
    from .logging_config import get_logger
except ImportError:
    # 当作为独立模块导入时，使用空logger
    import logging

    def get_logger(name: str = "data_loader"):
        return logging.getLogger(name)


class DataSchemaError(Exception):
    """数据 schema 验证错误"""

    pass


class DataLoadError(Exception):
    """数据加载错误"""

    pass


class MedicalOrderLoader:
    """医嘱数据加载器"""

    REQUIRED_COLUMNS = [
        "patient_id",
        "order_id",
        "dept_code",
        "dept_name",
        "doctor_id",
        "drg_code",
        "drg_name",
        "drg_weight",
        "order_date",
        "exam_category",
        "item_name",
        "item_price",
        "total_fee",
    ]

    NUMERIC_COLUMNS = ["drg_weight", "item_price", "total_fee"]

    def __init__(self, file_path: Optional[str] = None):
        """
        初始化加载器

        Args:
            file_path: 医嘱数据文件路径（CSV或Excel）
        """
        self.file_path = file_path
        self.data: Optional[pd.DataFrame] = None

    def load(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        加载医嘱数据

        Args:
            file_path: 可选的覆盖文件路径

        Returns:
            医嘱数据 DataFrame

        Raises:
            DataLoadError: 文件加载失败
            DataSchemaError: 数据 schema 验证失败
        """
        logger = get_logger()
        path = file_path or self.file_path
        if not path:
            raise DataLoadError("未提供文件路径")

        if not os.path.exists(path):
            logger.error(f"文件不存在: {path}")
            raise DataLoadError(f"文件不存在: {path}")

        try:
            if path.endswith(".xlsx") or path.endswith(".xls"):
                df = pd.read_excel(path)
            else:
                df = pd.read_csv(path)
        except Exception as e:
            logger.error(f"读取文件失败: {path}, 错误: {e}")
            raise DataLoadError(f"读取文件失败: {e}")

        self.data = df
        self.validate_data_schema()
        return df

    def validate_data_schema(self, df: Optional[pd.DataFrame] = None) -> bool:
        """
        验证数据 schema

        Args:
            df: 要验证的 DataFrame，默认使用已加载的数据

        Returns:
            验证通过返回 True

        Raises:
            DataSchemaError: 验证失败
        """
        data = df or self.data
        if data is None:
            raise DataSchemaError("没有可验证的数据")

        # 检查必需列
        missing_cols = set(self.REQUIRED_COLUMNS) - set(data.columns)
        if missing_cols:
            raise DataSchemaError(f"缺少必需列: {missing_cols}")

        # 检查数值列
        for col in self.NUMERIC_COLUMNS:
            if col in data.columns:
                if not pd.api.types.is_numeric_dtype(data[col]):
                    raise DataSchemaError(f"列 {col} 必须为数值类型")

        # 检查费用是否为负
        if "total_fee" in data.columns:
            if (data["total_fee"] < 0).any():
                raise DataSchemaError("存在负数费用")

        return True

    def get_data(self) -> pd.DataFrame:
        """获取已加载的数据"""
        if self.data is None:
            raise DataLoadError("数据尚未加载，请先调用 load() 方法")
        return self.data

    def filter_by_dept(self, dept_code: str) -> pd.DataFrame:
        """按科室筛选"""
        if self.data is None:
            raise DataLoadError("数据尚未加载")
        return self.data[self.data["dept_code"] == dept_code]

    def filter_by_drg(self, drg_code: str) -> pd.DataFrame:
        """按诊断组筛选"""
        if self.data is None:
            raise DataLoadError("数据尚未加载")
        return self.data[self.data["drg_code"] == drg_code]

    def filter_by_date_range(self, start_date: str, end_date: str) -> pd.DataFrame:
        """按日期范围筛选"""
        if self.data is None:
            raise DataLoadError("数据尚未加载")
        mask = (self.data["order_date"] >= start_date) & (self.data["order_date"] <= end_date)
        return self.data[mask]

    def anonymize(self, patient_id_col: str = "patient_id", doctor_id_col: str = "doctor_id",
                  anonymizer=None) -> pd.DataFrame:
        """
        对患者ID和医生ID进行脱敏处理

        Args:
            patient_id_col: 患者ID列名，默认 patient_id
            doctor_id_col: 医生ID列名，默认 doctor_id
            anonymizer: 可选的 Anonymizer 实例，默认创建新实例

        Returns:
            脱敏后的数据副本
        """
        if self.data is None:
            raise DataLoadError("数据尚未加载")

        if anonymizer is None:
            from .anonymizer import Anonymizer
            anonymizer = Anonymizer()

        result = self.data.copy()

        if patient_id_col in result.columns:
            result[patient_id_col] = result[patient_id_col].apply(
                lambda x: anonymizer.anonymize_patient_id(str(x))
            )

        if doctor_id_col in result.columns:
            result[doctor_id_col] = result[doctor_id_col].apply(
                lambda x: anonymizer.anonymize_doctor_id(str(x))
            )

        return result


class DiagnosisLoader:
    """诊断数据加载器"""

    REQUIRED_COLUMNS = [
        "patient_id",
        "visit_id",
        "dept_code",
        "dept_name",
        "drg_code",
        "drg_name",
        "drg_weight",
        "admit_date",
        "discharge_date",
        "main_diagnosis",
        "total_fee",
    ]

    NUMERIC_COLUMNS = ["drg_weight", "total_fee"]

    def __init__(self, file_path: Optional[str] = None):
        """
        初始化加载器

        Args:
            file_path: 诊断数据文件路径（CSV或Excel）
        """
        self.file_path = file_path
        self.data: Optional[pd.DataFrame] = None

    def load(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        加载诊断数据

        Args:
            file_path: 可选的覆盖文件路径

        Returns:
            诊断数据 DataFrame

        Raises:
            DataLoadError: 文件加载失败
            DataSchemaError: 数据 schema 验证失败
        """
        path = file_path or self.file_path
        if not path:
            raise DataLoadError("未提供文件路径")

        if not os.path.exists(path):
            raise DataLoadError(f"文件不存在: {path}")

        try:
            if path.endswith(".xlsx") or path.endswith(".xls"):
                df = pd.read_excel(path)
            else:
                df = pd.read_csv(path)
        except Exception as e:
            raise DataLoadError(f"读取文件失败: {e}")

        self.data = df
        self.validate_data_schema()
        return df

    def validate_data_schema(self, df: Optional[pd.DataFrame] = None) -> bool:
        """
        验证数据 schema

        Args:
            df: 要验证的 DataFrame，默认使用已加载的数据

        Returns:
            验证通过返回 True

        Raises:
            DataSchemaError: 验证失败
        """
        data = df or self.data
        if data is None:
            raise DataSchemaError("没有可验证的数据")

        # 检查必需列
        missing_cols = set(self.REQUIRED_COLUMNS) - set(data.columns)
        if missing_cols:
            raise DataSchemaError(f"缺少必需列: {missing_cols}")

        # 检查数值列
        for col in self.NUMERIC_COLUMNS:
            if col in data.columns:
                if not pd.api.types.is_numeric_dtype(data[col]):
                    raise DataSchemaError(f"列 {col} 必须为数值类型")

        # 检查费用是否为负
        if "total_fee" in data.columns:
            if (data["total_fee"] < 0).any():
                raise DataSchemaError("存在负数费用")

        # 检查出院日期是否在入院日期之后
        if "admit_date" in data.columns and "discharge_date" in data.columns:
            admit = pd.to_datetime(data["admit_date"], errors="coerce")
            discharge = pd.to_datetime(data["discharge_date"], errors="coerce")
            if (discharge < admit).any():
                raise DataSchemaError("存在出院日期早于入院日期的记录")

        return True

    def get_data(self) -> pd.DataFrame:
        """获取已加载的数据"""
        if self.data is None:
            raise DataLoadError("数据尚未加载，请先调用 load() 方法")
        return self.data

    def filter_by_dept(self, dept_code: str) -> pd.DataFrame:
        """按科室筛选"""
        if self.data is None:
            raise DataLoadError("数据尚未加载")
        return self.data[self.data["dept_code"] == dept_code]

    def filter_by_drg(self, drg_code: str) -> pd.DataFrame:
        """按诊断组筛选"""
        if self.data is None:
            raise DataLoadError("数据尚未加载")
        return self.data[self.data["drg_code"] == drg_code]

    def get_department_list(self) -> List[str]:
        """获取所有科室代码列表"""
        if self.data is None:
            raise DataLoadError("数据尚未加载")
        return self.data["dept_code"].unique().tolist()

    def get_drg_list(self) -> List[str]:
        """获取所有诊断组代码列表"""
        if self.data is None:
            raise DataLoadError("数据尚未加载")
        return self.data["drg_code"].unique().tolist()


class FeeSummaryLoader:
    """费用汇总数据加载器"""

    REQUIRED_COLUMNS = [
        "patient_id",
        "visit_id",
        "dept_code",
        "dept_name",
        "drg_code",
        "drg_name",
        "drg_weight",
        "admit_date",
        "discharge_date",
        "length_of_stay",
        "exam_fee",
        "lab_fee",
        "drug_fee",
        "material_fee",
        "other_fee",
        "total_fee",
        "cmi_adjusted_fee",
    ]

    NUMERIC_COLUMNS = [
        "drg_weight",
        "length_of_stay",
        "exam_fee",
        "lab_fee",
        "drug_fee",
        "material_fee",
        "other_fee",
        "total_fee",
        "cmi_adjusted_fee",
    ]

    def __init__(self, file_path: Optional[str] = None):
        """
        初始化加载器

        Args:
            file_path: 费用汇总数据文件路径（CSV或Excel）
        """
        self.file_path = file_path
        self.data: Optional[pd.DataFrame] = None

    def load(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """
        加载费用汇总数据

        Args:
            file_path: 可选的覆盖文件路径

        Returns:
            费用汇总 DataFrame

        Raises:
            DataLoadError: 文件加载失败
            DataSchemaError: 数据 schema 验证失败
        """
        path = file_path or self.file_path
        if not path:
            raise DataLoadError("未提供文件路径")

        if not os.path.exists(path):
            raise DataLoadError(f"文件不存在: {path}")

        try:
            if path.endswith(".xlsx") or path.endswith(".xls"):
                df = pd.read_excel(path)
            else:
                df = pd.read_csv(path)
        except Exception as e:
            raise DataLoadError(f"读取文件失败: {e}")

        self.data = df
        self.validate_data_schema()
        return df

    def validate_data_schema(self, df: Optional[pd.DataFrame] = None) -> bool:
        """
        验证数据 schema

        Args:
            df: 要验证的 DataFrame，默认使用已加载的数据

        Returns:
            验证通过返回 True

        Raises:
            DataSchemaError: 验证失败
        """
        data = df or self.data
        if data is None:
            raise DataSchemaError("没有可验证的数据")

        # 检查必需列
        missing_cols = set(self.REQUIRED_COLUMNS) - set(data.columns)
        if missing_cols:
            raise DataSchemaError(f"缺少必需列: {missing_cols}")

        # 检查数值列
        for col in self.NUMERIC_COLUMNS:
            if col in data.columns:
                if not pd.api.types.is_numeric_dtype(data[col]):
                    raise DataSchemaError(f"列 {col} 必须为数值类型")

        # 检查费用是否为负
        fee_cols = [
            "exam_fee",
            "lab_fee",
            "drug_fee",
            "material_fee",
            "other_fee",
            "total_fee",
        ]
        for col in fee_cols:
            if col in data.columns and (data[col] < 0).any():
                raise DataSchemaError(f"列 {col} 存在负数")

        return True

    def get_data(self) -> pd.DataFrame:
        """获取已加载的数据"""
        if self.data is None:
            raise DataLoadError("数据尚未加载，请先调用 load() 方法")
        return self.data


def create_loader(file_path: str, loader_type: str = "order"):
    """
    工厂函数：根据文件类型创建对应的加载器

    Args:
        file_path: 数据文件路径
        loader_type: 加载器类型 ("order", "diagnosis", "fee_summary")

    Returns:
        对应的加载器实例
    """
    if loader_type == "order":
        return MedicalOrderLoader(file_path)
    elif loader_type == "diagnosis":
        return DiagnosisLoader(file_path)
    elif loader_type == "fee_summary":
        return FeeSummaryLoader(file_path)
    else:
        raise ValueError(f"不支持的加载器类型: {loader_type}")


def load_all_data(
    orders_path: str, diagnosis_path: str, fee_summary_path: Optional[str] = None
) -> Dict[str, pd.DataFrame]:
    """
    批量加载所有数据

    Args:
        orders_path: 医嘱数据路径
        diagnosis_path: 诊断数据路径
        fee_summary_path: 费用汇总数据路径（可选）

    Returns:
        包含所有加载数据的字典
    """
    result = {}

    # 加载医嘱数据
    order_loader = MedicalOrderLoader(orders_path)
    result["orders"] = order_loader.load()

    # 加载诊断数据
    diag_loader = DiagnosisLoader(diagnosis_path)
    result["diagnosis"] = diag_loader.load()

    # 加载费用汇总数据（可选）
    if fee_summary_path and os.path.exists(fee_summary_path):
        fee_loader = FeeSummaryLoader(fee_summary_path)
        result["fee_summary"] = fee_loader.load()

    return result
