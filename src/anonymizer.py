"""
数据脱敏模块 - 支持对患者ID、医生姓名进行脱敏处理，保护隐私
"""

import hashlib
import re
from typing import Optional, Callable


class Anonymizer:
    """
    数据脱敏器

    提供患者ID和医生姓名的脱敏功能，支持自定义脱敏规则。
    """

    def __init__(self, salt: Optional[str] = None):
        """
        初始化脱敏器

        Args:
            salt: 盐值，用于增强脱敏效果。如果为None，则使用默认盐值
        """
        self.salt = salt or "diagnosis_fee_profiler_default_salt"

    def _hash_value(self, value: str, prefix: str = "") -> str:
        """
        对值进行哈希处理

        Args:
            value: 需要脱敏的值
            prefix: 前缀，用于标识脱敏后的值类型

        Returns:
            哈希后的值，保留前6位用于识别
        """
        hash_obj = hashlib.sha256(f"{self.salt}_{value}".encode("utf-8"))
        hash_str = hash_obj.hexdigest()[:8]
        return f"{prefix}{hash_str}" if prefix else hash_str

    def anonymize_patient_id(self, patient_id: str, preserve_length: bool = False) -> str:
        """
        对患者ID进行脱敏

        Args:
            patient_id: 患者ID
            preserve_length: 是否保留原长度（用于测试目的）

        Returns:
            脱敏后的患者ID
        """
        if not patient_id:
            return patient_id

        if preserve_length:
            # 保留格式：P + 哈希前6位 + 后3位（如果有的话）
            hash_str = self._hash_value(patient_id, "P")[:6]
            if len(patient_id) > 3:
                return f"{hash_str}{patient_id[-3:]}"
            return hash_str
        else:
            return self._hash_value(patient_id, "P")

    def anonymize_doctor_name(self, doctor_name: str, method: str = "partial") -> str:
        """
        对医生姓名进行脱敏

        Args:
            doctor_name: 医生姓名
            method: 脱敏方法
                - "partial": 只保留姓氏，名字用X代替（如"张XX"）
                - "hash": 完全哈希（如"Zhang001"）
                - "initial": 只保留首字母（如"ZXX"）

        Returns:
            脱敏后的医生姓名
        """
        if not doctor_name:
            return doctor_name

        if method == "partial":
            # 保留姓氏，名字用X代替
            if len(doctor_name) <= 1:
                return doctor_name + "X"
            return doctor_name[0] + "X" * (len(doctor_name) - 1)

        elif method == "hash":
            # 完全哈希，但保留首字母作为标识
            first_char = doctor_name[0] if doctor_name else "D"
            hash_suffix = self._hash_value(doctor_name)[:4]
            # 将哈希值转换为可读的后缀（字母数字混合）
            readable_suffix = ""
            for i, c in enumerate(hash_suffix):
                if i % 2 == 0:
                    readable_suffix += chr((int(c, 16) % 26) + ord('A'))
                else:
                    readable_suffix += c
            return f"{first_char}{readable_suffix.lower()}"

        elif method == "initial":
            # 只保留首字母
            if len(doctor_name) <= 1:
                return doctor_name + "XX"
            return doctor_name[0] + "XX"

        else:
            return doctor_name

    def anonymize_dept_code(self, dept_code: str) -> str:
        """
        对科室代码进行脱敏

        Args:
            dept_code: 科室代码

        Returns:
            脱敏后的科室代码
        """
        if not dept_code:
            return dept_code
        return self._hash_value(dept_code, "D")

    def anonymize_doctor_id(self, doctor_id: str) -> str:
        """
        对医生ID进行脱敏

        Args:
            doctor_id: 医生ID

        Returns:
            脱敏后的医生ID
        """
        if not doctor_id:
            return doctor_id
        return self._hash_value(doctor_id, "DOC")

    def anonymize_dataframe(
        self,
        df,
        columns: dict,
        inplace: bool = False
    ) -> "pandas.DataFrame":
        """
        对DataFrame中的指定列进行脱敏

        Args:
            df: pandas DataFrame
            columns: 列名与脱敏方法的映射，如
                {"patient_id": "patient", "doctor_name": "partial"}
            inplace: 是否原地修改

        Returns:
            脱敏后的DataFrame
        """
        import pandas as pd

        if not inplace:
            df = df.copy()

        for col, method in columns.items():
            if col not in df.columns:
                continue

            if method == "patient":
                df[col] = df[col].apply(lambda x: self.anonymize_patient_id(str(x)))
            elif method == "doctor" or method == "partial":
                df[col] = df[col].apply(lambda x: self.anonymize_doctor_name(str(x), "partial"))
            elif method == "hash":
                df[col] = df[col].apply(lambda x: self.anonymize_doctor_name(str(x), "hash"))
            elif method == "initial":
                df[col] = df[col].apply(lambda x: self.anonymize_doctor_name(str(x), "initial"))
            elif method == "dept":
                df[col] = df[col].apply(lambda x: self.anonymize_dept_code(str(x)))
            elif callable(method):
                df[col] = df[col].apply(method)

        return df


def create_anonymizer(salt: Optional[str] = None) -> Anonymizer:
    """
    创建脱敏器实例

    Args:
        salt: 盐值

    Returns:
        Anonymizer实例
    """
    return Anonymizer(salt=salt)


def anonymize_patient_id(
    patient_id: str,
    salt: Optional[str] = None,
    preserve_length: bool = False
) -> str:
    """
    快捷函数：对患者ID进行脱敏

    Args:
        patient_id: 患者ID
        salt: 盐值
        preserve_length: 是否保留原长度

    Returns:
        脱敏后的患者ID
    """
    anonymizer = Anonymizer(salt=salt)
    return anonymizer.anonymize_patient_id(patient_id, preserve_length)


def anonymize_doctor_name(
    doctor_name: str,
    method: str = "partial",
    salt: Optional[str] = None
) -> str:
    """
    快捷函数：对医生姓名进行脱敏

    Args:
        doctor_name: 医生姓名
        method: 脱敏方法
        salt: 盐值

    Returns:
        脱敏后的医生姓名
    """
    anonymizer = Anonymizer(salt=salt)
    return anonymizer.anonymize_doctor_name(doctor_name, method)


def anonymize_doctor_id(
    doctor_id: str,
    salt: Optional[str] = None
) -> str:
    """
    快捷函数：对医生ID进行脱敏

    Args:
        doctor_id: 医生ID
        salt: 盐值

    Returns:
        脱敏后的医生ID
    """
    anonymizer = Anonymizer(salt=salt)
    return anonymizer.anonymize_doctor_id(doctor_id)


def anonymize_dept_code(
    dept_code: str,
    salt: Optional[str] = None
) -> str:
    """
    快捷函数：对科室代码进行脱敏

    Args:
        dept_code: 科室代码
        salt: 盐值

    Returns:
        脱敏后的科室代码
    """
    anonymizer = Anonymizer(salt=salt)
    return anonymizer.anonymize_dept_code(dept_code)


# 导出所有公开类和函数
__all__ = [
    "Anonymizer",
    "create_anonymizer",
    "anonymize_patient_id",
    "anonymize_doctor_name",
    "anonymize_doctor_id",
    "anonymize_dept_code",
]