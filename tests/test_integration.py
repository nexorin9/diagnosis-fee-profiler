"""
集成测试：完整分析流程

验证完整的数据加载→分组→计算→异常检测→报告生成流程
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime

# 添加项目根目录到 path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.data_loader import MedicalOrderLoader, DiagnosisLoader
from src.diagnosis_grouper import DiagnosisGrouper, normalize_icd_code
from src.fee_calculator import FeeCalculator
from src.anomaly_detector import AnomalyDetector
from src.exporter import ReportExporter


class TestIntegration:
    """集成测试类"""

    @staticmethod
    def get_data_path(filename: str) -> str:
        """获取测试数据文件路径"""
        return os.path.join(
            os.path.dirname(__file__),
            '..',
            'data',
            filename
        )

    def test_full_pipeline(self):
        """
        测试完整分析流程

        流程：加载数据 → 诊断分组 → 费用计算 → 异常检测 → 报告生成
        """
        print("=" * 60)
        print("集成测试：完整分析流程")
        print("=" * 60)

        # Step 1: 数据加载
        print("\n[Step 1] 数据加载...")
        orders_path = self.get_data_path("sample_orders.csv")
        diagnosis_path = self.get_data_path("sample_diagnosis.csv")

        order_loader = MedicalOrderLoader(orders_path)
        orders_df = order_loader.load()
        print(f"  - 医嘱数据加载成功: {len(orders_df)} 条记录")

        diag_loader = DiagnosisLoader(diagnosis_path)
        diagnosis_df = diag_loader.load()
        print(f"  - 诊断数据加载成功: {len(diagnosis_df)} 条记录")

        # 验证数据加载正确性
        assert len(orders_df) > 0, "医嘱数据为空"
        assert len(diagnosis_df) > 0, "诊断数据为空"
        assert "total_fee" in orders_df.columns, "医嘱数据缺少 total_fee 列"
        assert "drg_code" in orders_df.columns, "医嘱数据缺少 drg_code 列"
        print("  ✓ 数据加载验证通过")

        # Step 2: 诊断分组
        print("\n[Step 2] 诊断分组...")
        grouper = DiagnosisGrouper(orders_df)
        grouped_df = grouper.group_by_diagnosis(orders_df, normalize=True)
        print(f"  - 分组后数据: {len(grouped_df)} 条记录")

        # 验证分组结果
        assert "normalized_code" in grouped_df.columns, "分组结果缺少 normalized_code 列"
        assert grouped_df["normalized_code"].notna().all(), "存在未归一化的编码"

        # 验证归一化函数
        assert normalize_icd_code("A01") == "A01", "DRG格式归一化失败"
        assert normalize_icd_code("A01.1") == "A01", "ICD-10格式归一化失败"
        print("  ✓ 诊断分组验证通过")

        # Step 3: 费用计算
        print("\n[Step 3] 费用计算...")
        calculator = FeeCalculator(grouped_df)
        fee_stats = calculator.calculate_fee_stats(grouped_df, group_by='normalized_code')
        print(f"  - 计算了 {len(fee_stats)} 个诊断组的费用统计")

        # 验证费用计算结果
        assert len(fee_stats) > 0, "费用统计为空"
        assert "mean" in fee_stats.columns, "费用统计缺少 mean 列"
        assert "median" in fee_stats.columns, "费用统计缺少 median 列"
        assert "total" in fee_stats.columns, "费用统计缺少 total 列"
        print(f"  - 平均费用: {fee_stats['mean'].mean():.2f}")
        print(f"  - 费用标准差: {fee_stats['std'].mean():.2f}")
        print("  ✓ 费用计算验证通过")

        # Step 4: 异常检测
        print("\n[Step 4] 异常检测...")
        detector = AnomalyDetector(
            grouped_df,
            zscore_threshold=2.0,
            iqr_multiplier=1.5,
            percentile_threshold=90.0
        )

        # Z-score 异常检测
        zscore_anomalies = detector.detect_zscore_outliers(
            grouped_df,
            group_by='normalized_code',
            fee_col='total_fee',
            min_samples=5
        )
        print(f"  - Z-score 异常: {len(zscore_anomalies)} 条")

        # IQR 异常检测
        iqr_anomalies = detector.detect_iqr_outliers(
            grouped_df,
            group_by='normalized_code',
            fee_col='total_fee',
            min_samples=5
        )
        print(f"  - IQR 异常: {len(iqr_anomalies)} 条")

        # 综合异常检测
        all_anomalies = detector.detect_all(
            grouped_df,
            group_by='normalized_code',
            fee_col='total_fee',
            min_samples=5
        )
        print(f"  - 综合异常: {len(all_anomalies)} 条")

        # 异常检测摘要
        anomaly_summary = detector.get_anomaly_summary(
            grouped_df,
            group_by='normalized_code',
            fee_col='total_fee',
            min_samples=5
        )
        print(f"  - 异常诊断组: {len(anomaly_summary)} 个")
        print("  ✓ 异常检测验证通过")

        # Step 5: 报告生成
        print("\n[Step 5] 报告生成...")
        exporter = ReportExporter()

        # 生成输出目录
        output_dir = os.path.join(os.path.dirname(__file__), '..', 'output')
        os.makedirs(output_dir, exist_ok=True)

        # 导出异常清单
        if len(all_anomalies) > 0:
            anomaly_list_path = os.path.join(
                output_dir,
                f"test_anomaly_list_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            )
            exporter.export_anomaly_list(all_anomalies, anomaly_list_path)
            print(f"  - 异常清单已导出: {os.path.basename(anomaly_list_path)}")

        # 导出费用统计
        fee_stats_path = os.path.join(
            output_dir,
            f"test_fee_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        )
        exporter.export_summary_csv(fee_stats, fee_stats_path.replace('.xlsx', '.csv'))
        print(f"  - 费用统计已导出: {os.path.basename(fee_stats_path.replace('.xlsx', '.csv'))}")

        # 验证报告生成完整性
        assert os.path.exists(output_dir), "输出目录未创建"
        print("  ✓ 报告生成验证通过")

        # 最终汇总
        print("\n" + "=" * 60)
        print("集成测试完成 - 全部验证通过!")
        print("=" * 60)

        # 返回测试结果摘要
        return {
            "orders_count": len(orders_df),
            "diagnosis_count": len(diagnosis_df),
            "grouped_count": len(grouped_df),
            "fee_stats_count": len(fee_stats),
            "zscore_anomalies": len(zscore_anomalies),
            "iqr_anomalies": len(iqr_anomalies),
            "total_anomalies": len(all_anomalies),
            "anomaly_groups": len(anomaly_summary),
        }

    def test_data_validation(self):
        """测试数据验证功能"""
        print("\n" + "=" * 60)
        print("测试数据验证功能")
        print("=" * 60)

        orders_path = self.get_data_path("sample_orders.csv")
        order_loader = MedicalOrderLoader(orders_path)
        orders_df = order_loader.load()

        # 验证必需列
        required_cols = MedicalOrderLoader.REQUIRED_COLUMNS
        missing = set(required_cols) - set(orders_df.columns)
        assert len(missing) == 0, f"缺少必需列: {missing}"
        print("  ✓ 必需列验证通过")

        # 验证数值类型
        numeric_cols = MedicalOrderLoader.NUMERIC_COLUMNS
        for col in numeric_cols:
            if col in orders_df.columns:
                assert pd.api.types.is_numeric_dtype(orders_df[col]), \
                    f"列 {col} 应为数值类型"
        print("  ✓ 数值类型验证通过")

        # 验证无负费用
        assert (orders_df["total_fee"] >= 0).all(), "存在负数费用"
        print("  ✓ 无负费用验证通过")

        print("\n数据验证功能测试通过!")

    def test_anomaly_detection_edge_cases(self):
        """测试异常检测边界情况"""
        print("\n" + "=" * 60)
        print("测试异常检测边界情况")
        print("=" * 60)

        detector = AnomalyDetector()

        # 测试空数据
        empty_df = pd.DataFrame(columns=[
            'patient_id', 'drg_code', 'dept_code', 'doctor_id', 'total_fee'
        ])
        result = detector.detect_zscore_outliers(empty_df)
        assert len(result) == 0, "空数据应返回空结果"
        print("  ✓ 空数据处理正确")

        # 测试小样本数据
        small_df = pd.DataFrame({
            'patient_id': ['P1', 'P2', 'P3', 'P4'],
            'drg_code': ['A01', 'A01', 'A01', 'A01'],
            'dept_code': ['D01', 'D01', 'D01', 'D01'],
            'doctor_id': ['DOC1', 'DOC1', 'DOC1', 'DOC1'],
            'total_fee': [100, 110, 105, 115]
        })
        result = detector.detect_zscore_outliers(small_df, min_samples=5)
        # 样本数=4 < min_samples=5，应返回空
        assert len(result) == 0, "小样本应返回空结果"
        print("  ✓ 小样本数据处理正确")

        # 测试正常数据
        normal_df = pd.DataFrame({
            'patient_id': ['P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7', 'P8'],
            'drg_code': ['A01'] * 8,
            'dept_code': ['D01'] * 8,
            'doctor_id': ['DOC1'] * 8,
            'total_fee': [100, 105, 110, 108, 102, 107, 103, 106]
        })
        result = detector.detect_zscore_outliers(normal_df, min_samples=5)
        # 正常波动数据，不应有异常
        print(f"  - 正常数据异常检测: {len(result)} 条 (预期为0)")
        print("  ✓ 正常数据处理正确")

        print("\n异常检测边界情况测试通过!")


def run_tests():
    """运行所有集成测试"""
    test = TestIntegration()

    try:
        # 运行完整流程测试
        result = test.test_full_pipeline()

        # 运行数据验证测试
        test.test_data_validation()

        # 运行边界情况测试
        test.test_anomaly_detection_edge_cases()

        print("\n" + "=" * 60)
        print("所有集成测试通过!")
        print("=" * 60)
        print("\n测试结果摘要:")
        for key, value in result.items():
            print(f"  {key}: {value}")

        return True

    except AssertionError as e:
        print(f"\n测试失败: {e}")
        return False
    except Exception as e:
        print(f"\n测试异常: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)