"""
模拟数据生成器 - 生成符合DRG权重的模拟HIS医嘱数据
用于测试诊断费用画像比对器的各项功能
"""

import random
import pandas as pd
from datetime import datetime, timedelta


# DRG权重配置（简化版，实际项目中应从配置文件读取）
DRG_WEIGHTS = {
    "A01": {"name": "急性阑尾炎", "weight": 0.8, "base_fee": 5000},
    "A02": {"name": "胆囊炎", "weight": 1.2, "base_fee": 8000},
    "A03": {"name": "肺炎", "weight": 1.0, "base_fee": 6000},
    "A04": {"name": "胃肠炎", "weight": 0.6, "base_fee": 3500},
    "A05": {"name": "糖尿病", "weight": 1.1, "base_fee": 7000},
    "B01": {"name": "冠心病", "weight": 1.5, "base_fee": 12000},
    "B02": {"name": "高血压", "weight": 0.9, "base_fee": 4500},
    "B03": {"name": "心律失常", "weight": 1.3, "base_fee": 10000},
    "C01": {"name": "脑梗死", "weight": 1.8, "base_fee": 15000},
    "C02": {"name": "脑出血", "weight": 2.0, "base_fee": 20000},
}

# 科室配置
DEPARTMENTS = {
    "D01": "消化内科",
    "D02": "呼吸内科",
    "D03": "心血管内科",
    "D04": "神经内科",
    "D05": "内分泌科",
    "D06": "普外科",
    "D07": "骨科",
    "D08": "泌尿外科",
}

# 检查检验项目
EXAM_ITEMS = {
    "检查": [
        ("X线胸片", 80),
        ("CT胸部", 350),
        ("CT腹部", 400),
        ("MRI头部", 600),
        ("MRI腹部", 700),
        ("超声腹部", 120),
        ("超声心脏", 150),
        ("心电图", 30),
        ("动态心电图", 200),
    ],
    "检验": [
        ("血常规", 25),
        ("尿常规", 20),
        ("肝功能", 60),
        ("肾功能", 50),
        ("血脂四项", 80),
        ("血糖", 15),
        ("电解质", 45),
        ("凝血功能", 90),
        ("心肌标志物", 150),
        ("肿瘤标志物", 200),
    ],
}


def generate_mock_medical_orders(n_orders: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    生成模拟医嘱数据

    Args:
        n_orders: 生成的医嘱数量
        seed: 随机种子，保证可复现

    Returns:
        包含医嘱数据的DataFrame
    """
    random.seed(seed)

    records = []
    base_date = datetime(2025, 1, 1)

    for i in range(n_orders):
        # 生成患者ID
        patient_id = f"P{10000 + i:05d}"

        # 随机选择科室和医生
        dept_code = random.choice(list(DEPARTMENTS.keys()))
        doctor_id = f"DOC{random.randint(1, 50):03d}"

        # 随机选择DRG诊断
        drg_code = random.choice(list(DRG_WEIGHTS.keys()))
        drg_info = DRG_WEIGHTS[drg_code]

        # 计算总费用（基于DRG权重和随机波动）
        total_fee = drg_info["base_fee"] * drg_info["weight"] * random.uniform(0.8, 1.3)

        # 生成医嘱日期
        order_date = base_date + timedelta(days=random.randint(0, 180))

        # 生成费用明细
        exam_type = random.choice(["检查", "检验"])
        exam_items = EXAM_ITEMS[exam_type]
        item_name, item_price = random.choice(exam_items)

        records.append(
            {
                "patient_id": patient_id,
                "order_id": f"O{i + 1:06d}",
                "dept_code": dept_code,
                "dept_name": DEPARTMENTS[dept_code],
                "doctor_id": doctor_id,
                "drg_code": drg_code,
                "drg_name": drg_info["name"],
                "drg_weight": drg_info["weight"],
                "order_date": order_date.strftime("%Y-%m-%d"),
                "exam_category": exam_type,
                "item_name": item_name,
                "item_price": item_price,
                "total_fee": round(total_fee, 2),
            }
        )

    df = pd.DataFrame(records)
    return df


def generate_mock_diagnosis(n_diagnoses: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    生成模拟诊断数据

    Args:
        n_diagnoses: 生成的诊断记录数量
        seed: 随机种子，保证可复现

    Returns:
        包含诊断数据的DataFrame
    """
    random.seed(seed + 100)  # 与医嘱数据不同的种子

    records = []
    base_date = datetime(2025, 1, 1)

    for i in range(n_diagnoses):
        patient_id = f"P{10000 + i:05d}"

        # 随机选择DRG诊断
        drg_code = random.choice(list(DRG_WEIGHTS.keys()))
        drg_info = DRG_WEIGHTS[drg_code]

        # 选择主要诊断科室
        dept_code = random.choice(list(DEPARTMENTS.keys()))

        # 诊断日期
        diag_date = base_date + timedelta(days=random.randint(0, 180))

        # 主诊断和次诊断
        main_diag = drg_info["name"]
        secondary_diags = ", ".join(
            random.sample(
                [DRG_WEIGHTS[c]["name"] for c in DRG_WEIGHTS if c != drg_code],
                k=min(random.randint(0, 2), 4),
            )
        )

        # 出院状态
        discharge_status = random.choice(["治愈", "好转", "稳定", "未愈"])

        records.append(
            {
                "patient_id": patient_id,
                "visit_id": f"V{i + 1:06d}",
                "dept_code": dept_code,
                "dept_name": DEPARTMENTS[dept_code],
                "drg_code": drg_code,
                "drg_name": main_diag,
                "drg_weight": drg_info["weight"],
                "admit_date": (diag_date - timedelta(days=random.randint(1, 7))).strftime("%Y-%m-%d"),
                "discharge_date": diag_date.strftime("%Y-%m-%d"),
                "main_diagnosis": main_diag,
                "secondary_diagnoses": secondary_diags,
                "discharge_status": discharge_status,
                "total_fee": round(
                    drg_info["base_fee"] * drg_info["weight"] * random.uniform(0.9, 1.2),
                    2,
                ),
            }
        )

    df = pd.DataFrame(records)
    return df


def generate_mock_fee_summary(n_records: int = 800, seed: int = 42) -> pd.DataFrame:
    """
    生成模拟费用汇总数据（按患者维度）

    Args:
        n_records: 生成的记录数量
        seed: 随机种子，保证可复现

    Returns:
        包含费用汇总的DataFrame
    """
    random.seed(seed + 200)

    records = []
    base_date = datetime(2025, 1, 1)

    for i in range(n_records):
        patient_id = f"P{10000 + i:05d}"

        # 随机选择科室和DRG
        dept_code = random.choice(list(DEPARTMENTS.keys()))
        drg_code = random.choice(list(DRG_WEIGHTS.keys()))
        drg_info = DRG_WEIGHTS[drg_code]

        # 住院日期
        admit_date = base_date + timedelta(days=random.randint(0, 180))
        discharge_date = admit_date + timedelta(days=random.randint(1, 14))
        length_of_stay = (discharge_date - admit_date).days

        # 费用明细生成
        exam_fee = random.uniform(500, 3000)
        lab_fee = random.uniform(300, 2000)
        drug_fee = random.uniform(800, 5000)
        material_fee = random.uniform(200, 1500)
        other_fee = random.uniform(100, 800)

        # 总费用
        total_fee = exam_fee + lab_fee + drug_fee + material_fee + other_fee

        # CMI加权后的费用
        cmi_adjusted_fee = total_fee / drg_info["weight"]

        records.append(
            {
                "patient_id": patient_id,
                "visit_id": f"V{i + 1:06d}",
                "dept_code": dept_code,
                "dept_name": DEPARTMENTS[dept_code],
                "drg_code": drg_code,
                "drg_name": drg_info["name"],
                "drg_weight": drg_info["weight"],
                "admit_date": admit_date.strftime("%Y-%m-%d"),
                "discharge_date": discharge_date.strftime("%Y-%m-%d"),
                "length_of_stay": length_of_stay,
                "exam_fee": round(exam_fee, 2),
                "lab_fee": round(lab_fee, 2),
                "drug_fee": round(drug_fee, 2),
                "material_fee": round(material_fee, 2),
                "other_fee": round(other_fee, 2),
                "total_fee": round(total_fee, 2),
                "cmi_adjusted_fee": round(cmi_adjusted_fee, 2),
            }
        )

    df = pd.DataFrame(records)
    return df


if __name__ == "__main__":
    import os

    # 确保data目录存在
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(data_dir, exist_ok=True)

    print("正在生成模拟数据...")

    # 生成医嘱数据
    print("生成医嘱数据...")
    orders_df = generate_mock_medical_orders(n_orders=1000)
    orders_path = os.path.join(data_dir, "sample_orders.csv")
    orders_df.to_csv(orders_path, index=False, encoding="utf-8-sig")
    print(f"  已生成 {len(orders_df)} 条医嘱记录 -> {orders_path}")

    # 生成诊断数据
    print("生成诊断数据...")
    diagnosis_df = generate_mock_diagnosis(n_diagnoses=500)
    diagnosis_path = os.path.join(data_dir, "sample_diagnosis.csv")
    diagnosis_df.to_csv(diagnosis_path, index=False, encoding="utf-8-sig")
    print(f"  已生成 {len(diagnosis_df)} 条诊断记录 -> {diagnosis_path}")

    # 生成费用汇总数据
    print("生成费用汇总数据...")
    fee_summary_df = generate_mock_fee_summary(n_records=800)
    fee_summary_path = os.path.join(data_dir, "sample_fee_summary.csv")
    fee_summary_df.to_csv(fee_summary_path, index=False, encoding="utf-8-sig")
    print(f"  已生成 {len(fee_summary_df)} 条费用汇总记录 -> {fee_summary_path}")

    print("\n数据生成完成！")
    print("\n数据预览（医嘱数据前5行）：")
    print(orders_df.head().to_string())
    print("\n数据预览（诊断数据前5行）：")
    print(diagnosis_df.head().to_string())
    print("\n数据预览（费用汇总前5行）：")
    print(fee_summary_df.head().to_string())
