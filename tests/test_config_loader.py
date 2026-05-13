"""
配置加载器单元测试
"""

import pytest
import tempfile
import os
from pathlib import Path
import yaml

from src.config_loader import (
    ConfigLoader,
    ConfigLoaderError,
    ConfigValidationError,
    AnomalyDetectionConfig,
    ExclusionsConfig,
    DepartmentRulesConfig,
    VisualizationConfig,
    ReportingConfig,
    DataValidationConfig,
    LoggingConfig,
    AppConfig,
    create_config_loader,
    load_config
)


class TestAnomalyDetectionConfig:
    """测试异常检测配置"""

    def test_default_values(self):
        """测试默认值"""
        config = AnomalyDetectionConfig()
        assert config.zscore_threshold == 2.0
        assert config.iqr_multiplier == 1.5
        assert config.percentile_threshold == 90.0
        assert config.min_samples == 5

    def test_custom_values(self):
        """测试自定义值"""
        config = AnomalyDetectionConfig(
            zscore_threshold=3.0,
            iqr_multiplier=2.0,
            percentile_threshold=95.0,
            min_samples=10
        )
        assert config.zscore_threshold == 3.0
        assert config.iqr_multiplier == 2.0
        assert config.percentile_threshold == 95.0
        assert config.min_samples == 10

    def test_validate_valid(self):
        """测试有效配置验证"""
        config = AnomalyDetectionConfig(
            zscore_threshold=2.5,
            iqr_multiplier=1.5,
            percentile_threshold=85.0,
            min_samples=5
        )
        config.validate()  # 不应抛出异常

    def test_validate_invalid_zscore(self):
        """测试无效Z-score阈值"""
        config = AnomalyDetectionConfig(zscore_threshold=10.0)
        with pytest.raises(ConfigValidationError, match="Z-score阈值"):
            config.validate()

    def test_validate_invalid_iqr(self):
        """测试无效IQR倍数"""
        config = AnomalyDetectionConfig(iqr_multiplier=0.01)
        with pytest.raises(ConfigValidationError, match="IQR倍数"):
            config.validate()

    def test_validate_invalid_percentile(self):
        """测试无效百分位阈值"""
        config = AnomalyDetectionConfig(percentile_threshold=100.0)
        with pytest.raises(ConfigValidationError, match="百分位阈值"):
            config.validate()

    def test_validate_invalid_min_samples(self):
        """测试无效最小样本数"""
        config = AnomalyDetectionConfig(min_samples=200)
        with pytest.raises(ConfigValidationError, match="最小样本数"):
            config.validate()


class TestExclusionsConfig:
    """测试排除规则配置"""

    def test_default_values(self):
        """测试默认值"""
        config = ExclusionsConfig()
        assert config.departments == []
        assert config.diagnoses == []
        assert config.fee_categories == []

    def test_custom_values(self):
        """测试自定义值"""
        config = ExclusionsConfig(
            departments=["心内科", "神经内科"],
            diagnoses=["I25", "I10"],
            fee_categories=["自费"]
        )
        assert len(config.departments) == 2
        assert len(config.diagnoses) == 2
        assert len(config.fee_categories) == 1


class TestDataValidationConfig:
    """测试数据验证配置"""

    def test_default_values(self):
        """测试默认值"""
        config = DataValidationConfig()
        assert config.enabled is True
        assert config.min_fee == 0
        assert config.max_fee == 1000000
        assert config.allow_negative is False

    def test_validate_invalid_min_fee(self):
        """测试无效最小费用"""
        config = DataValidationConfig(min_fee=-100)
        with pytest.raises(ConfigValidationError, match="最小费用不能为负数"):
            config.validate()

    def test_validate_min_max_fee(self):
        """测试最小费用大于最大费用"""
        config = DataValidationConfig(min_fee=1000, max_fee=100)
        with pytest.raises(ConfigValidationError, match="最小费用必须小于最大费用"):
            config.validate()


class TestLoggingConfig:
    """测试日志配置"""

    def test_default_values(self):
        """测试默认值"""
        config = LoggingConfig()
        assert config.level == "INFO"
        assert config.file_enabled is True
        assert config.log_file == "output/analysis.log"

    def test_validate_invalid_level(self):
        """测试无效日志级别"""
        config = LoggingConfig(level="INVALID")
        with pytest.raises(ConfigValidationError, match="日志级别必须是"):
            config.validate()


class TestConfigLoader:
    """测试配置加载器"""

    def test_load_default_config(self):
        """测试加载默认配置"""
        loader = ConfigLoader()
        config = loader.load()
        assert isinstance(config, AppConfig)
        assert isinstance(config.anomaly_detection, AnomalyDetectionConfig)

    def test_load_from_file(self):
        """测试从文件加载配置"""
        config_content = """
anomaly_detection:
  zscore_threshold: 3.0
  iqr_multiplier: 2.0
  percentile_threshold: 95.0
  min_samples: 10

exclusions:
  departments:
    - 心内科
    - 神经内科
  diagnoses:
    - I25
  fee_categories:
    - 自费

department_rules:
  enabled: true
  groups:
    内科系统:
      - 心内科
      - 神经内科

visualization:
  default_format: png
  dpi: 150
  title_prefix: 测试报告

reporting:
  auto_generate: true
  output_dir: output
  include_doctor_analysis: false

data_validation:
  enabled: true
  min_fee: 0
  max_fee: 500000
  allow_negative: false

logging:
  level: DEBUG
  file_enabled: true
  log_file: output/test.log
"""
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.yaml',
            delete=False,
            encoding='utf-8'
        ) as f:
            f.write(config_content)
            temp_path = f.name

        try:
            loader = ConfigLoader(temp_path)
            config = loader.load()

            assert config.anomaly_detection.zscore_threshold == 3.0
            assert config.anomaly_detection.iqr_multiplier == 2.0
            assert config.anomaly_detection.percentile_threshold == 95.0
            assert config.anomaly_detection.min_samples == 10

            assert len(config.exclusions.departments) == 2
            assert "I25" in config.exclusions.diagnoses

            assert config.visualization.default_format == "png"
            assert config.visualization.dpi == 150

            assert config.logging.level == "DEBUG"
        finally:
            os.unlink(temp_path)

    def test_load_nonexistent_file(self):
        """测试加载不存在的文件时应报错"""
        loader = ConfigLoader("/nonexistent/path/config.yaml")
        # 显式指定不存在的路径应该报错
        with pytest.raises(ConfigLoaderError, match="配置文件不存在"):
            loader.load()

    def test_save_and_load_config(self):
        """测试保存和加载配置"""
        original_config = AppConfig(
            anomaly_detection=AnomalyDetectionConfig(
                zscore_threshold=2.5,
                iqr_multiplier=1.8,
                percentile_threshold=92.0,
                min_samples=8
            ),
            exclusions=ExclusionsConfig(
                departments=["呼吸内科"],
                diagnoses=["J18"]
            )
        )

        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.yaml',
            delete=False
        ) as f:
            temp_path = f.name

        try:
            loader = ConfigLoader()
            loader.save(original_config, temp_path)

            # 重新加载
            loader2 = ConfigLoader(temp_path)
            loaded_config = loader2.load()

            assert loaded_config.anomaly_detection.zscore_threshold == 2.5
            assert loaded_config.anomaly_detection.iqr_multiplier == 1.8
            assert loaded_config.exclusions.departments == ["呼吸内科"]
        finally:
            os.unlink(temp_path)

    def test_is_excluded(self):
        """测试排除检查"""
        config_content = """
exclusions:
  departments:
    - 心内科
  diagnoses:
    - I25
  fee_categories:
    - 自费
"""
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.yaml',
            delete=False,
            encoding='utf-8'
        ) as f:
            f.write(config_content)
            temp_path = f.name

        try:
            loader = ConfigLoader(temp_path)
            loader.load()

            assert loader.is_excluded(dept_code="心内科") is True
            assert loader.is_excluded(dept_code="神经内科") is False
            assert loader.is_excluded(diagnosis="I25") is True
            assert loader.is_excluded(diagnosis="I10") is False
            assert loader.is_excluded(fee_category="自费") is True
            assert loader.is_excluded(fee_category="医保") is False
        finally:
            os.unlink(temp_path)

    def test_get_config_before_load(self):
        """测试加载前获取配置应报错"""
        loader = ConfigLoader()
        with pytest.raises(ConfigLoaderError, match="配置尚未加载"):
            loader.get_config()

    def test_is_loaded(self):
        """测试配置加载状态"""
        loader = ConfigLoader()
        assert loader.is_loaded() is False

        loader.load()
        assert loader.is_loaded() is True


class TestFactoryFunctions:
    """测试工厂函数"""

    def test_create_config_loader(self):
        """测试创建配置加载器"""
        loader = create_config_loader()
        assert isinstance(loader, ConfigLoader)

    def test_load_config(self):
        """测试便捷加载函数"""
        config = load_config()
        assert isinstance(config, AppConfig)


class TestConfigValidation:
    """测试配置验证"""

    def test_invalid_yaml_format(self):
        """测试无效YAML格式"""
        invalid_yaml = """
anomaly_detection:
  zscore_threshold: [invalid
"""
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.yaml',
            delete=False,
            encoding='utf-8'
        ) as f:
            f.write(invalid_yaml)
            temp_path = f.name

        try:
            loader = ConfigLoader(temp_path)
            with pytest.raises(ConfigLoaderError, match="配置文件解析失败"):
                loader.load()
        finally:
            os.unlink(temp_path)

    def test_partial_config(self):
        """测试部分配置（只提供部分字段）"""
        partial_yaml = """
anomaly_detection:
  zscore_threshold: 2.5
"""
        with tempfile.NamedTemporaryFile(
            mode='w',
            suffix='.yaml',
            delete=False,
            encoding='utf-8'
        ) as f:
            f.write(partial_yaml)
            temp_path = f.name

        try:
            loader = ConfigLoader(temp_path)
            config = loader.load()
            # 应该使用提供的值，缺失的使用默认值
            assert config.anomaly_detection.zscore_threshold == 2.5
            assert config.anomaly_detection.iqr_multiplier == 1.5  # 默认值
        finally:
            os.unlink(temp_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])