"""
配置加载器 - 支持YAML配置文件管理异常检测参数、科室分组规则等
"""

import yaml
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from dataclasses import dataclass, field


class ConfigLoaderError(Exception):
    """配置加载错误"""

    pass


class ConfigValidationError(ConfigLoaderError):
    """配置验证错误"""

    pass


@dataclass
class AnomalyDetectionConfig:
    """异常检测配置"""

    zscore_threshold: float = 2.0
    iqr_multiplier: float = 1.5
    percentile_threshold: float = 90.0
    min_samples: int = 5

    def validate(self) -> None:
        """验证配置参数是否合法"""
        if not 0.1 <= self.zscore_threshold <= 5.0:
            raise ConfigValidationError(f"Z-score阈值必须在 0.1-5.0 范围内，当前值: {self.zscore_threshold}")
        if not 0.1 <= self.iqr_multiplier <= 5.0:
            raise ConfigValidationError(f"IQR倍数必须在 0.1-5.0 范围内，当前值: {self.iqr_multiplier}")
        if not 50.0 <= self.percentile_threshold <= 99.9:
            raise ConfigValidationError(f"百分位阈值必须在 50.0-99.9 范围内，当前值: {self.percentile_threshold}")
        if not 1 <= self.min_samples <= 100:
            raise ConfigValidationError(f"最小样本数必须在 1-100 范围内，当前值: {self.min_samples}")


@dataclass
class ExclusionsConfig:
    """排除规则配置"""

    departments: List[str] = field(default_factory=list)
    diagnoses: List[str] = field(default_factory=list)
    fee_categories: List[str] = field(default_factory=list)


@dataclass
class DepartmentRulesConfig:
    """科室分组规则配置"""

    enabled: bool = True
    groups: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class VisualizationConfig:
    """可视化配置"""

    default_format: str = "html"
    dpi: int = 100
    title_prefix: str = "诊断费用分析"

    def validate(self) -> None:
        """验证可视化配置"""
        if self.default_format not in ["html", "png", "both"]:
            raise ConfigValidationError(f"默认格式必须是 html、png 或 both，当前值: {self.default_format}")
        if self.dpi < 10 or self.dpi > 500:
            raise ConfigValidationError(f"DPI必须在 10-500 范围内，当前值: {self.dpi}")


@dataclass
class ReportingConfig:
    """报告配置"""

    auto_generate: bool = True
    output_dir: str = "output"
    include_doctor_analysis: bool = True


@dataclass
class DataValidationConfig:
    """数据验证配置"""

    enabled: bool = True
    min_fee: float = 0
    max_fee: float = 1000000
    allow_negative: bool = False

    def validate(self) -> None:
        """验证数据验证配置"""
        if self.min_fee < 0:
            raise ConfigValidationError(f"最小费用不能为负数，当前值: {self.min_fee}")
        if self.min_fee >= self.max_fee:
            raise ConfigValidationError(f"最小费用必须小于最大费用，当前值: min={self.min_fee}, max={self.max_fee}")


@dataclass
class LoggingConfig:
    """日志配置"""

    level: str = "INFO"
    file_enabled: bool = True
    log_file: str = "output/analysis.log"

    def validate(self) -> None:
        """验证日志配置"""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR"]
        if self.level not in valid_levels:
            raise ConfigValidationError(f"日志级别必须是 {valid_levels} 之一，当前值: {self.level}")


@dataclass
class AppConfig:
    """应用完整配置"""

    anomaly_detection: AnomalyDetectionConfig = field(default_factory=AnomalyDetectionConfig)
    exclusions: ExclusionsConfig = field(default_factory=ExclusionsConfig)
    department_rules: DepartmentRulesConfig = field(default_factory=DepartmentRulesConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    reporting: ReportingConfig = field(default_factory=ReportingConfig)
    data_validation: DataValidationConfig = field(default_factory=DataValidationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


class ConfigLoader:
    """
    配置加载器

    支持从YAML文件加载配置，提供配置验证和访问接口
    """

    DEFAULT_CONFIG_NAME = "config.yaml"

    def __init__(self, config_path: Optional[Union[str, Path]] = None):
        """
        初始化配置加载器

        Args:
            config_path: 配置文件路径，默认为 config.yaml
        """
        self.config_path = config_path
        self._config: Optional[AppConfig] = None
        self._raw_config: Optional[Dict[str, Any]] = None

    def load(self, config_path: Optional[Union[str, Path]] = None) -> AppConfig:
        """
        加载配置文件

        Args:
            config_path: 配置文件路径

        Returns:
            AppConfig 配置对象

        Raises:
            ConfigLoaderError: 配置加载失败
        """
        path = config_path or self.config_path

        if path is None:
            # 尝试从默认位置加载
            path = self._find_default_config()

        if path is None:
            # 返回默认配置
            return self._get_default_config()

        path = Path(path)

        if not path.exists():
            raise ConfigLoaderError(f"配置文件不存在: {path}")

        try:
            with open(path, "r", encoding="utf-8") as f:
                self._raw_config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ConfigLoaderError(f"配置文件解析失败: {e}")
        except IOError as e:
            raise ConfigLoaderError(f"配置文件读取失败: {e}")

        # 解析配置
        self._config = self._parse_config(self._raw_config)

        # 验证配置
        self._config.anomaly_detection.validate()
        self._config.visualization.validate()
        self._config.data_validation.validate()
        self._config.logging.validate()

        return self._config

    def _find_default_config(self) -> Optional[Path]:
        """查找默认配置文件"""
        # 优先查找当前目录
        current_dir = Path.cwd()
        default_path = current_dir / self.DEFAULT_CONFIG_NAME
        if default_path.exists():
            return default_path

        # 查找项目根目录（上级目录）
        parent_dir = current_dir.parent
        default_path = parent_dir / self.DEFAULT_CONFIG_NAME
        if default_path.exists():
            return default_path

        return None

    def _get_default_config(self) -> AppConfig:
        """返回默认配置"""
        return AppConfig()

    def _parse_config(self, raw_config: Dict[str, Any]) -> AppConfig:
        """解析原始配置字典为 AppConfig"""
        # 异常检测配置
        anomaly_raw = raw_config.get("anomaly_detection", {})
        anomaly_detection = AnomalyDetectionConfig(
            zscore_threshold=anomaly_raw.get("zscore_threshold", 2.0),
            iqr_multiplier=anomaly_raw.get("iqr_multiplier", 1.5),
            percentile_threshold=anomaly_raw.get("percentile_threshold", 90.0),
            min_samples=anomaly_raw.get("min_samples", 5),
        )

        # 排除规则配置
        exclusions_raw = raw_config.get("exclusions", {})
        exclusions = ExclusionsConfig(
            departments=exclusions_raw.get("departments", []),
            diagnoses=exclusions_raw.get("diagnoses", []),
            fee_categories=exclusions_raw.get("fee_categories", []),
        )

        # 科室分组规则配置
        dept_rules_raw = raw_config.get("department_rules", {})
        department_rules = DepartmentRulesConfig(
            enabled=dept_rules_raw.get("enabled", True),
            groups=dept_rules_raw.get("groups", {}),
        )

        # 可视化配置
        viz_raw = raw_config.get("visualization", {})
        visualization = VisualizationConfig(
            default_format=viz_raw.get("default_format", "html"),
            dpi=viz_raw.get("dpi", 100),
            title_prefix=viz_raw.get("title_prefix", "诊断费用分析"),
        )

        # 报告配置
        reporting_raw = raw_config.get("reporting", {})
        reporting = ReportingConfig(
            auto_generate=reporting_raw.get("auto_generate", True),
            output_dir=reporting_raw.get("output_dir", "output"),
            include_doctor_analysis=reporting_raw.get("include_doctor_analysis", True),
        )

        # 数据验证配置
        validation_raw = raw_config.get("data_validation", {})
        data_validation = DataValidationConfig(
            enabled=validation_raw.get("enabled", True),
            min_fee=validation_raw.get("min_fee", 0),
            max_fee=validation_raw.get("max_fee", 1000000),
            allow_negative=validation_raw.get("allow_negative", False),
        )

        # 日志配置
        logging_raw = raw_config.get("logging", {})
        logging_config = LoggingConfig(
            level=logging_raw.get("level", "INFO"),
            file_enabled=logging_raw.get("file_enabled", True),
            log_file=logging_raw.get("log_file", "output/analysis.log"),
        )

        return AppConfig(
            anomaly_detection=anomaly_detection,
            exclusions=exclusions,
            department_rules=department_rules,
            visualization=visualization,
            reporting=reporting,
            data_validation=data_validation,
            logging=logging_config,
        )

    def get_config(self) -> AppConfig:
        """
        获取已加载的配置

        Returns:
            AppConfig 配置对象

        Raises:
            ConfigLoaderError: 配置未加载
        """
        if self._config is None:
            raise ConfigLoaderError("配置尚未加载，请先调用 load() 方法")
        return self._config

    def is_loaded(self) -> bool:
        """检查配置是否已加载"""
        return self._config is not None

    def save(self, config: AppConfig, output_path: Union[str, Path]) -> None:
        """
        保存配置到文件

        Args:
            config: AppConfig 配置对象
            output_path: 输出文件路径
        """
        output_path = Path(output_path)

        # 确保输出目录存在
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 转换为字典
        config_dict = {
            "anomaly_detection": {
                "zscore_threshold": config.anomaly_detection.zscore_threshold,
                "iqr_multiplier": config.anomaly_detection.iqr_multiplier,
                "percentile_threshold": config.anomaly_detection.percentile_threshold,
                "min_samples": config.anomaly_detection.min_samples,
            },
            "exclusions": {
                "departments": config.exclusions.departments,
                "diagnoses": config.exclusions.diagnoses,
                "fee_categories": config.exclusions.fee_categories,
            },
            "department_rules": {
                "enabled": config.department_rules.enabled,
                "groups": config.department_rules.groups,
            },
            "visualization": {
                "default_format": config.visualization.default_format,
                "dpi": config.visualization.dpi,
                "title_prefix": config.visualization.title_prefix,
            },
            "reporting": {
                "auto_generate": config.reporting.auto_generate,
                "output_dir": config.reporting.output_dir,
                "include_doctor_analysis": config.reporting.include_doctor_analysis,
            },
            "data_validation": {
                "enabled": config.data_validation.enabled,
                "min_fee": config.data_validation.min_fee,
                "max_fee": config.data_validation.max_fee,
                "allow_negative": config.data_validation.allow_negative,
            },
            "logging": {
                "level": config.logging.level,
                "file_enabled": config.logging.file_enabled,
                "log_file": config.logging.log_file,
            },
        }

        try:
            with open(output_path, "w", encoding="utf-8") as f:
                yaml.dump(
                    config_dict,
                    f,
                    allow_unicode=True,
                    default_flow_style=False,
                    sort_keys=False,
                )
        except IOError as e:
            raise ConfigLoaderError(f"配置文件写入失败: {e}")

    def is_excluded(
        self,
        dept_code: Optional[str] = None,
        diagnosis: Optional[str] = None,
        fee_category: Optional[str] = None,
    ) -> bool:
        """
        检查是否应排除

        Args:
            dept_code: 科室代码
            diagnosis: 诊断
            fee_category: 费用类别

        Returns:
            是否应排除
        """
        if not self.is_loaded():
            return False

        config = self.get_config()

        if dept_code and dept_code in config.exclusions.departments:
            return True

        if diagnosis and diagnosis in config.exclusions.diagnoses:
            return True

        if fee_category and fee_category in config.exclusions.fee_categories:
            return True

        return False


def create_config_loader(config_path: Optional[str] = None) -> ConfigLoader:
    """
    工厂函数：创建配置加载器

    Args:
        config_path: 配置文件路径

    Returns:
        ConfigLoader 实例
    """
    return ConfigLoader(config_path)


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """
    便捷函数：直接加载配置

    Args:
        config_path: 配置文件路径

    Returns:
        AppConfig 配置对象
    """
    loader = ConfigLoader(config_path)
    return loader.load()
