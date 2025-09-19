# src/utils/config_loader.py
import json
import yaml
import os
import threading
from typing import Any, Dict


class AdvancedConfigLoader:
    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self._config_data = {}
        self._config_path = os.path.join(os.path.dirname(__file__), '..', '..', 'configs', 'config.yaml')
        self._is_loaded = False

    @staticmethod
    def get_instance():
        if AdvancedConfigLoader._instance is None:
            with AdvancedConfigLoader._lock:
                if AdvancedConfigLoader._instance is None:
                    AdvancedConfigLoader._instance = AdvancedConfigLoader()
        return AdvancedConfigLoader._instance

    def _ensure_loaded(self):
        """确保配置已加载（惰性加载）"""
        if not self._is_loaded:
            with AdvancedConfigLoader._lock:
                if not self._is_loaded:
                    self._load_config()
                    self._is_loaded = True

    def _load_config(self):
        """加载YAML配置文件"""
        if not os.path.exists(self._config_path):
            raise FileNotFoundError(f"配置文件未找到: {self._config_path}")

        with open(self._config_path, 'r', encoding='utf-8') as file:
            if self._config_path.endswith('.yaml') or self._config_path.endswith('.yml'):
                self._config_data = yaml.safe_load(file)
            elif self._config_path.endswith('.json'):
                self._config_data = json.load(file)

    def get(self, key_path: str, default: Any = None) -> Any:
        """使用点分隔路径获取配置值"""
        self._ensure_loaded()

        keys = key_path.split('.')
        value = self._config_data

        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default

        return value

    def reload(self):
        """重新加载配置"""
        with AdvancedConfigLoader._lock:
            self._is_loaded = False
            self._ensure_loaded()

    def get_all_config(self) -> Dict[str, Any]:
        """获取所有配置"""
        self._ensure_loaded()
        return self._config_data


# 全局配置实例
config = AdvancedConfigLoader.get_instance()