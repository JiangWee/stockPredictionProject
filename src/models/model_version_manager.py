import os
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path


class ModelVersionManager:
    def __init__(self, base_path="."):
        self.base_path = Path(base_path)
        self.model_base = self.base_path / "outputs" / "trained_models"
        self.archive_base = self.base_path / "data" / "archives" / "processed_data"
        # self.data_base = self.base_path / "data"

        # 确保目录存在
        self.model_base.mkdir(parents=True, exist_ok=True)
        self.archive_base.mkdir(parents=True, exist_ok=True)
        # self.data_base.mkdir(parents=True, exist_ok=True)

    def create_version_folder(self, version_name=None):
        """创建版本文件夹"""
        if version_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            version_name = f"model_{timestamp}"

        version_path = self.model_base / version_name
        version_path.mkdir(parents=True, exist_ok=True)
        return version_path

    def get_git_info(self):
        """获取当前git版本信息"""
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=self.base_path
            ).decode('utf-8').strip()

            git_branch = subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=self.base_path
            ).decode('utf-8').strip()

            return {
                "commit_hash": git_commit,
                "branch": git_branch,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            return {"error": str(e), "timestamp": datetime.now().isoformat()}

    def archive_processed_data(self, source_data_path, version_name):
        """归档处理后的数据"""
        source_path = Path(source_data_path)
        if not source_path.exists():
            raise FileNotFoundError(f"源数据路径不存在: {source_data_path}")

        # 创建压缩包
        archive_name = f"processed_data_{version_name}"
        archive_path = self.archive_base / archive_name

        if source_path.is_dir():
            shutil.make_archive(str(archive_path), 'zip', source_path)
        else:
            shutil.copy2(source_path, archive_path.with_suffix('.zip'))

        return archive_path.with_suffix('.zip')

    def save_model_version(self, model, metrics, processed_data_path=None):
        """保存完整模型版本"""
        # 创建版本文件夹
        version_path = self.create_version_folder()
        version_name = version_path.name

        # 保存模型
        model_path = version_path / "model"
        model_path.mkdir(exist_ok=True)

        # 根据模型类型选择保存方式
        if hasattr(model, 'save_model'):  # LightGBM
            model.save_model(str(model_path / "model.txt"))
        else:
            import joblib
            joblib.dump(model, model_path / "model.joblib")

        # 保存评估指标
        with open(version_path / "metrics.json", 'w') as f:
            json.dump(metrics, f, indent=2)

        # 保存版本信息
        version_info = {
            "version_name": version_name,
            "created_at": datetime.now().isoformat(),
            "git_info": self.get_git_info(),
            "model_type": type(model).__name__,
            "processed_data": str(processed_data_path) if processed_data_path else None
        }

        with open(version_path / "version_info.txt", 'w') as f:
            json.dump(version_info, f, indent=2)

        # 归档处理后的数据
        if processed_data_path:
            archive_path = self.archive_processed_data(processed_data_path, version_name)
            version_info["data_archive"] = str(archive_path)

            # 更新版本信息文件
            with open(version_path / "version_info.txt", 'w') as f:
                json.dump(version_info, f, indent=2)

        return version_path

    def list_versions(self):
        """列出所有模型版本"""
        versions = []
        for version_dir in self.model_base.iterdir():
            if version_dir.is_dir():
                version_info = {}
                version_file = version_dir / "version_info.txt"
                if version_file.exists():
                    with open(version_file, 'r') as f:
                        version_info = json.load(f)
                versions.append({
                    "name": version_dir.name,
                    "path": str(version_dir),
                    "info": version_info
                })
        return versions