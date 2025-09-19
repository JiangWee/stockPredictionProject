# main.py（项目根目录）
import os
import sys

# 添加src到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data_processing.data_fetcher import main_data_collection
from src.models.trainer import train_lightgbm_model
from src.utils.config_loader import config


def main():
    # 使用配置值
    data_source = config.get('data.source')
    start_date = config.get('data.start_date')
    end_date = config.get('data.end_date')

    print(f"使用数据源: {data_source}")
    print(f"数据时间范围: {start_date} 至 {end_date}")

    # 1. 获取数据
    # main_data_collection()

    # 2. 训练模型
    train_lightgbm_model()


if __name__ == "__main__":
    main()

