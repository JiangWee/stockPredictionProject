import lightgbm as lgb
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime, timedelta
from src.utils.config_loader import config
from src.utils.log_setup import setup_logger

logger = setup_logger('predictor')

# 加载训练好的模型
def load_model(model_path='stock_prediction_model.txt'):
    model = lgb.Booster(model_file=model_path)
    return model


# 预测函数
def predict_stock_up(model, stock_data):
    logger.debug("开始预测股票上涨概率")
    # 从配置获取训练参数
    window_size = config.get_int('model.training.window_size')
    """
    输入: 模型和股票最近10天的数据
    输出: 第12天上涨超过5%的置信度
    """
    # 提取最近window_size天的特征
    features = []
    for j in range(window_size):
        day_data = stock_data.iloc[j]
        # 使用配置中定义的技术指标
        if config.get('features.technical_indicators.rsi.enabled', True):
            features.append(day_data['rsi'])
        if config.get('features.technical_indicators.macd.enabled', True):
            features.append(day_data['macd'])
        if config.get('features.technical_indicators.volume_ratio.enabled', True):
            features.append(day_data['volume_ratio'])
        if config.get('features.technical_indicators.kdj.k_enabled', True):
            features.append(day_data['k'])
        if config.get('features.technical_indicators.kdj.d_enabled', True):
            features.append(day_data['d'])
        if config.get('features.technical_indicators.kdj.j_enabled', True):
            features.append(day_data['j'])


    # 转换为模型输入格式
    features_array = np.array(features).reshape(1, -1)

    # 预测
    confidence = model.predict(features_array)[0]
    logger.debug(f"预测完成，置信度: {confidence:.4f}")

    return confidence


# 主函数：获取所有股票数据并进行预测
def main_prediction():
    """主预测函数"""
    logger.info("开始执行预测任务")
    # 从配置获取推理参数
    top_k = config.get_int('inference.top_k')
    min_confidence = config.get_float('inference.min_confidence')
    window_size = config.get_int('model.training.window_size')

    # 加载模型
    model = load_model()
    logger.info("模型加载成功")

    # 获取所有股票数据
    stock_codes = []
    confidences = []
    processed_data_dir = config.get('data.processed_data_dir')
    stock_files = os.listdir(processed_data_dir)
    for file in stock_files:
        if file.endswith('.pkl'):
            stock_code = file.replace('.pkl', '')
            with open(os.path.join(processed_data_dir, file), 'rb') as f:
                stock_data = pickle.load(f)

            # 只取最近10天数据
            if len(stock_data) >= window_size:
                recent_data = stock_data.tail(window_size)
                confidence = predict_stock_up(model, recent_data)
                if confidence >= min_confidence:
                    stock_codes.append(stock_code)
                    confidences.append(confidence)

    # 创建结果DataFrame并按置信度排序
    results = pd.DataFrame({
        'stock_code': stock_codes,
        'confidence': confidences
    })

    # 筛选置信度最高的5只股票
    top = results.nlargest(top_k, 'confidence')

    logger.info(f"预测上涨超过5%置信度最高的{top_k}只股票:{top}")

    # 保存结果
    top.to_csv(f'top_{top_k}_stocks.csv', index=False)
    print(f"结果已保存为 'top_{top_k}_stocks.csv'")

    return top

