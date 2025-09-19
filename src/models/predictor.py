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
    window_size = config.get('model.training.window_size')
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
        if config.get('features.technical_indicators.turnover_rate.enabled', True):  # 新增换手率
            features.append(('turnover_rate', 'TurnoverRate'))
        if config.get('features.technical_indicators.turnover_rate_f.enabled', False):  # 自由流通股换手率，默认关闭
            features.append(('turnover_rate_f', 'TurnoverRateFreeFloat'))
        if config.get('features.technical_indicators.turnover_ma_short.enabled', True):
            features.append(('turnover_ma_5', 'Turnover_MA_5'))  # 5日移动平均
        if config.get('features.technical_indicators.turnover_ma_long.enabled', True):
            features.append(('turnover_ma_20', 'Turnover_MA_20'))  # 20日移动平均
        if config.get('features.technical_indicators.turnover_volatility.enabled', True):
            features.append(('turnover_volatility_20', 'Turnover_Volatility_20'))  # 20日波动率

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
    top_k = config.get('inference.top_k')
    min_confidence = config.get('inference.min_confidence')
    window_size = config.get('model.training.window_size')
    model_file = config.get('inference.model_file')
    # 加载模型
    model = load_model(model_file)
    logger.info("模型加载成功")

    # 从配置获取选定的市场类型
    selected_markets = config.get('model.selected_markets', ['all'])  # 默认值为['all']，表示所有市场
    logger.info(f"选定的市场类型: {selected_markets}")
    market_prefixes = config.get('market_prefixes')

    # 如果 selected_markets 是 'all'，则处理所有市场；否则只处理指定市场
    if selected_markets == ['all']:
        prefixes_to_include = []  # 空列表表示不进行前缀过滤
    else:
        prefixes_to_include = []
        for market in selected_markets:
            if market in market_prefixes:
                prefixes_to_include.extend(market_prefixes[market])
            else:
                logger.warning(f"未知市场类型: {market}，将跳过")

    # 定义要获取的数据时间段：从20天前开始，取10天
    days_ago_start = 11  # 从20天前开始
    # data_period_length = 10  # 获取10天的数据

    # 获取所有股票数据
    stock_codes = []
    confidences = []
    processed_data_dir = config.get('data.processed_data_dir')
    stock_files = os.listdir(processed_data_dir)
    for file in stock_files:
        if file.endswith('.pkl'):
            stock_code = file.replace('.pkl', '')

            # 市场类型过滤：如果指定了市场类型，检查股票代码前缀
            if prefixes_to_include:  # 如果前缀列表不为空，进行过滤
                matched = False
                for prefix in prefixes_to_include:
                    if stock_code.startswith(prefix):
                        matched = True
                        break
                if not matched:
                    continue  # 跳过不属于指定市场的股票

            with open(os.path.join(processed_data_dir, file), 'rb') as f:
                stock_data = pickle.load(f)

            # 确保数据足够长（至少要有20+window_size天数据）
            if len(stock_data) >= days_ago_start + window_size:
                # 获取20天前开始的window_size天数据
                start_index = -days_ago_start  # 从倒数第20天开始
                end_index = start_index + window_size  # 取window_size天
                historical_data = stock_data.iloc[start_index:end_index]

                # 确保切出的数据正好是window_size天
                if len(historical_data) == window_size:
                    confidence = predict_stock_up(model, historical_data)
                    if confidence >= min_confidence:
                        stock_codes.append(stock_code)
                        confidences.append(confidence)
                else:
                    logger.debug(f"股票 {stock_code} 数据切片后长度不足 {window_size} 天，跳过")
            else:
                logger.debug(f"股票 {stock_code} 数据长度不足 {20 + window_size} 天，跳过")

    # 创建结果DataFrame并按置信度排序
    if stock_codes:
        results = pd.DataFrame({
            'stock_code': stock_codes,
            'confidence': confidences
        })
        # 筛选置信度最高的top_k只股票
        top = results.nlargest(top_k, 'confidence')
        logger.info(f"预测上涨超过{min_confidence * 100}%置信度最高的{top_k}只股票:\n{top}")
        # 保存结果
        top.to_csv(f'top_{top_k}_stocks.csv', index=False)
        logger.info(f"结果已保存为 'top_{top_k}_stocks.csv'")
        return top
    else:
        logger.warning("没有找到符合条件且置信度达标的股票")
        return pd.DataFrame()  # 返回空DataFrame

