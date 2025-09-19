import lightgbm as lgb
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from src.utils.config_loader import config
from src.utils.log_setup import setup_logger

logger = setup_logger('model_trainer')

processed_data_dir = config.get('data.processed_data_dir')

# 创建训练数据集
def create_dataset(stock_data, window_size=10):
    X, y = [], []

    for i in range(len(stock_data) - window_size - 2):
        # 获取10天窗口内的特征
        window_data = stock_data.iloc[i:i + window_size]

        # 提取特征 (量比, RSI, MACD, KDJ)
        features = []
        for j in range(window_size):
            day_data = window_data.iloc[j]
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

        # 计算第12天的涨幅 (第11天是窗口结束的下一天)
        price_today = stock_data.iloc[i + window_size]['close']
        price_future = stock_data.iloc[i + window_size + 2]['close']
        price_change = (price_future - price_today) / price_today

        # 标签: 涨幅超过5%为1，否则为0
        label = 1 if price_change > 0.05 else 0

        X.append(features)
        y.append(label)

    return np.array(X), np.array(y)


# 加载所有股票数据并创建训练集
def load_all_data(data_path='stock_data'):
    all_X, all_y = [], []
    stock_files = os.listdir(data_path)
    window_size = config.get('model.training.window_size')

    for file in stock_files:
        if file.endswith('.pkl'):
            with open(os.path.join(data_path, file), 'rb') as f:
                stock_data = pickle.load(f)

            # 确保数据足够创建样本
            if len(stock_data) > 12:
                X, y = create_dataset(stock_data, window_size)
                if len(X) > 0:
                    all_X.append(X)
                    all_y.append(y)

    # 合并所有数据
    all_X = np.vstack(all_X)
    all_y = np.concatenate(all_y)

    return all_X, all_y


# 训练LightGBM模型
def train_lightgbm_model():
    """训练LightGBM模型"""
    logger.info("开始训练LightGBM模型")

    # 从配置获取模型参数
    model_params = {
        'boosting_type': config.get('model.params.boosting_type'),
        'objective': config.get('model.params.objective'),
        'num_leaves': config.get('model.params.num_leaves'),
        'learning_rate': config.get('model.params.learning_rate'),
        'feature_fraction': config.get('model.params.feature_fraction'),
        'bagging_fraction': config.get('model.params.bagging_fraction'),
        'bagging_freq': config.get('model.params.bagging_freq'),
        'verbose': -1
    }

    # 从配置获取训练参数
    early_stopping_rounds = config.get('model.training.early_stopping_rounds')
    train_ratio = config.get('model.training.train_ratio')
    val_ratio = config.get('model.training.val_ratio')
    processed_data_dir = config.get('data.processed_data_dir')

    # 加载数据
    X, y = load_all_data(processed_data_dir)
    # 记录训练参数
    logger.debug(f"训练集形状: {X.shape}, 验证集形状: {X.shape}")

    # 按时间划分数据集
    # 假设数据是按时间顺序的，前70%为训练集，中间15%为验证集，后15%为测试集
    train_size = int(train_ratio * len(X))
    val_size = int(val_ratio * len(X))

    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:train_size + val_size], y[train_size:train_size + val_size]
    X_test, y_test = X[train_size + val_size:], y[train_size + val_size:]

    # 创建LightGBM数据集
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    # 创建回调函数列表
    callbacks = [
        early_stopping(stopping_rounds=early_stopping_rounds),  # 在这里设置早停轮数
        log_evaluation(period=10)  # 每10轮输出一次评估结果
    ]

    # 训练模型
    model = lgb.train(
        model_params,
        train_data,
        num_boost_round=1000,
        valid_sets=[val_data],
        valid_names=['validation'],
        callbacks=callbacks,  # 传入回调函数
        verbose_eval=10  # 每10轮输出一次进度信息
                      )

    # 在测试集上评估模型
    y_pred = model.predict(X_test)
    y_pred_binary = [1 if p > 0.5 else 0 for p in y_pred]

    accuracy = accuracy_score(y_test, y_pred_binary)
    auc = roc_auc_score(y_test, y_pred)

    logger.info(f"模型训练完成，验证集准确率: {accuracy:.4f}")
    logger.info(f"模型训练完成，测试集AUC: {auc:.4f}")

    # 保存模型
    model.save_model('stock_prediction_model.txt')
    logger.info("模型已保存为 'stock_prediction_model.txt'")

    return model

