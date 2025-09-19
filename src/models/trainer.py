import lightgbm as lgb
from lightgbm import early_stopping, log_evaluation
import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from typing import Union, List

from models.model_version_manager import ModelVersionManager
from src.utils.config_loader import config
from src.utils.log_setup import setup_logger

logger = setup_logger('model_trainer')

processed_data_dir = config.get('data.processed_data_dir')


# 创建训练数据集
def create_dataset(stock_data, window_size=10):
    """
    创建训练数据集，并返回特征矩阵、标签数组以及特征名称列表。

    Args:
        stock_data (pd.DataFrame): 包含技术指标的股票数据
        window_size (int): 时间窗口大小，默认为10天

    Returns:
        X (np.array): 特征矩阵
        y (np.array): 标签数组
        feature_names (list): 与X的列对应的特征名称列表
    """
    X, y = [], []
    feature_names = []  # 此列表将记录最终每个特征的名称
    individual_feature_names = []  # 记录单日特征名（模板）

    # 首先，构建一个“模板”，定义每一天要提取哪些特征及其名称
    # 这将避免在循环中重复判断配置，确保名称顺序与X中特征顺序完全一致
    indicators_to_extract = []

    # 根据配置，决定每一天要提取哪些指标
    if config.get('features.technical_indicators.rsi.enabled', True):
        indicators_to_extract.append(('rsi', 'RSI'))
    if config.get('features.technical_indicators.macd.enabled', True):
        indicators_to_extract.append(('macd', 'MACD'))
    if config.get('features.technical_indicators.volume_ratio.enabled', True):
        indicators_to_extract.append(('volume_ratio', 'VolumeRatio'))
    if config.get('features.technical_indicators.kdj.k_enabled', True):
        indicators_to_extract.append(('k', 'KDJ_K'))
    if config.get('features.technical_indicators.kdj.d_enabled', True):
        indicators_to_extract.append(('d', 'KDJ_D'))
    if config.get('features.technical_indicators.kdj.j_enabled', True):
        indicators_to_extract.append(('j', 'KDJ_J'))
    if config.get('features.technical_indicators.turnover_rate.enabled', True):  # 新增换手率
        indicators_to_extract.append(('turnover_rate', 'TurnoverRate'))
    if config.get('features.technical_indicators.turnover_rate_f.enabled', False):  # 自由流通股换手率，默认关闭
        indicators_to_extract.append(('turnover_rate_f', 'TurnoverRateFreeFloat'))
    if config.get('features.technical_indicators.turnover_ma_short.enabled', True):
        indicators_to_extract.append(('turnover_ma_5', 'Turnover_MA_5'))  # 5日移动平均
    if config.get('features.technical_indicators.turnover_ma_long.enabled', True):
        indicators_to_extract.append(('turnover_ma_20', 'Turnover_MA_20'))  # 20日移动平均
    if config.get('features.technical_indicators.turnover_volatility.enabled', True):
        indicators_to_extract.append(('turnover_volatility_20', 'Turnover_Volatility_20'))  # 20日波动率


    # 根据“模板”和窗口大小，生成最终的特征名称列表
    # 特征顺序为: [Day1_RSI, Day1_MACD, ..., Day2_RSI, Day2_MACD, ...]
    for day in range(window_size):
        for indicator_code, indicator_name in indicators_to_extract:
            individual_feature_names.append((indicator_code, f"Day{day + 1}_{indicator_name}"))
            feature_names.append(f"Day{day + 1}_{indicator_name}")  # 这是最终返回的名称列表

    # 如果没有任何特征被启用，记录警告并返回空数组
    if not indicators_to_extract:
        logger.warning("所有技术指标均被禁用，无法创建特征。")
        return np.array([]), np.array([]), []

    # 现在循环处理每个时间窗口
    for i in range(len(stock_data) - window_size - 2):
        window_data = stock_data.iloc[i:i + window_size]
        features = []

        # 对于窗口中的每一天
        for j in range(window_size):
            day_data = window_data.iloc[j]
            # 按照预先定义的“模板”顺序提取特征值
            for indicator_code, _ in indicators_to_extract:
                features.append(day_data[indicator_code])  # 确保顺序与feature_names一致

        # 计算标签（你的原有逻辑）
        price_today = stock_data.iloc[i + window_size]['close']
        price_future = stock_data.iloc[i + window_size + 2]['close']
        price_change = (price_future - price_today) / price_today
        label = 1 if price_change > 0.03 else 0

        X.append(features)
        y.append(label)

    return np.array(X), np.array(y), feature_names


def load_all_data(data_path: str, market_types: Union[str, List[str]] = 'all') -> tuple:
    """
    加载指定市场类型的股票数据并创建训练集

    Parameters:
        data_path (str): 存储股票pkl文件的路径
        market_types (Union[str, List[str]]): 市场类型，可以是字符串如 'all'，或市场类型列表如 ['sh_main', 'star']

    Returns:
        all_X (np.array): 特征数据
        all_y (np.array): 标签数据
        feature_names (list): 特征名称列表
    """
    market_prefixes = config.get('market_prefixes')
    all_X, all_y = [], []
    feature_names_list = []
    window_size = config.get('model.training.window_size')  # 从配置获取窗口大小

    # 获取所有pkl文件
    stock_files = [f for f in os.listdir(data_path) if f.endswith('.pkl')]

    # 处理市场类型参数
    if market_types == 'all':
        selected_files = stock_files
    else:
        if isinstance(market_types, str):
            market_types = [market_types]  # 转换为列表
        prefixes = []
        selected_files = []
        for market in market_types:
            prefixes.extend(market_prefixes[market])
            for file in stock_files:
                code = os.path.splitext(file)[0]  # 获取不带后缀的文件名（股票代码）
                for prefix in prefixes:
                    if code.startswith(prefix):
                        selected_files.append(file)
                        break

    logger.info(f"正在加载 {market_types} 市场的数据，共 {len(selected_files)} 个文件")

    # 逐个加载文件数据
    for file in selected_files:
        try:
            with open(os.path.join(data_path, file), 'rb') as f:
                stock_data = pickle.load(f)

            # 创建数据集
            if len(stock_data) > window_size:
                X, y, feats = create_dataset(stock_data, window_size)
                if len(X) > 0:
                    all_X.append(X)
                    all_y.append(y)
                    feature_names_list.append(feats)
        except Exception as e:
            logger.error(f"加载文件 {file} 时出错: {e}")
            continue

    # 检查是否成功加载数据
    if not all_X:
        logger.error(f"没有加载到 {market_types} 市场的任何有效数据。")
        return np.array([]), np.array([]), []

    # 合并所有数据
    all_X = np.vstack(all_X)
    all_y = np.concatenate(all_y)

    # 检查特征名称一致性
    if feature_names_list:
        first_feats = feature_names_list[0]
        for feats in feature_names_list[1:]:
            if feats != first_feats:
                logger.warning("不同股票的特征名称不一致，使用第一个股票的特征名称。")
                break
        feature_names = first_feats
    else:
        feature_names = []

    logger.info(f"成功加载 {market_types} 市场数据: 特征形状 {all_X.shape}, 标签形状 {all_y.shape}")
    return all_X, all_y, feature_names


# 训练LightGBM模型
def train_lightgbm_model():
    """训练LightGBM模型"""
    logger.info("开始训练LightGBM模型")

    # 从配置获取模型参数
    model_params = {
        # 'device': config.get('model.params.gpu'),
        'num_threads': config.get('model.params.num_threads'),
        'tree_learner': config.get('model.params.tree_learner'),
        'max_bin': config.get('model.params.max_bin'),
        'boosting_type': config.get('model.params.boosting_type'),
        'objective': config.get('model.params.objective'),
        'num_leaves': config.get('model.params.num_leaves'),
        'min_data_in_leaf': config.get('model.params.min_data_in_leaf'),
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
    selected_markets = config.get('model.selected_markets', 'all')

    # 加载数据（现在返回三个值）
    X, y, feature_names = load_all_data(processed_data_dir, market_types=selected_markets)

    # 检查数据是否有效
    if len(X) == 0:
        logger.error("没有加载到任何数据，无法训练模型。")
        return None

    # 如果feature_names为空，生成默认名称
    if not feature_names:
        logger.warning("特征名称列表为空，生成默认特征名称。")
        feature_names = [f'feature_{i}' for i in range(X.shape[1])]

    logger.debug(f"训练集形状: {X.shape}, 特征数: {len(feature_names)}")

    # 按时间划分数据集
    train_size = int(train_ratio * len(X))
    val_size = int(val_ratio * len(X))

    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:train_size + val_size], y[train_size:train_size + val_size]
    X_test, y_test = X[train_size + val_size:], y[train_size + val_size:]

    # 创建LightGBM数据集（使用正确的特征名称）
    train_data = lgb.Dataset(X_train, label=y_train, feature_name=feature_names)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

    # 创建回调函数列表
    callbacks = [
        early_stopping(stopping_rounds=early_stopping_rounds),
        log_evaluation(period=10)
    ]

    # 训练模型
    model = lgb.train(
        model_params,
        train_data,
        num_boost_round=1000,
        valid_sets=[val_data],
        valid_names=['validation'],
        callbacks=callbacks
        # verbose_eval=10
    )

    # 在测试集上评估模型
    y_pred = model.predict(X_test)
    y_pred_binary = [1 if p > 0.5 else 0 for p in y_pred]

    accuracy = accuracy_score(y_test, y_pred_binary)
    auc = roc_auc_score(y_test, y_pred)

    logger.info(f"模型训练完成，测试集准确率: {accuracy:.4f}")
    logger.info(f"模型训练完成，测试集AUC: {auc:.4f}")

    # 训练完成后，创建版本管理器并保存
    version_manager = ModelVersionManager()

    # 定义评估指标（使用正确的feature_names）
    metrics = {
        "accuracy": float(accuracy),
        "auc": float(auc),
        "best_iteration": model.best_iteration,
        "feature_importance": dict(zip(feature_names, model.feature_importance().tolist()))
    }

    # 保存完整版本信息
    version_path = version_manager.save_model_version(
        model=model,
        metrics=metrics,
        processed_data_path=processed_data_dir
    )

    logger.info(f"模型版本已保存: {version_path}")

    # 记录Git版本信息
    git_info = version_manager.get_git_info()
    logger.info(f"Git版本信息: {git_info}")

    return model