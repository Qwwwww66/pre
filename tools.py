import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from datetime import datetime

class DataProcessor:
    """数据处理工具"""
    
    @staticmethod
    def clean_data(data):
        """清洗数据"""
        # 去除异常值（使用3σ原则）
        for col in data.select_dtypes(include=[np.number]).columns:
            mean = data[col].mean()
            std = data[col].std()
            data = data[(data[col] >= mean - 3*std) & (data[col] <= mean + 3*std)]
        
        # 填充缺失值（修复警告）
        data = data.ffill().bfill()
        
        return data
    
    @staticmethod
    def normalize_data(data, columns):
        """归一化数据"""
        scaler = StandardScaler()
        data[columns] = scaler.fit_transform(data[columns])
        return data, scaler
    
    @staticmethod
    def split_features_target(data, features, target):
        """分割特征和目标变量"""
        X = data[features]
        y = data[target]
        return X, y

class FeatureEngineer:
    """特征工程工具"""
    
    @staticmethod
    def add_temporal_features(data):
        """添加时间特征"""
        # 确保date列是datetime类型
        data['date'] = pd.to_datetime(data['date'])
        
        data['day_of_week'] = data['date'].dt.dayofweek
        data['month'] = data['date'].dt.month
        data['is_weekend'] = data['day_of_week'].isin([5, 6]).astype(int)
        return data
    
    @staticmethod
    def add_interaction_features(data, feature_pairs):
        """添加交互特征"""
        for col1, col2 in feature_pairs:
            new_col = f"{col1}_x_{col2}"
            data[new_col] = data[col1] * data[col2]
        return data
    
    @staticmethod
    def add_statistical_features(data, window=7):
        """添加统计特征"""
        for col in ['temperature', 'humidity', 'rainfall', 'ammonia_n', 'nitrate_n', 'ph']:
            data[f'{col}_rolling_mean'] = data[col].rolling(window=window).mean()
            data[f'{col}_rolling_std'] = data[col].rolling(window=window).std()
        return data

class PredictionHelper:
    """预测辅助工具"""
    
    @staticmethod
    def calculate_statistics(data, columns):
        """计算统计量"""
        stats = {}
        for col in columns:
            stats[col] = {
                'mean': data[col].mean(),
                'std': data[col].std(),
                'min': data[col].min(),
                'max': data[col].max(),
                'median': data[col].median()
            }
        return stats
    
    @staticmethod
    def generate_prediction_report(prediction, today_data, historical_data):
        """生成预测报告"""
        # 计算历史统计信息
        historical_stats = PredictionHelper.calculate_statistics(historical_data, ['toxicity'])
        
        # 确定预测结果的等级
        if prediction < historical_stats['toxicity']['mean'] - historical_stats['toxicity']['std']:
            level = "低"
        elif prediction < historical_stats['toxicity']['mean'] + historical_stats['toxicity']['std']:
            level = "中"
        else:
            level = "高"
        
        # 生成报告
        report = {
            'prediction_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'today_data': today_data,
            'predicted_toxicity': float(prediction),
            'toxicity_level': level,
            'historical_context': {
                'mean_toxicity': float(historical_stats['toxicity']['mean']),
                'std_toxicity': float(historical_stats['toxicity']['std']),
                'max_toxicity': float(historical_stats['toxicity']['max']),
                'min_toxicity': float(historical_stats['toxicity']['min'])
            },
            'recommendations': PredictionHelper.generate_recommendations(level, today_data)
        }
        
        return report
    
    @staticmethod
    def generate_recommendations(level, today_data):
        """生成建议"""
        recommendations = []
        
        if level == "高":
            recommendations.append("⚠️ 警告：预测毒性水平较高，请加强监测频率")
            recommendations.append("建议增加处理药剂投加量")
            recommendations.append("考虑调整处理工艺参数")
        elif level == "中":
            recommendations.append("✅ 预测毒性水平中等，保持常规监测")
            recommendations.append("关注天气和水质变化趋势")
        else:
            recommendations.append("😊 预测毒性水平较低，继续保持现有运行状态")
        
        # 基于具体参数的建议
        if today_data['ammonia_n'] > 30:
            recommendations.append("氨氮浓度较高，建议检查进水来源")
        if today_data['ph'] < 6.5 or today_data['ph'] > 8.5:
            recommendations.append("PH值偏离正常范围，建议调节进水PH")
        
        return recommendations
    
    @staticmethod
    def format_for_llm(data, historical_stats=None):
        """格式化数据以便LLM处理"""
        prompt = f"""
以下是今天的水质和天气数据：
- 温度：{data['temperature']:.2f}°C
- 湿度：{data['humidity']:.2f}%
- 降雨量：{data['rainfall']:.2f}mm
- 总进水氨氮：{data['ammonia_n']:.2f}mg/L
- 总进水硝氮：{data['nitrate_n']:.2f}mg/L
- 总进水PH：{data['ph']:.2f}
        """
        
        if historical_stats:
            prompt += f"""

历史毒性数据统计：
- 平均毒性：{historical_stats['toxicity']['mean']:.2f}
- 毒性标准差：{historical_stats['toxicity']['std']:.2f}
- 最大毒性：{historical_stats['toxicity']['max']:.2f}
- 最小毒性：{historical_stats['toxicity']['min']:.2f}
        """
        
        prompt += "\n请根据这些数据预测今天的总进水毒性水平，并提供相关建议。"
        
        return prompt