import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_daily_data(start_date, days=30):
    """生成指定天数的每日数据"""
    dates = [start_date + timedelta(days=i) for i in range(days)]
    
    # 天气数据
    temperature = np.random.normal(25, 5, days)
    humidity = np.random.normal(70, 10, days)
    rainfall = np.random.exponential(5, days)
    
    # 水质数据
    ammonia_n = np.random.normal(25, 8, days)
    nitrate_n = np.random.normal(15, 5, days)
    ph = np.random.normal(7.5, 0.5, days)
    
    # 生成毒性数据（基于其他参数的简单模型）
    toxicity = 0.1 * temperature + 0.05 * ammonia_n + 0.08 * nitrate_n + 0.5 * (ph - 7.5) + np.random.normal(0, 2, days)
    toxicity = np.maximum(toxicity, 0)  # 毒性不能为负
    
    # 组装数据
    data = pd.DataFrame({
        'date': dates,
        'temperature': temperature,
        'humidity': humidity,
        'rainfall': rainfall,
        'ammonia_n': ammonia_n,
        'nitrate_n': nitrate_n,
        'ph': ph,
        'toxicity': toxicity
    })
    
    return data

def generate_today_data():
    """生成今天的数据"""
    today = datetime.now().date()
    data = generate_daily_data(today, days=1)
    return data.iloc[0].to_dict()

def generate_test_set(start_date, end_date, filename="test_set.csv"):
    """生成测试集并保存到文件"""
    # 计算天数
    days = (end_date - start_date).days + 1
    
    # 生成数据
    data = generate_daily_data(start_date, days=days)
    
    # 保存到CSV文件
    data.to_csv(filename, index=False, encoding="utf-8")
    
    print(f"测试集已生成：{filename}")
    print(f"包含 {len(data)} 条记录")
    
    return data

def load_test_set(filename="test_set.csv"):
    """从文件加载测试集"""
    data = pd.read_csv(filename, parse_dates=['date'])
    print(f"测试集已加载：{filename}")
    print(f"包含 {len(data)} 条记录")
    return data

if __name__ == "__main__":
    # 生成最近30天的数据
    start_date = datetime.now().date() - timedelta(days=29)
    data = generate_daily_data(start_date)
    print("生成的30天数据样本：")
    print(data.head())
    
    # 生成今天的数据
    today_data = generate_today_data()
    print("\n今天的数据：")
    print(today_data)