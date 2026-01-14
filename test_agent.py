from agent import ToxicityPredictionAgent
from datetime import datetime, timedelta
from data_generator import generate_test_set, load_test_set

def test_agent():
    """测试Agent功能"""
    print("=== 开始测试总进水毒性预测Agent ===")
    
    # 创建Agent实例（使用模拟LLM）
    agent = ToxicityPredictionAgent(llm_type="mock")
    
    print("\n1. 测试今天的毒性预测功能")
    report = agent.predict_today_toxicity()
    
    # 验证预测结果
    assert 'predicted_toxicity' in report
    assert 'toxicity_level' in report
    assert 'confidence' in report
    assert 'recommendations' in report
    
    print(f"   ✓ 预测毒性：{report['predicted_toxicity']:.2f}")
    print(f"   ✓ 毒性等级：{report['toxicity_level']}")
    print(f"   ✓ 置信度：{report['confidence']:.2f}")
    print(f"   ✓ 生成了{len(report['recommendations'])}条建议")
    
    print("\n2. 测试批量预测功能")
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=6)
    batch_results = agent.batch_predict(start_date, end_date)
    
    assert len(batch_results) == 7
    assert all(col in batch_results.columns for col in ['date', 'predicted_toxicity', 'toxicity_level', 'confidence'])
    
    print(f"   ✓ 成功预测了{len(batch_results)}天的数据")
    print(f"   ✓ 预测结果包含所有必要字段")
    
    print("\n3. 测试趋势分析功能")
    trends = agent.analyze_trends()
    
    assert 'trend_status' in trends
    assert 'most_correlated_factor' in trends
    assert 'correlation_value' in trends
    
    print(f"   ✓ 趋势状态：{trends['trend_status']}")
    print(f"   ✓ 最相关因素：{trends['most_correlated_factor']}")
    print(f"   ✓ 相关系数：{trends['correlation_value']:.2f}")
    
    print("\n4. 测试历史数据管理")
    assert len(agent.historical_data) >= 90
    assert 'toxicity' in agent.historical_data.columns
    
    print(f"   ✓ 历史数据包含{len(agent.historical_data)}条记录")
    print(f"   ✓ 历史数据包含毒性字段")
    
    print("\n5. 测试测试集生成和加载功能")
    # 生成测试集
    test_end_date = datetime.now().date()
    test_start_date = test_end_date - timedelta(days=10)
    generate_test_set(test_start_date, test_end_date, filename="test_test_set.csv")
    
    # 加载测试集
    test_data = load_test_set(filename="test_test_set.csv")
    assert len(test_data) == 11  # 10天 + 1
    assert all(col in test_data.columns for col in ['date', 'temperature', 'humidity', 'rainfall', 'ammonia_n', 'nitrate_n', 'ph', 'toxicity'])
    
    print(f"   ✓ 成功生成并加载了测试集")
    print(f"   ✓ 测试集包含{len(test_data)}条记录")
    
    print("\n6. 测试测试集预测功能")
    results = agent.test_set_predict(filename="test_test_set.csv")
    
    assert len(results) == len(test_data)
    assert all(col in results.columns for col in ['date', 'predicted_toxicity', 'actual_toxicity', 'toxicity_level', 'confidence'])
    
    print(f"   ✓ 成功完成测试集预测")
    print(f"   ✓ 预测结果包含{len(results)}条记录")
    
    print("\n=== 所有测试通过！===\n")
    print("Agent功能验证完毕，您可以使用以下命令：")
    print("\n1. 生成测试集：")
    print("   python agent.py --generate_test")
    print("\n2. 使用模拟LLM预测今天的毒性：")
    print("   python agent.py")
    print("\n3. 使用Qwen模型预测今天的毒性：")
    print("   python agent.py --llm qwen")
    print("\n4. 使用测试集预测：")
    print("   python agent.py --test")
    print("\n5. 使用Qwen模型和测试集预测：")
    print("   python agent.py --llm qwen --test")
    print("\n6. 在Python脚本中导入使用：")
    print("   from agent import ToxicityPredictionAgent")
    print("   agent = ToxicityPredictionAgent(llm_type='qwen', model_path='./Qwen2.5-0.5B-Instruct')")
    print("   # 预测今天的毒性")
    print("   report = agent.predict_today_toxicity()")
    print("   # 从测试集预测")
    print("   results = agent.test_set_predict(filename='test_set.csv')")

if __name__ == "__main__":
    test_agent()