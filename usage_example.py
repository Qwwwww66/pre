#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用示例：总进水毒性预测Agent

演示如何使用Qwen模型进行毒性预测以及测试集功能
"""

from agent import ToxicityPredictionAgent
from data_generator import generate_test_set
from datetime import datetime, timedelta


def main():
    """主函数"""
    print("=== 总进水毒性预测Agent使用示例 ===")
    
    # 生成测试集（最近15天）
    print("\n1. 生成测试集")
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=14)
    generate_test_set(start_date, end_date, filename="example_test_set.csv")
    
    # 创建Agent实例（使用Qwen模型）
    print("\n2. 创建Agent实例（使用Qwen模型）")
    try:
        agent = ToxicityPredictionAgent(
            llm_type="qwen",
            model_path="./Qwen2.5-0.5B-Instruct"
        )
        print("   ✓ 成功创建Qwen模型Agent")
    except Exception as e:
        print(f"   ✗ 创建Qwen模型Agent失败：{e}")
        print("   使用模拟LLM代替")
        agent = ToxicityPredictionAgent(llm_type="mock")
    
    # 预测今天的毒性
    print("\n3. 预测今天的总进水毒性")
    try:
        report = agent.predict_today_toxicity()
        print(f"   ✓ 预测日期：{report['prediction_date']}")
        print(f"   ✓ 预测毒性：{report['predicted_toxicity']:.2f}")
        print(f"   ✓ 毒性等级：{report['toxicity_level']}")
        print(f"   ✓ 置信度：{report['confidence']:.2f}")
        print(f"   ✓ 建议：{report['recommendations'][0]}")
    except Exception as e:
        print(f"   ✗ 预测失败：{e}")
    
    # 使用测试集预测
    print("\n4. 使用测试集进行预测")
    try:
        results = agent.test_set_predict(filename="example_test_set.csv")
        print(f"   ✓ 预测完成，结果已保存到CSV文件")
        print(f"   ✓ 测试集大小：{len(results)}")
        
        # 显示前3条结果
        print("\n   前3条预测结果：")
        for i in range(min(3, len(results))):
            row = results.iloc[i]
            print(f"   {i+1}. 日期：{row['date'].strftime('%Y-%m-%d')}，预测毒性：{row['predicted_toxicity']:.2f}，实际毒性：{row['actual_toxicity']:.2f}")
            
    except Exception as e:
        print(f"   ✗ 测试集预测失败：{e}")
    
    print("\n=== 使用示例结束 ===")


if __name__ == "__main__":
    main()