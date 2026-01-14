from data_generator import generate_daily_data, generate_today_data, load_test_set
from tools import DataProcessor, FeatureEngineer, PredictionHelper
from llm_interface import LLMFactory
from datetime import datetime, timedelta
import pandas as pd

class ToxicityPredictionAgent:
    """总进水毒性预测Agent"""
    
    def __init__(self, llm_type: str = "mock", **llm_kwargs):
        """初始化Agent"""
        # 初始化组件
        self.llm = LLMFactory.get_llm(llm_type, **llm_kwargs)
        self.data_processor = DataProcessor()
        self.feature_engineer = FeatureEngineer()
        self.prediction_helper = PredictionHelper()
        
        # 历史数据
        self.historical_data = None
        
        # 初始化历史数据
        self._initialize_historical_data()
    
    def _initialize_historical_data(self):
        """初始化历史数据"""
        # 生成最近90天的历史数据
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=89)
        self.historical_data = generate_daily_data(start_date, days=90)
        
        # 处理历史数据
        self.historical_data = self.data_processor.clean_data(self.historical_data)
        self.historical_data = self.feature_engineer.add_temporal_features(self.historical_data)
        self.historical_data = self.feature_engineer.add_interaction_features(
            self.historical_data, [('ammonia_n', 'nitrate_n'), ('temperature', 'rainfall')]
        )
        self.historical_data = self.feature_engineer.add_statistical_features(self.historical_data)
    
    def predict_today_toxicity(self, input_data: dict = None) -> dict:
        """预测今天的总进水毒性"""
        # 获取今天的数据
        if input_data is None:
            today_data = generate_today_data()
        else:
            today_data = input_data
        
        # 准备历史统计信息
        historical_stats = self.prediction_helper.calculate_statistics(self.historical_data, ['toxicity'])
        
        # 格式化数据用于LLM
        llm_prompt = self.prediction_helper.format_for_llm(today_data, historical_stats)
        
        # 调用LLM进行预测
        llm_result = self.llm.predict(llm_prompt)
        
        # 生成完整报告
        report = self.prediction_helper.generate_prediction_report(
            llm_result['predicted_toxicity'],
            today_data,
            self.historical_data
        )
        
        # 添加LLM的解释和置信度
        report['llm_explanation'] = llm_result.get('explanation', '')
        report['confidence'] = llm_result.get('confidence', 0.85)
        
        # 更新历史数据
        self._update_historical_data(today_data, report['predicted_toxicity'])
        
        return report
    
    def _update_historical_data(self, today_data, predicted_toxicity):
        """更新历史数据"""
        # 创建新的历史记录
        new_record = {
            'date': today_data['date'],
            'temperature': today_data['temperature'],
            'humidity': today_data['humidity'],
            'rainfall': today_data['rainfall'],
            'ammonia_n': today_data['ammonia_n'],
            'nitrate_n': today_data['nitrate_n'],
            'ph': today_data['ph'],
            'toxicity': predicted_toxicity
        }
        
        # 转换为DataFrame并添加到历史数据
        new_df = pd.DataFrame([new_record])
        self.historical_data = pd.concat([self.historical_data, new_df], ignore_index=True)
        
        # 保持历史数据为最近90天
        if len(self.historical_data) > 90:
            self.historical_data = self.historical_data.tail(90)
    
    def batch_predict(self, start_date, end_date) -> pd.DataFrame:
        """批量预测指定日期范围的毒性"""
        # 生成日期范围
        date_range = pd.date_range(start=start_date, end=end_date)
        
        results = []
        
        for date in date_range:
            # 生成该日期的数据
            date_data = generate_daily_data(date.date(), days=1).iloc[0].to_dict()
            
            # 预测毒性
            report = self.predict_today_toxicity(date_data)
            
            # 保存结果
            results.append({
                'date': date.date(),
                'predicted_toxicity': report['predicted_toxicity'],
                'toxicity_level': report['toxicity_level'],
                'confidence': report['confidence']
            })
        
        return pd.DataFrame(results)
    
    def analyze_trends(self) -> dict:
        """分析毒性趋势"""
        # 计算移动平均
        self.historical_data['toxicity_ma7'] = self.historical_data['toxicity'].rolling(window=7).mean()
        
        # 计算趋势
        recent_trend = self.historical_data['toxicity_ma7'].iloc[-1] - self.historical_data['toxicity_ma7'].iloc[-8]
        
        if recent_trend > 1:
            trend_status = "上升"
        elif recent_trend < -1:
            trend_status = "下降"
        else:
            trend_status = "稳定"
        
        # 找出相关性最高的因素
        corr_matrix = self.historical_data[['temperature', 'humidity', 'rainfall', 'ammonia_n', 'nitrate_n', 'ph', 'toxicity']].corr()
        toxicity_corr = corr_matrix['toxicity'].drop('toxicity')
        most_correlated = toxicity_corr.abs().idxmax()
        correlation_value = toxicity_corr[most_correlated]
        
        return {
            'trend_status': trend_status,
            'trend_magnitude': float(recent_trend),
            'most_correlated_factor': most_correlated,
            'correlation_value': float(correlation_value),
            'recent_avg_toxicity': float(self.historical_data['toxicity'].tail(7).mean()),
            'historical_avg_toxicity': float(self.historical_data['toxicity'].mean())
        }
    
    def test_set_predict(self, filename="test_set.csv") -> pd.DataFrame:
        """从测试集文件预测毒性"""
        # 加载测试集
        test_data = load_test_set(filename)
        
        # 准备历史统计信息
        historical_stats = self.prediction_helper.calculate_statistics(self.historical_data, ['toxicity'])
        
        # 预测结果列表
        predictions = []
        
        print(f"开始预测测试集（{len(test_data)}条记录）...")
        
        # 遍历测试集进行预测
        for index, row in test_data.iterrows():
            # 转换为字典格式
            today_data = row.to_dict()
            
            # 格式化数据用于LLM
            llm_prompt = self.prediction_helper.format_for_llm(today_data, historical_stats)
            
            # 调用LLM进行预测
            llm_result = self.llm.predict(llm_prompt)
            
            # 生成预测报告
            report = self.prediction_helper.generate_prediction_report(
                llm_result['predicted_toxicity'],
                today_data,
                self.historical_data
            )
            
            # 添加额外信息
            report['llm_explanation'] = llm_result.get('explanation', '')
            report['confidence'] = llm_result.get('confidence', 0.85)
            report['actual_toxicity'] = today_data.get('toxicity', None)
            
            # 保存结果
            predictions.append({
                'date': today_data['date'],
                'predicted_toxicity': report['predicted_toxicity'],
                'actual_toxicity': report['actual_toxicity'],
                'toxicity_level': report['toxicity_level'],
                'confidence': report['confidence'],
                'temperature': today_data['temperature'],
                'humidity': today_data['humidity'],
                'rainfall': today_data['rainfall'],
                'ammonia_n': today_data['ammonia_n'],
                'nitrate_n': today_data['nitrate_n'],
                'ph': today_data['ph']
            })
            
            # 每10条记录显示进度
            if (index + 1) % 10 == 0 or (index + 1) == len(test_data):
                print(f"   已完成 {index + 1}/{len(test_data)} 条记录")
        
        # 转换为DataFrame
        results_df = pd.DataFrame(predictions)
        
        # 保存预测结果
        results_filename = f"prediction_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        results_df.to_csv(results_filename, index=False, encoding="utf-8")
        
        print(f"\n预测结果已保存：{results_filename}")
        
        # 计算准确率指标
        if 'actual_toxicity' in results_df.columns and not results_df['actual_toxicity'].isna().all():
            from sklearn.metrics import mean_squared_error, r2_score
            
            # 过滤掉没有实际值的记录
            valid_results = results_df.dropna(subset=['actual_toxicity'])
            
            if len(valid_results) > 0:
                mse = mean_squared_error(valid_results['actual_toxicity'], valid_results['predicted_toxicity'])
                rmse = mse ** 0.5
                r2 = r2_score(valid_results['actual_toxicity'], valid_results['predicted_toxicity'])
                
                print(f"\n预测指标：")
                print(f"   RMSE: {rmse:.2f}")
                print(f"   R²: {r2:.2f}")
                print(f"   预测样本数: {len(valid_results)}")
        
        return results_df

if __name__ == "__main__":
    import argparse
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="总进水毒性预测Agent")
    parser.add_argument("--llm", type=str, default="mock", choices=["mock", "openai", "qwen"], help="LLM类型")
    parser.add_argument("--model_path", type=str, default="./Qwen2.5-0.5B-Instruct", help="Qwen模型路径")
    parser.add_argument("--test", action="store_true", help="使用测试集进行预测")
    parser.add_argument("--test_file", type=str, default="test_set.csv", help="测试集文件名")
    parser.add_argument("--generate_test", action="store_true", help="生成新的测试集")
    
    args = parser.parse_args()
    
    # 如果需要生成测试集
    if args.generate_test:
        from data_generator import generate_test_set
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=30)  # 生成最近30天的测试集
        generate_test_set(start_date, end_date, filename=args.test_file)
    
    # 创建Agent实例
    if args.llm == "qwen":
        agent = ToxicityPredictionAgent(llm_type="qwen", model_path=args.model_path)
    else:
        agent = ToxicityPredictionAgent(llm_type=args.llm)
    
    # 如果使用测试集预测
    if args.test:
        print("\n=== 开始测试集预测 ===")
        results = agent.test_set_predict(filename=args.test_file)
        
        print("\n=== 预测结果摘要 ===")
        print(f"测试集大小：{len(results)}")
        if 'actual_toxicity' in results.columns and not results['actual_toxicity'].isna().all():
            valid_results = results.dropna(subset=['actual_toxicity'])
            from sklearn.metrics import mean_squared_error, r2_score
            rmse = mean_squared_error(valid_results['actual_toxicity'], valid_results['predicted_toxicity']) ** 0.5
            r2 = r2_score(valid_results['actual_toxicity'], valid_results['predicted_toxicity'])
            print(f"RMSE：{rmse:.2f}")
            print(f"R²：{r2:.2f}")
    else:
        # 预测今天的毒性
        print("\n=== 今天的总进水毒性预测 ===")
        report = agent.predict_today_toxicity()
        
        # 打印预测结果
        print(f"预测日期：{report['prediction_date']}")
        print(f"预测毒性：{report['predicted_toxicity']:.2f}")
        print(f"毒性等级：{report['toxicity_level']}")
        print(f"置信度：{report['confidence']:.2f}")
        print(f"历史平均毒性：{report['historical_context']['mean_toxicity']:.2f}")
        
        # 打印建议
        print("\n=== 建议 ===")
        for recommendation in report['recommendations']:
            print(f"- {recommendation}")
        
        # 分析趋势
        print("\n=== 毒性趋势分析 ===")
        trends = agent.analyze_trends()
        print(f"近期趋势：{trends['trend_status']}（变化幅度：{trends['trend_magnitude']:.2f}）")
        print(f"相关性最高的因素：{trends['most_correlated_factor']}（相关系数：{trends['correlation_value']:.2f}）")
        print(f"最近7天平均毒性：{trends['recent_avg_toxicity']:.2f}")
        print(f"历史平均毒性：{trends['historical_avg_toxicity']:.2f}")