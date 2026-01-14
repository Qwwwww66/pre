import openai
import numpy as np
import os
from typing import Dict, Optional
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class LLMInterface:
    """LLM接口基类"""
    
    def predict(self, prompt: str) -> Dict:
        """预测毒性"""
        raise NotImplementedError

class MockLLM(LLMInterface):
    """模拟LLM实现"""
    
    def predict(self, prompt: str) -> Dict:
        """模拟LLM预测"""
        # 从提示中提取关键数据
        import re
        
        # 提取数值
        temp_match = re.search(r'温度：([\d.]+)°C', prompt)
        humidity_match = re.search(r'湿度：([\d.]+)%', prompt)
        rainfall_match = re.search(r'降雨量：([\d.]+)mm', prompt)
        ammonia_match = re.search(r'总进水氨氮：([\d.]+)mg/L', prompt)
        nitrate_match = re.search(r'总进水硝氮：([\d.]+)mg/L', prompt)
        ph_match = re.search(r'总进水PH：([\d.]+)', prompt)
        
        # 模拟基于这些参数的预测
        if all([temp_match, humidity_match, rainfall_match, ammonia_match, nitrate_match, ph_match]):
            temp = float(temp_match.group(1))
            humidity = float(humidity_match.group(1))
            rainfall = float(rainfall_match.group(1))
            ammonia = float(ammonia_match.group(1))
            nitrate = float(nitrate_match.group(1))
            ph = float(ph_match.group(1))
            
            # 基于简单模型生成毒性预测
            toxicity = 0.1 * temp + 0.05 * ammonia + 0.08 * nitrate + 0.5 * (ph - 7.5) + np.random.normal(0, 1.5)
            toxicity = max(toxicity, 0)
        else:
            # 如果无法提取参数，生成随机预测
            toxicity = np.random.uniform(0, 15)
        
        # 生成置信度
        confidence = np.random.uniform(0.7, 0.95)
        
        return {
            'predicted_toxicity': float(toxicity),
            'confidence': float(confidence),
            'explanation': f"基于提供的天气和水质参数，预测总进水毒性为{toxicity:.2f}。",
            'raw_response': f"预测结果：{toxicity:.2f}，置信度：{confidence:.2f}"
        }

class OpenAILLM(LLMInterface):
    """OpenAI LLM实现"""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-3.5-turbo"):
        """初始化"""
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model
        
        if not self.api_key:
            raise ValueError("OpenAI API密钥未提供")
        
        openai.api_key = self.api_key
    
    def predict(self, prompt: str) -> Dict:
        """使用OpenAI API预测"""
        # 构建系统提示
        system_prompt = """
你是一个水质毒性预测专家。请基于提供的天气和水质参数，预测总进水毒性水平。

请以JSON格式返回结果，包含以下字段：
- predicted_toxicity: 预测的毒性数值
- confidence: 预测的置信度（0-1之间）
- explanation: 预测的解释和依据
- factors: 影响预测结果的主要因素
"""
        
        try:
            response = openai.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}
            )
            
            # 解析响应
            result = response.choices[0].message.content
            import json
            return json.loads(result)
            
        except Exception as e:
            # 如果API调用失败，返回模拟结果
            print(f"OpenAI API调用失败，使用模拟结果：{e}")
            mock_llm = MockLLM()
            return mock_llm.predict(prompt)

class QwenLLM(LLMInterface):
    """Qwen本地模型实现"""
    
    def __init__(self, model_path: str = "./Qwen2.5-0.5B-Instruct", **kwargs):
        """初始化Qwen模型"""
        super().__init__()
        
        # 加载模型和tokenizer
        print(f"正在加载Qwen模型：{model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
            **kwargs
        )
        
        # 启用评估模式
        self.model.eval()
        
        print("Qwen模型加载完成！")
    
    def predict(self, prompt: str) -> Dict:
        """使用Qwen模型预测"""
        # 构建系统提示
        system_prompt = """
你是一个水质毒性预测专家。请基于提供的天气和水质参数，预测总进水毒性水平。

请以JSON格式返回结果，包含以下字段：
- predicted_toxicity: 预测的毒性数值
- confidence: 预测的置信度（0-1之间）
- explanation: 预测的解释和依据
- factors: 影响预测结果的主要因素
"""
        
        # 构建完整的提示
        full_prompt = f"<system>{system_prompt}</system><user>{prompt}</user><assistant>"
        
        try:
            # 生成响应
            with torch.no_grad():
                response = self.model.generate(
                    **self.tokenizer(full_prompt, return_tensors="pt").to(self.model.device),
                    max_new_tokens=512,
                    temperature=0.7,
                    top_p=0.95,
                    repetition_penalty=1.0,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # 解析响应
            response_text = self.tokenizer.decode(response[0], skip_special_tokens=True)
            
            # 提取助手的响应部分
            assistant_response = response_text.split("<assistant>")[-1].strip()
            
            # 解析JSON
            import json
            result = json.loads(assistant_response)
            
            return result
            
        except Exception as e:
            # 如果模型调用失败，返回模拟结果
            print(f"Qwen模型调用失败，使用模拟结果：{e}")
            mock_llm = MockLLM()
            return mock_llm.predict(prompt)

class LLMFactory:
    """LLM工厂类"""
    
    @staticmethod
    def get_llm(type: str = "mock", **kwargs) -> LLMInterface:
        """获取LLM实例"""
        if type == "openai":
            return OpenAILLM(**kwargs)
        elif type == "mock":
            return MockLLM()
        elif type == "qwen":
            return QwenLLM(**kwargs)
        else:
            raise ValueError(f"不支持的LLM类型：{type}")