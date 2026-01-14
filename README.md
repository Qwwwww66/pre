# 总进水毒性预测Agent

基于LLM+工具的总进水毒性预测系统，支持本地Qwen模型调用和测试集功能。

## 项目简介

该系统是一个智能Agent，结合了大语言模型(LLM)和数据分析工具，用于预测污水处理厂的总进水毒性。系统支持：

- 本地Qwen模型调用（无需网络连接）
- 模拟LLM和OpenAI API（可选）
- 测试集生成和批量预测
- 毒性趋势分析
- 完整的预测报告生成

## 项目结构

```
毒性检测/
├── agent.py              # Agent核心类，整合所有组件
├── data_generator.py     # 数据生成和测试集管理
├── llm_interface.py      # LLM接口，支持Qwen、OpenAI、Mock
├── tools.py              # 工具函数集（数据处理、特征工程等）
├── test_agent.py         # 测试脚本
├── usage_example.py      # 使用示例
├── README.md             # 项目文档
├── Qwen2.5-0.5B-Instruct/  # 本地Qwen模型目录
└── test_set.csv          # 测试集文件（自动生成）
```

## 主要功能

### 1. 数据生成
- 生成模拟的每日天气数据（温度、湿度、降雨量）
- 模拟水质参数（氨氮、硝氮、PH值）
- 基于简单模型生成毒性数据

### 2. 测试集管理
- 生成指定日期范围的测试集
- 保存测试集到CSV文件
- 加载测试集进行批量预测

### 3. 毒性预测
- 今日毒性预测
- 测试集批量预测
- 支持多种LLM模型
- 生成包含毒性等级和建议的报告

### 4. 趋势分析
- 分析毒性变化趋势
- 计算与各参数的相关性
- 提供决策支持

## 安装说明

### 环境要求
- Python 3.8+
- PyTorch（支持CUDA更佳）

### 安装依赖

```bash
pip install pandas numpy torch transformers scikit-learn
```

### 模型准备

将Qwen模型下载并解压到项目根目录，确保目录结构如下：

```
毒性检测/
└── Qwen2.5-0.5B-Instruct/
    ├── config.json
    ├── generation_config.json
    ├── model.safetensors
    ├── tokenizer.json
    └── vocab.json
```

## 使用方法

### 命令行使用

#### 1. 生成测试集

生成最近30天的测试集：

```bash
python agent.py --generate_test
```

指定测试集文件名：

```bash
python agent.py --generate_test --test_file my_test_set.csv
```

#### 2. 预测今天的毒性

使用模拟LLM：

```bash
python agent.py
```

使用Qwen模型：

```bash
python agent.py --llm qwen
```

指定Qwen模型路径：

```bash
python agent.py --llm qwen --model_path ./custom_qwen_model
```

#### 3. 测试集预测

使用模拟LLM预测测试集：

```bash
python agent.py --test
```

使用Qwen模型预测测试集：

```bash
python agent.py --llm qwen --test
```

指定测试集文件：

```bash
python agent.py --llm qwen --test --test_file my_test_set.csv
```

### Python代码使用

#### 基本使用

```python
from agent import ToxicityPredictionAgent

# 创建Agent实例（使用Qwen模型）
agent = ToxicityPredictionAgent(
    llm_type="qwen",
    model_path="./Qwen2.5-0.5B-Instruct"
)

# 预测今天的毒性
report = agent.predict_today_toxicity()
print(f"预测毒性: {report['predicted_toxicity']:.2f}")
print(f"毒性等级: {report['toxicity_level']}")
print(f"建议: {report['recommendations'][0]}")
```

#### 测试集预测

```python
# 预测测试集
results = agent.test_set_predict(filename="test_set.csv")
print(f"测试集大小: {len(results)}")
print(f"预测结果已保存到CSV文件")
```

#### 趋势分析

```python
# 分析趋势
trends = agent.analyze_trends()
print(f"趋势状态: {trends['trend_status']}")
print(f"最相关因素: {trends['most_correlated_factor']}")
print(f"相关系数: {trends['correlation_value']:.2f}")
```

## 功能详解

### LLM模型支持

系统支持三种LLM模式：

1. **Qwen模型**：本地运行的Qwen模型，无需网络连接
2. **OpenAI**：调用OpenAI API（需要API密钥）
3. **Mock**：模拟LLM，用于测试和调试

### 预测报告

预测报告包含以下信息：

- 预测日期和时间
- 预测毒性数值
- 毒性等级（低、中、高）
- 置信度
- 历史毒性统计
- 具体建议

### 测试集功能

- 自动生成指定日期范围的测试数据
- 支持从CSV文件加载测试集
- 批量预测并保存结果
- 计算预测准确率指标（RMSE、R²）

## 配置参数

### 命令行参数

| 参数 | 说明 | 可选值 | 默认值 |
|------|------|--------|--------|
| --llm | LLM类型 | mock, openai, qwen | mock |
| --model_path | Qwen模型路径 | - | ./Qwen2.5-0.5B-Instruct |
| --test | 使用测试集预测 | - | False |
| --test_file | 测试集文件名 | - | test_set.csv |
| --generate_test | 生成新的测试集 | - | False |

### Agent参数

```python
ToxicityPredictionAgent(
    llm_type="qwen",          # LLM类型
    model_path="./qwen_model" # Qwen模型路径
)
```

## 依赖项

| 包名 | 用途 |
|------|------|
| pandas | 数据处理和分析 |
| numpy | 数值计算 |
| torch | 深度学习框架，支持Qwen模型 |
| transformers | 加载和使用预训练模型 |
| scikit-learn | 机器学习工具，用于评估 |

## 示例

查看`usage_example.py`文件获取完整的使用示例：

```bash
python usage_example.py
```

## 测试

运行测试脚本验证功能：

```bash
python test_agent.py
```

## 注意事项

1. 使用Qwen模型需要足够的内存（建议至少8GB GPU内存）
2. 首次运行Qwen模型会加载模型到内存，可能需要较长时间
3. 生成的测试数据为模拟数据，实际应用中应替换为真实数据
4. 预测结果仅供参考，实际操作请结合专业知识

## 许可证

[MIT License](LICENSE)
