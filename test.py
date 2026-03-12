# 导入pipeline工具
from transformers import pipeline

# 本地模型路径，修正了Windows路径问题
local_model_path = "D:/Desktop/AI/Qwen2.5-1.5B-Instruct"

# 加载本地模型，自动用你的RTX5070显卡运行
generator = pipeline(
    task="text-generation",
    model=local_model_path,  # 直接加载本地模型
    device_map="auto",
    torch_dtype="auto"
)

# 测试生成内容
result = generator("请给我写一段深度学习入门的介绍", max_length=300)
print("模型生成内容：", result[0]['generated_text'])