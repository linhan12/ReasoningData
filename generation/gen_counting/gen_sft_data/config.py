import os 
class Config:
    # 模型
    VLM_MODEL_PATH = "Qwen/Qwen3-VL-7B-Instruct"  # 描述用 7B,比 4B 描述质量更好
    DEVICE = "cuda"
    
    # 数据路径
    INPUT_METADATA = "/path/to/your/original_metadata.jsonl"
    OUTPUT_SFT_DATA = "/path/to/output/rebuilt_sft_data.jsonl"
    INTERMEDIATE_DESC = "/path/to/output/vlm_descriptions.jsonl"  # 中间结果,可断点续跑
    
    # 生成参数
    MAX_NEW_TOKENS = 300
    TEMPERATURE = 0.3  # 低温度,描述更稳定
    
    # CoT 长度控制
    MIN_COT_LENGTH = 500  # 字符
    
    # 批处理
    BATCH_SIZE = 8
    NUM_WORKERS = 4