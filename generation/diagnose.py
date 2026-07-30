import os
import glob
from safetensors import safe_open
import hashlib

def diagnose_local_model(model_dir="/mnt/petrelfs/linhan/models/Qwen-Image"):
    """诊断本地模型文件"""
    
    if not os.path.exists(model_dir):
        print(f"目录不存在: {model_dir}")
        return
    
    print(f"开始诊断目录: {model_dir}")
    print("=" * 60)
    
    # 查找所有safetensors文件
    safetensor_files = glob.glob(os.path.join(model_dir, "**/*.safetensors"), recursive=True)
    
    if not safetensor_files:
        print("未找到.safetensors文件，检查目录结构")
        
        # 列出目录结构
        print("\n目录结构:")
        for root, dirs, files in os.walk(model_dir, topdown=True):
            level = root.replace(model_dir, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f'{indent}{os.path.basename(root)}/')
            subindent = ' ' * 2 * (level + 1)
            for file in files[:5]:  # 只显示前5个文件
                if file.endswith('.json') or file.endswith('.bin') or file.endswith('.safetensors'):
                    print(f'{subindent}{file}')
            if len(files) > 5:
                print(f'{subindent}... 还有 {len(files)-5} 个文件')
        return
    
    print(f"找到 {len(safetensor_files)} 个safetensors文件\n")
    
    # 按目录分组显示
    file_groups = {}
    for file_path in safetensor_files:
        rel_path = os.path.relpath(file_path, model_dir)
        dir_name = os.path.dirname(rel_path)
        file_name = os.path.basename(file_path)
        
        if dir_name not in file_groups:
            file_groups[dir_name] = []
        file_groups[dir_name].append((file_path, file_name))
    
    # 检查每个文件
    corrupted_files = []
    for dir_name, files in sorted(file_groups.items()):
        print(f"📁 目录: {dir_name if dir_name else '.'}")
        print("-" * 40)
        
        # 按文件名排序（分片文件会按数字排序）
        files.sort(key=lambda x: x[1])
        
        for file_path, file_name in files:
            try:
                # 获取文件信息
                file_size = os.path.getsize(file_path)
                size_mb = file_size / (1024 * 1024)
                
                # 计算文件哈希（前1MB，用于快速比较）
                hash_obj = hashlib.md5()
                with open(file_path, 'rb') as f:
                    chunk = f.read(min(file_size, 1024*1024))
                    hash_obj.update(chunk)
                file_hash = hash_obj.hexdigest()[:8]
                
                # 尝试打开文件
                with safe_open(file_path, framework="pt") as f:
                    tensor_count = len(f.keys())
                    status = "✅"
                    status_msg = f"正常 ({tensor_count}个张量)"
                    
                    # 显示部分key
                    sample_keys = list(f.keys())[:2] if tensor_count > 0 else []
                    key_info = f" [示例: {sample_keys}]" if sample_keys else ""
                    
                print(f"  {status} {file_name:40} {size_mb:7.2f} MB  {status_msg}{key_info}")
                
            except Exception as e:
                status = "❌"
                status_msg = f"损坏: {str(e)[:50]}"
                corrupted_files.append((file_path, str(e)))
                print(f"  {status} {file_name:40} {size_mb if 'file_size' in locals() else 'N/A':7} MB  {status_msg}")
        
        print()
    
    # 汇总报告
    print("=" * 60)
    print("📊 诊断报告:")
    print(f"  总文件数: {len(safetensor_files)}")
    print(f"  正常文件: {len(safetensor_files) - len(corrupted_files)}")
    print(f"  损坏文件: {len(corrupted_files)}")
    
    if corrupted_files:
        print("\n🔧 损坏文件列表及修复建议:")
        for i, (file_path, error_msg) in enumerate(corrupted_files, 1):
            print(f"\n{i}. {os.path.basename(file_path)}")
            print(f"   路径: {file_path}")
            print(f"   错误: {error_msg}")
            
            # 给出修复建议
            rel_path = os.path.relpath(file_path, model_dir)
            if "text_encoder" in rel_path:
                print(f"   组件: text_encoder")
            elif "unet" in rel_path:
                print(f"   组件: unet")
            elif "vae" in rel_path:
                print(f"   组件: vae")
            
            # 检查文件大小
            file_size = os.path.getsize(file_path) if os.path.exists(file_path) else 0
            print(f"   大小: {file_size / (1024*1024):.2f} MB")
            
            if file_size < 100 * 1024:  # 小于100KB可能是空文件
                print(f"   建议: 文件过小，可能是下载中断")
            elif "incomplete metadata" in error_msg:
                print(f"   建议: 元数据不完整，重新下载整个组件")
            else:
                print(f"   建议: 重新下载此文件")
            
            print(f"   修复命令:")
            print(f'   rm "{file_path}"')
            print(f'   # 然后重新下载')
    
    # 检查分片文件完整性
    print("\n🔍 检查分片文件完整性:")
    check_sharded_files(model_dir)

def check_sharded_files(model_dir):
    """检查分片文件是否完整"""
    import re
    
    # 匹配分片文件模式: model-00001-of-00009.safetensors
    pattern = r"model-(\d{5})-of-(\d{5})\.safetensors$"
    
    # 按目录查找分片文件
    for root, dirs, files in os.walk(model_dir):
        sharded_files = []
        for file in files:
            match = re.match(pattern, file)
            if match:
                shard_num = int(match.group(1))
                total_shards = int(match.group(2))
                file_path = os.path.join(root, file)
                file_size = os.path.getsize(file_path)
                sharded_files.append((shard_num, total_shards, file, file_size, file_path))
        
        if sharded_files:
            # 按分片号排序
            sharded_files.sort(key=lambda x: x[0])
            
            dir_name = os.path.relpath(root, model_dir)
            print(f"\n  目录: {dir_name if dir_name else '.'}")
            
            expected_total = sharded_files[0][1]
            actual_shards = len(sharded_files)
            expected_shards = set(range(1, expected_total + 1))
            actual_shard_nums = {f[0] for f in sharded_files}
            missing_shards = expected_shards - actual_shard_nums
            
            print(f"    预期分片数: {expected_total}")
            print(f"    实际分片数: {actual_shards}")
            
            if missing_shards:
                print(f"    ❌ 缺失分片: {sorted(missing_shards)}")
            
            # 检查文件大小是否异常
            avg_size = sum(f[3] for f in sharded_files) / len(sharded_files)
            suspicious = []
            for shard_num, total, name, size, path in sharded_files:
                if size < avg_size * 0.5:  # 小于平均值的一半
                    suspicious.append((name, size/1024/1024))
            
            if suspicious:
                print(f"    ⚠️  异常小文件:")
                for name, size_mb in suspicious:
                    print(f"        {name}: {size_mb:.2f} MB")

# 运行诊断
diagnose_local_model("/mnt/petrelfs/linhan/models/Qwen-Image")