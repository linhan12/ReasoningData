
# srun --gres=gpu:1 -p videoop --mem=64G --quotatype=spot --async -o logs/vllm.log \
#     apptainer run --nv \
#         --bind /mnt/petrelfs/linhan/models:/models \
#         /mnt/petrelfs/linhan/vllm.sif \
#         --model /models/Qwen3-8B \
#         --served-model-name Qwen3-8B \
#         --host 0.0.0.0 \
#         --tensor-parallel-size 1 \
#         --gpu-memory-utilization 0.9 \
#         --max-model-len 8192 \
#         --port 8000
srun --gres=gpu:2 -p videoop --quotatype=spot --async -o logs/vllm2.log \
    apptainer run --nv \
        --bind /mnt/petrelfs/linhan/models:/models \
        /mnt/petrelfs/linhan/vllm.sif \
        --model /models/Qwen3-32B \
        --served-model-name Qwen3-32B \
        --host 0.0.0.0 \
        --port 8001 \
        --tensor-parallel-size 2 \
        --max-model-len 8192 \
        --gpu-memory-utilization 0.85 \
        --reasoning-parser deepseek_r1 \
        --dtype bfloat16