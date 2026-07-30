


srun -p videoop -n8 -N1 --gres=gpu:8 --quotatype=spot \
    vllm serve Qwen/Qwen3.5-35B-A3B --port 8000 --tensor-parallel-size 8 --max-model-len 262144 --reasoning-parser qwen3 

