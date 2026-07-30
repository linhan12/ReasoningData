start_time=$(date +%Y%m%d%H%M%S)
# input_path="/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401_rmllm_update.json"
output_path="/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401_rmllm_update_teachercot.jsonl"
input_path="/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401_rmllm_update_teachercot_verified.jsonl"
output_path="/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401_rmllm_update_teachercot_verified_mismatchrewrite.jsonl"
# input_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401_rmllm_update.json"
# output_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401_rmllm_update_teachercot.jsonl"
input_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401_rmllm_update_teachercot_verified.jsonl"
output_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401_rmllm_update_teachercot_verified_mismatchrewrite.jsonl"
input_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/geometric_multiply_orthographic_v2/train_geometric_multiply_corcol_step_0326.json"
output_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/geometric_multiply_orthographic_v2/train_geometric_multiply_corcol_step_0428_teachercot.jsonl"
log_path="logs/teacher_counting_gm_${start_time}.log"
model_path="/mnt/petrelfs/linhan/models/Qwen3-VL-32B-Thinking"

srun -p videoop -n1 -N1 --gres=gpu:4 --quotatype=spot \
     --async -o ${log_path} \
     python gen_teacher_reasoning/rewrite_counting_reasoning.py --input ${input_path} --output ${output_path} --model-path ${model_path}