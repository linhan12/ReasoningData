start_time=$(date +%Y%m%d%H%M%S)

input_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/geometric_multiply_orthographic_v2/train_geometric_multiply_corcol_step_0428_teachercot_verified.jsonl"
output_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/geometric_multiply_orthographic_v2/train_geometric_multiply_corcol_step_0428_teachercot_verified_result_clean.jsonl"
# input_path="/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401_rmllm_update_teachercot_verified_result.jsonl"
# output_path="/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401_rmllm_update_teachercot_verified_result_clean.jsonl"
# input_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401_rmllm_update_teachercot_verified_result.jsonl"
# output_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401_rmllm_update_teachercot_verified_result_clean.jsonl"
log_path="logs/clean_reasoning_real_${start_time}.log"

srun -p videoop -n1 -N1 -c64 --quotatype=spot \
     --async -o ${log_path} \
     python gen_teacher_reasoning/clean_reasoning.py \
     --input ${input_path} \
     --output ${output_path} \
     --cleaner-api-base http://10.140.54.100:8000/v1 \
     --cleaner-api-key EMPTY \
     --cleaner-model Qwen3-32B \
     --max-tokens 5000 \