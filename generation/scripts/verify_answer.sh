start_time=$(date +%Y%m%d%H%M%S)

input_path="/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401_rmllm_update_teachercot.jsonl"
output_path="/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401_rmllm_update_teachercot_verifieds.jsonl"
input_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401_rmllm_update_teachercot.jsonl"
output_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401_rmllm_update_teachercot_verified.jsonl"
input_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/geometric_multiply_orthographic_v2/train_geometric_multiply_corcol_step_0428_teachercot.jsonl"
output_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/geometric_multiply_orthographic_v2/train_geometric_multiply_corcol_step_0428_teachercot_verified.jsonl"

# input_path="/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401_rmllm_update_teachercot_verified_mismatchrewrite.jsonl"
# output_path="/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401_rmllm_update_teachercot_verified_mismatchrewrite_verified.jsonl"
# input_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401_rmllm_update_teachercot_verified_mismatchrewrite.jsonl"
# output_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401_rmllm_update_teachercot_verified_mismatchrewrite_verified.jsonl"
log_path="logs/verify_answer_real_mismatch_${start_time}.log"

srun -p videoop -n1 -N1 -c64 --quotatype=spot \
     --async -o ${log_path} \
     python gen_teacher_reasoning/verify_answer.py \
     --input ${input_path} \
     --output ${output_path} \
     --use-llm-judge \
     --judge-api-base http://10.140.66.94:8000/v1 \
     --judge-api-key EMPTY \
     --judge-model Qwen3-8B