start_time=$(date +%Y%m%d%H%M%S)

input_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/geometric_multiply_orthographic_v2/train_geometric_multiply_corcol_step_0428_teachercot_verified_result_clean.jsonl"
output_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/geometric_multiply_orthographic_v2/train_geometric_multiply_corcol_step_0428_teachercot_verified_result_clean_final_sft.json"

# input_path="/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401_rmllm_update_teachercot_verified_result_clean.jsonl"
# output_path="/mnt/petrelfs/linhan/datasets/NativeAble/train_geometric_v2_checkqa_step_0401_rmllm_update_teachercot_verified_result_clean_final.jsonl"
# input_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401_rmllm_update_teachercot_verified_result_clean.jsonl"
# output_path="/mnt/petrelfs/linhan/datasets/NativeAble_Counting/real/train_real_update_ans_step_0401_rmllm_update_teachercot_verified_result_final_sft.json"
log_path="logs/export_sft_gm_${start_time}.log"

srun -p videoop -n1 -N1 -c64 --quotatype=spot \
     --async -o ${log_path} \
     python gen_teacher_reasoning/export_sft_data.py \
     --input ${input_path} \
     --output ${output_path} \
     --format sft \
     --min-quality "suspect"