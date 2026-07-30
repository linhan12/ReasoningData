graph_map="/mnt/petrelfs/linhan/datasets/NativeAble_Graph/graph_diagram/rank0/graph_map_plus_diff.jsonl"
dataset="/mnt/petrelfs/linhan/datasets/NativeAble_Graph/graph_diagram/rank0/train_graph_0422.json"
output="/mnt/petrelfs/linhan/datasets/NativeAble_Graph/graph_diagram/rank0/train_graph_0422_cot_v3.json"
log_path="/mnt/petrelfs/linhan/code/ReasoningData/generation/logs/gen_graph_cot.log"
python gen_graph_diagram/generate_cot_v3.py \
        --graph_map ${graph_map} \
        --dataset ${dataset} \
        --output ${output} > ${log_path} 2>&1
