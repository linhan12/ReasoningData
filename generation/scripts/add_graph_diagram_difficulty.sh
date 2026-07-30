start_time=$(date +%Y%m%d%H%M%S)
data_dir="/mnt/petrelfs/linhan/datasets/SelfGen_Graph/graph_diagram/rank0/graph_map.jsonl"
# scene="real"
output_dir="logs/graph_diagram_difficulty_${start_time}.log"

srun -p videoop -n1 -N1 -c64 --quotatype=spot \
     --async -o ${output_dir} \
     python gen_graph_diagram/graph_difficulty.py --graph_map_path ${data_dir}
