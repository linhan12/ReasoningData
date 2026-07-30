start_time=$(date +%Y%m%d%H%M%S)
data_dir="/mnt/petrelfs/linhan/datasets/SelfGen_Graph/graph_diagram/rank0"
# scene="real"
output_dir="logs/gen_graph_qa_${start_time}.log"

srun -p videoop -n1 -N1 -c64 --quotatype=spot \
     --async -o ${output_dir} \
     python gen_graph_diagram/gen_graph_question.py --data_dir ${data_dir} --max_index 1480
