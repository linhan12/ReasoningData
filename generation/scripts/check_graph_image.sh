start_time=$(date +%Y%m%d%H%M%S)
nid=4
dataset_dir="/mnt/petrelfs/linhan/datasets/SelfGen_Graph/graph_diagram/rank0"
# dataset_dir="/mnt/petrelfs/linhan/datasets/SelfGen_Counting/real"
output_dir="logs/check_graph_image_level${nid}_${start_time}.log"


srun -p videoop -n1 -N1 --gres=gpu:1 --quotatype=spot \
     --async -o ${output_dir} \
     python gen_graph/check_graph_image.py --dataset_dir ${dataset_dir} --nid $nid
