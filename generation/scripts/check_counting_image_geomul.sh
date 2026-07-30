start_time=$(date +%Y%m%d%H%M%S)
nid=7
scene="geometric_multiply"
dataset_dir="/mnt/petrelfs/linhan/datasets/SelfGen"
dataset_dir="/mnt/petrelfs/linhan/datasets/SelfGen_Counting/geometric_multiply_orthographic_v2"
output_dir="logs/check_counting_image_${scene}_rank${nid}_${start_time}.log"


srun -p videoop -n1 -N1 --gres=gpu:1 --quotatype=spot \
     --async -o ${output_dir} \
     python gen_counting/check_image_geomul.py --dataset_dir ${dataset_dir} --nid $nid --scene ${scene}
