start_time=$(date +%Y%m%d%H%M%S)
nid=0
scene="geometric"
dataset_dir="/mnt/petrelfs/linhan/datasets/SelfGen"
# dataset_dir="/mnt/petrelfs/linhan/datasets/SelfGen_Counting/real"
output_dir="logs/check_counting_image_${scene}_rank${nid}_${start_time}.log"


srun -p videoop -n1 -N1 --gres=gpu:1 \
     --async -o ${output_dir} \
     python gen_counting/check_image.py --dataset_dir ${dataset_dir} --nid $nid --scene ${scene}
