start_time=$(date +%Y%m%d%H%M%S)

# dataset_dir="/mnt/petrelfs/linhan/datasets/SelfGen_Counting/real"
output_dir="logs/check_text_image_partial_${start_time}.log"


srun -p videoop -n1 -N1 --gres=gpu:1 --quotatype=spot \
     --async -o ${output_dir} \
     python gen_text_recog/check_image.py