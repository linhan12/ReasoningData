start_time=$(date +%Y%m%d%H%M%S)
output_dir="logs/gen_count_${start_time}.log"
srun -p videoop -n1 -N1 --gres=gpu:1 --quotatype=spot \
     --async -o ${output_dir} \
     python gen_counting.py
