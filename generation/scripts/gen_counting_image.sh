start_time=$(date +%Y%m%d%H%M%S)
scene="geometric"
scene="real"
scene="geometric_multiply"
output_dir="logs/gen_image_${scene}_${start_time}.log"

srun -p videoop -n8 -N1 --gres=gpu:8 --quotatype=spot\
     --async -o ${output_dir} \
     python counting_image_generation.py --scene $scene
