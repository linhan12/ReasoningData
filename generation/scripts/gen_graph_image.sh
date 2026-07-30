start_time=$(date +%Y%m%d%H%M%S)
scene="graph_diagram"
# scene="real"
output_dir="logs/gen_image_${scene}_${start_time}.log"

srun -p videoop -n1 -N1 -c64 --quotatype=spot \
     --async -o ${output_dir} \
     python graph_image_generation.py --scene $scene
