start_time=$(date +%Y%m%d%H%M%S)
scene="text"
# scene="real"
output_dir="logs/gen_image_${scene}_qa_${start_time}.log"

srun -p videoop -n1 -N1 -c64 --quotatype=spot \
     --async -o ${output_dir} \
     python gen_text_recog/generate_text_question.py 


