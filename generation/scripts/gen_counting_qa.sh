start_time=$(date +%Y%m%d%H%M%S)
scene="geometric_multiply"
scene="geometric"
# scene="real"
data_dir="/mnt/petrelfs/linhan/datasets/NativeAble"
# data_dir="/mnt/petrelfs/linhan/datasets/SelfGen_Counting/geometric_multiply_orthographic_v2"
# data_dir="/mnt/petrelfs/linhan/datasets/SelfGen_Counting/real"
output_dir="logs/gen_counting_qa_${scene}_${start_time}.log"


srun -p videoop -n1 -N1 --quotatype=spot \
     --async -o ${output_dir} \
     python gen_counting/gen_counting_question.py --data_dir ${data_dir} --scene ${scene}
