

srun -p videoop -n1 -c1  --async -o "logs/counting_cot_step.log"\
    python gen_counting/gen_counting_cot_step.py