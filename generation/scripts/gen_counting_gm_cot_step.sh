

srun -p videoop -n1 -c1 --quotatype=spot --async -o "logs/counting_gm_cot_step.log"\
    python gen_counting/gen_gm_cot_step.py