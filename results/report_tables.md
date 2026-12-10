# H-JEPA Reproducibility Results Tables

**Runtime:** Python `3.13.18`, GPU `NVIDIA L4` (22.03 GB), CUDA `13.0`, PyTorch `2.14.1+cu130`

## Table A: Hierarchical Depth Replication vs. Paper (Fig. 6 / Table 9)

| arm_key       | benchmark   | model_family   |   levels | cost_space        |   episodes |   solved |   replicated_sr_pct |   replicated_se_pct |   paper_sr_pct |   paper_se_pct | paper_ref        |   mean_steps_solved |   mean_wall_s |   mean_replan_s |   mean_rtf_pct |   peak_vram_mb |
|---------------|-------------|----------------|----------|-------------------|------------|----------|---------------------|---------------------|----------------|----------------|------------------|---------------------|---------------|-----------------|----------------|----------------|
| cube_lewm     | OGB Cube    | LeWM (Flat)    |        1 | Flat L1           |         50 |       12 |                  24 |                6.04 |           32   |            6.1 | Table 9 / Fig. 6 |               15    |         12.75 |           2.863 |          10.46 |          669.7 |
| cube_hjepa_l2 | OGB Cube    | H-JEPA         |        2 | Hierarchical L=2  |         50 |       33 |                  66 |                6.7  |           47.3 |            2.7 | Table 9 / Fig. 6 |               14.73 |          8.71 |           2.499 |          11.14 |          371.1 |
| cube_hjepa_l3 | OGB Cube    | H-JEPA         |        3 | Hierarchical L=3* |         50 |       28 |                  56 |                7.02 |           60   |            5   | Table 9 / Fig. 6 |               14.32 |          9.08 |           2.422 |          11.38 |          783.5 |
| ant_lewm      | AntMaze     | LeWM (Flat)    |        1 | Flat L1           |         10 |        2 |                  20 |               12.65 |           18   |            3.5 | Fig. 6 (§4.2)    |              249.5  |        422.66 |          12.326 |           7.79 |          886   |
| ant_hjepa_l2  | AntMaze     | H-JEPA         |        2 | Hierarchical L=2  |         10 |        4 |                  40 |               15.49 |           39.3 |            3.7 | Table 1 / Fig. 6 |              262.5  |        199.85 |           5.758 |          15.7  |          790.3 |
| ant_hjepa_l3  | AntMaze     | H-JEPA         |        3 | Hierarchical L=3  |         10 |        7 |                  70 |               14.49 |           73.3 |            3.5 | Table 1 / Fig. 6 |              240    |        195.2  |           6.533 |          13.95 |          877.2 |

## Table B: Latent Cost-Space Ladder vs. Paper (Tables 1 & 9)

| arm_key           | benchmark   | model_family   |   levels | cost_space        |   episodes |   solved |   replicated_sr_pct |   replicated_se_pct |   paper_sr_pct |   paper_se_pct | paper_ref        |   mean_steps_solved |   mean_wall_s |   mean_replan_s |   mean_rtf_pct |   peak_vram_mb |
|-------------------|-------------|----------------|----------|-------------------|------------|----------|---------------------|---------------------|----------------|----------------|------------------|---------------------|---------------|-----------------|----------------|----------------|
| ant_l3_native_l1  | AntMaze     | H-JEPA         |        3 | Native L1         |         10 |        3 |                  30 |               14.49 |           16.7 |            1.8 | Table 1 (L3 col) |              189    |        448.2  |          14.535 |           6.7  |          887.3 |
| ant_l3_l2_proj    | AntMaze     | H-JEPA         |        3 | L2 Projection     |         10 |        4 |                  40 |               15.49 |           20.7 |            4.8 | Table 1 (L3 col) |              202.5  |        414.08 |          13.782 |           7    |          976.5 |
| ant_l3_l3_proj    | AntMaze     | H-JEPA         |        3 | L3 Projection     |         10 |        6 |                  60 |               15.49 |           22   |            2.3 | Table 1 (L3 col) |              221    |        371.3  |          13.484 |           7.56 |          984.2 |
| ant_hjepa_l3      | AntMaze     | H-JEPA         |        3 | Hierarchical L=3  |         10 |        7 |                  70 |               14.49 |           73.3 |            3.5 | Table 1 / Fig. 6 |              240    |        195.2  |           6.533 |          13.95 |          877.2 |
| cube_l3_native_l1 | OGB Cube    | H-JEPA         |        3 | Native L1         |         50 |       15 |                  30 |                6.48 |           24.7 |            1.3 | Table 9 (L3 col) |               18.8  |         12.69 |           3.143 |          10.59 |          669.7 |
| cube_l3_l2_proj   | OGB Cube    | H-JEPA         |        3 | L2 Projection     |         50 |        8 |                  16 |                5.18 |           28   |            4.2 | Table 9 (L3 col) |               18.38 |         13.58 |           3.183 |          10.61 |          780.8 |
| cube_l3_l3_proj   | OGB Cube    | H-JEPA         |        3 | L3 Projection     |         50 |        5 |                  10 |                4.24 |           14   |            3.5 | Table 9 (L3 col) |               16.6  |         14.76 |           3.472 |           9.93 |          798.9 |
| cube_hjepa_l3     | OGB Cube    | H-JEPA         |        3 | Hierarchical L=3* |         50 |       28 |                  56 |                7.02 |           60   |            5   | Table 9 / Fig. 6 |               14.32 |          9.08 |           2.422 |          11.38 |          783.5 |

## Table C: Prediction-Cost Monotonicity (Table 10)

| benchmark   | arm_key       | subset                     |   n_episodes | level   |   neg_spearman_mean |   neg_spearman_se |   paper_table10_ref |
|-------------|---------------|----------------------------|--------------|---------|---------------------|-------------------|---------------------|
| AntMaze     | ant_hjepa_l3  | Held-Out Expert (Table 10) |           50 | L1      |              0.5993 |            0.0368 |              nan    |
| AntMaze     | ant_hjepa_l3  | Held-Out Expert (Table 10) |           50 | L2      |              0.776  |            0.0279 |                0.68 |
| AntMaze     | ant_hjepa_l3  | Held-Out Expert (Table 10) |           50 | L3      |              0.8118 |            0.0294 |              nan    |
| OGB Cube    | cube_hjepa_l3 | Held-Out Expert (Table 10) |           50 | L1      |              0.5373 |            0.0234 |              nan    |
| OGB Cube    | cube_hjepa_l3 | Held-Out Expert (Table 10) |           50 | L2      |              0.405  |            0.0174 |                1    |
| OGB Cube    | cube_hjepa_l3 | Held-Out Expert (Table 10) |           50 | L3      |              0.3463 |            0.0161 |              nan    |
| OGB Cube    | cube_hjepa_l3 | Closed-Loop All            |           50 | L1      |              0.3681 |            0.0441 |              nan    |
| OGB Cube    | cube_hjepa_l3 | Closed-Loop All            |           50 | L2      |              0.379  |            0.0559 |              nan    |
| OGB Cube    | cube_hjepa_l3 | Closed-Loop All            |           50 | L3      |              0.3465 |            0.0595 |              nan    |
| OGB Cube    | cube_hjepa_l3 | Closed-Loop Solved         |           28 | L1      |              0.2416 |            0.0496 |              nan    |
| OGB Cube    | cube_hjepa_l3 | Closed-Loop Solved         |           28 | L2      |              0.0848 |            0.0411 |              nan    |
| OGB Cube    | cube_hjepa_l3 | Closed-Loop Solved         |           28 | L3      |              0.0518 |            0.038  |              nan    |

## Table D: Pretrained Checkpoint Parameter Summary

| model_key     | benchmark   | model_family   | root_class   |   num_levels | level_strides   | level_windows   |   total_params |   total_params_m |   trainable_params |   ckpt_size_mb |
|---------------|-------------|----------------|--------------|--------------|-----------------|-----------------|----------------|------------------|--------------------|----------------|
| cube_lewm     | OGB Cube    | LeWM (Flat)    | HJEPA        |            1 | [1]             | [1]             |       11288196 |           11.288 |           11288196 |          45.34 |
| cube_hjepa_l2 | OGB Cube    | H-JEPA         | HJEPA        |            2 | [1, 2]          | [1, 1]          |       23222864 |           23.223 |           23222864 |          93.24 |
| cube_hjepa_l3 | OGB Cube    | H-JEPA         | HJEPA        |            3 | [1, 2, 2]       | [1, 1, 1]       |       35157532 |           35.158 |           35157532 |         141.14 |
| ant_lewm      | AntMaze     | LeWM (Flat)    | HJEPA        |            1 | [1]             | [1]             |       12349210 |           12.349 |           12349210 |          49.59 |
| ant_hjepa_l2  | AntMaze     | H-JEPA         | HJEPA        |            2 | [1, 2]          | [1, 1]          |       23554022 |           23.554 |           23554022 |          94.57 |
| ant_hjepa_l3  | AntMaze     | H-JEPA         | HJEPA        |            3 | [1, 2, 2]       | [1, 1, 1]       |       34758834 |           34.759 |           34758834 |         139.54 |

## Table E: From-Scratch H200 Pretraining Feasibility Probe

| model_key     |   img_size |   batch_size | status   |   peak_vram_gb |   step_time_s |   est_hours_1_seed |   est_hours_3_seeds |
|---------------|------------|--------------|----------|----------------|---------------|--------------------|---------------------|
| ant_hjepa_l3  |         64 |          128 | CUDA_OOM |         21.539 |       nan     |             nan    |              nan    |
| ant_hjepa_l3  |         64 |           64 | ok       |         12.374 |         0.585 |             107.91 |              323.73 |
| cube_hjepa_l3 |        224 |          128 | CUDA_OOM |         21.484 |       nan     |             nan    |              nan    |
| cube_hjepa_l3 |        224 |           64 | ok       |         14.802 |         0.639 |              22.19 |               66.56 |
