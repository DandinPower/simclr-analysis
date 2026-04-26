source .venv/bin/activate

# baseline
python -m simclr_analysis.recipes.run_experiment \
    --experiment ssl_baseline \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

# random fronzen backend
python -m simclr_analysis.recipes.run_experiment \
    --experiment random_frozen_backbone \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

# sl baseline
python -m simclr_analysis.recipes.run_experiment \
    --experiment sl_baseline \
    --ssl-epochs 600 \
    --supervised-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

# transfer learning: STL-10
python -m simclr_analysis.recipes.run_experiment \
    --experiment transfer_stl10_random \
    --transfer-dataset stl10 \
    --ssl-epochs 600 \
    --supervised-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment transfer_stl10_ssl \
    --transfer-dataset stl10 \
    --ssl-epochs 600 \
    --supervised-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment transfer_stl10_sl \
    --transfer-dataset stl10 \
    --ssl-epochs 600 \
    --supervised-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

# transfer learning: Food-101
python -m simclr_analysis.recipes.run_experiment \
    --experiment transfer_food101_random \
    --transfer-dataset food101 \
    --ssl-epochs 600 \
    --supervised-epochs 600 \
    --linear-probe-epochs 500 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment transfer_food101_ssl \
    --transfer-dataset food101 \
    --ssl-epochs 600 \
    --supervised-epochs 600 \
    --linear-probe-epochs 500 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment transfer_food101_sl \
    --transfer-dataset food101 \
    --ssl-epochs 600 \
    --supervised-epochs 600 \
    --linear-probe-epochs 500 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

# transfer learning: Flowers-102
python -m simclr_analysis.recipes.run_experiment \
    --experiment transfer_flowers102_random \
    --transfer-dataset flowers102 \
    --ssl-epochs 600 \
    --supervised-epochs 600 \
    --linear-probe-epochs 500 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment transfer_flowers102_ssl \
    --transfer-dataset flowers102 \
    --ssl-epochs 600 \
    --supervised-epochs 600 \
    --linear-probe-epochs 500 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment transfer_flowers102_sl \
    --transfer-dataset flowers102 \
    --ssl-epochs 600 \
    --supervised-epochs 600 \
    --linear-probe-epochs 500 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

# projector ablation
python -m simclr_analysis.recipes.run_experiment \
    --experiment ssl_no_projector \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment ssl_projector_rep_eval \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

# temperature ablation
python -m simclr_analysis.recipes.run_experiment \
    --experiment ssl_temp_0_1 \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment ssl_temp_5_0 \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

# augmentation ablation
python -m simclr_analysis.recipes.run_experiment \
    --experiment ssl_aug_no_blur \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment ssl_aug_weak_color \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment ssl_aug_crop_flip_only \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

# batch size ablation
python -m simclr_analysis.recipes.run_experiment \
    --experiment ssl_batch_256 \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment ssl_batch_128 \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment ssl_batch_64 \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda

python -m simclr_analysis.recipes.run_experiment \
    --experiment ssl_batch_32 \
    --ssl-epochs 600 \
    --batch-size-grid 512,256,128,64,32 \
    --linear-probe-batch-size 512 \
    --output-root outputs/latest \
    --device cuda
