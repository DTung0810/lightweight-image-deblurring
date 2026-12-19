# Training and evaluation protocol

Formal training uses all 2,103 GoPro training pairs, seed 100, batch size 4 and deterministic paired 256×256 crops. The last batch has three samples, giving 526 updates per full epoch. Training runs in FP32 with AMP and TF32 disabled. Adam starts at 0.0001. StepLR halves the rate at the interval defined by `lr_step_epochs` in the [training configuration](../configs/training/default.yaml).

All four experiments supervise the final stage with RGB L1 plus 0.1 times the mean complex DFT difference modulus. The implementation uses an unnormalized real FFT and weights the omitted conjugate columns so the result still averages over the full spectrum.

## Monitoring and stopping

Review training loss alongside GoPro PSNR to decide whether to continue or [request a stop](resume.md). The trainer saves progress for resumption. The [formal configuration](../configs/modes/formal.yaml) sets the training limit and evaluation interval. Stopping early leaves the protocol incomplete. For comparisons at equal training effort, use evaluation points that all runs share at the same update count.

## Checkpoint selection and evaluation

At each scheduled evaluation, process all 1,111 GoPro test images at native resolution with batch size 1. Apply reflection padding on the right and bottom to a multiple of four, crop to the original size and clip to the valid range. Compute PSNR, SSIM3D, PIQ 0.8.0 MS-SSIM, VIF and MSE per image, then average each metric across images. Select the valid checkpoint with the highest unrounded mean PSNR, with later epochs winning ties. GoPro test serves both checkpoint selection and reporting.

After the last scheduled GoPro evaluation, evaluate all 2,025 HIDE test pairs once using the formal run's checkpoint selected on GoPro. Formal completion requires every scheduled GoPro evaluation and the final HIDE evaluation to be valid. Retain invalid measurements with their diagnostic status and exclude them from checkpoint selection. Smoke and pilot schedule GoPro only.
