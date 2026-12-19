# Design decisions

The versioned decisions are included in each resolved recipe and copied to `assumptions.snapshot.json`.

| Decision | Implementation |
|---|---|
| A01 | Encoder widths are 32/64/128. The corresponding encoder levels use 2/3/7 ResBlocks. |
| A02 | The gated attention residual precedes the DMFN residual. |
| A03 | Fused channel-wise LayerNorm, Conv1D gate and the pinned ResBlock/projection definitions. |
| A04 | Neighborhood and RPB indexing follow NATTEN 0.14.6, with local-first alternating blocks in the fused FP32 Triton implementation. |
| A04-backend | The CUDA kernel reads packed Q/K/V and uses fixed-order reductions for each gradient. |
| A05 | Transposed-convolution upsampling, linear skip/output projections, and the §A.5 sum order. |
| A06 | Deterministic paired random crop and FP32 RGB in [0,1] without additional augmentation. |
| A07 | The stored GoPro blur_gamma variant for both splits. |
| A08 | `no_dinat` replaces each decoder DiNAT block with a same-width ResBlock. Each stage retains its depth, skip paths and two orientations. |
| A09 | Pinned CPU construction/init order, numerical flags and platform evidence. |
| E01 | CPU FP64 for PSNR, MSE, SSIM3D and VIF and CPU FP32 for PIQ 0.8.0 MS-SSIM. |

The [specification](../PROJECT_SPEC.md#app-a) defines the operation order, initialization and parameter counts. Record changes to these settings in the resolved recipe for each experiment.

The execution fingerprint records CUDA view batching separately from the scientific recipe and initialization.
