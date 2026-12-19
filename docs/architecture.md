# DeblurNet architecture

Two independent restoration stages share topology. Within a stage, the native image and its exact 90° counterclockwise rotation use the same encoder and decoder. Inverse-rotate the companion bottleneck, add it to the native bottleneck, and decode each orientation with its corresponding skips. The stage adds both aligned residuals to its input from left to right. The second stage receives the first stage's unclipped output.

During CUDA training on square crops, the two views run as one internal batch through the shared encoder and through the shared decoder. Each view keeps its own skips. Batch 4 becomes an internal batch of eight views, and the final batch 3 becomes six views. Inference and rectangular inputs use separate calls for the two orientations.

On the formal training shapes, ResBlock 3×3 convolutions can use the standard Torch path, pinned FP32 cuDNN plans, or FP32 Winograd F(2×2, 3×3). Winograd saves transformed features for the filter adjoint and reduces independent FP32 weight-gradient partials. The DMFN pointwise projections can use linear operations directly on NHWC tensors with the existing 1×1 weights. The optional channel LayerNorm kernel also accumulates per-channel spatial totals for the gate. These options are selected by the machine profile and preserve the model's state-dict keys. Native inference and CPU use the standard convolution and LayerNorm paths.

| Resolution | Width | Encoder ResBlocks | Decoder DiNAT blocks | Heads | Dilated spacing |
|---|---:|---:|---:|---:|---:|
| Full | 32 | 2 | 4 | 2 | 36 |
| Half | 64 | 3 | 6 | 4 | 18 |
| Quarter | 128 | 7 | 8 | 8 | 9 |

The [model configuration](../configs/model/deblurnet.yaml) names each level. The encoder runs from full to quarter resolution and the decoder visits the levels in reverse. ResBlocks have two 3×3 convolutions. The decoder uses transposed convolutions, matching skip concatenations and linear projections. DiNAT alternates local and dilated attention. Channel-wise LayerNorm and the channel gate precede the attention residual, followed by the DMFN residual.

`rotation0` reuses the identical encoder and decoder results and retains both contributions to the sums. `one_stage` trains the first stage independently. `no_dinat` retains both stages and both orientations. Each decoder DiNAT block is replaced with a ResBlock of the same width. Decoder depths remain 8/6/4 from deep to shallow.

The baseline and `rotation0` have 7,507,442 parameters each, `one_stage` has 3,753,721, and `no_dinat` has 10,943,174. The decoder ablation changes parameter count as well as block type. The models with DiNAT use fused attention with trainable RPB and deterministic backward reductions on CUDA. See [Appendix A](../PROJECT_SPEC.md#app-a) for the operator geometry.
