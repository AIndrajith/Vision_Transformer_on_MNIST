# Vision Transformer (ViT) on MNIST

A PyTorch implementation of the Vision Transformer architecture from
["An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"](https://arxiv.org/abs/2010.11929)
(Dosovitskiy et al., ICLR 2021), trained on MNIST for handwritten digit classification.

This is a small-scale implementation of the paper's core architecture. It does not reproduce the paper's
large-scale pretraining or benchmark results.

## Results

| Metric | Value |
|---|---|
| Test accuracy (MNIST test set) | **96.92%** |
| Test loss | 0.0995 |
| Parameters | 19,226 |
| Training | 5 epochs, Adam (lr = 0.001), batch size 64, CPU (~25 s/epoch) |

Training progress:

| Epoch | Train acc | Test acc |
|---|---|---|
| 1 | 81.53% | 93.59% |
| 2 | 94.50% | 95.37% |
| 3 | 95.76% | 95.47% |
| 4 | 96.50% | 96.38% |
| 5 | 96.89% | 96.92% |

Per-class test accuracy ranges from 99.7% (digit 1) to 94.4% (digit 9).

## Architecture

The model follows Section 3.1 and Figure 1 of the paper:

1. **Patch embedding:** the 28x28 image is split into 16 patches of 7x7 and linearly projected to
   `embed_dim` (implemented with a `Conv2d` where kernel size = stride = patch size, which is
   equivalent to projecting flattened patches).
2. **Class token and position embeddings:** a learnable `[class]` token is prepended, and learnable
   1D position embeddings are added.
3. **Transformer encoder (x4):** LayerNorm -> multi-head self-attention -> residual -> LayerNorm ->
   MLP (GELU) -> residual (Eq. 2 and 3 in the paper).
4. **Classification head:** LayerNorm and a linear layer applied to the class token output (Eq. 4).

| Hyperparameter | Value |
|---|---|
| Image size / patch size | 28 / 7 |
| Number of patches | 16 |
| Embedding dimension | 20 |
| Attention heads | 4 |
| Encoder blocks | 4 |
| MLP hidden size | 64 |

For comparison, ViT-Base in the paper uses 12 layers, hidden size 768, and 12 heads.

## Implementation notes

- Multi-head self-attention uses PyTorch's `nn.MultiheadAttention` rather than a hand-written
  implementation of the attention equations (Appendix A of the paper).
- Not implemented: dropout, weight decay, learning-rate warmup/decay, large-scale pretraining,
  fine-tuning at higher resolution, and the paper's ablation studies.

## Notebook contents

`vision_transformer.ipynb` contains:

- Data loading and hyperparameters
- Model definition (patch embedding, encoder block, classification head)
- Training and evaluation loop with accuracy and loss curves
- Prediction visualizations, a view of misclassified digits, and per-class accuracy

## Run it

```bash
git clone https://github.com/AIndrajith/Vision_Transformer_on_MNIST.git
cd Vision_Transformer
pip install -r requirements.txt
jupyter notebook vision_transformer.ipynb
```

MNIST downloads automatically into `./data` on the first run.

## References

- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*,
  ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Reference tutorial followed while implementing the model:
  [YouTube](https://www.youtube.com/watch?v=DdsVwTodycw)

## Possible next steps

- Train longer and with a larger embedding dimension to close the gap to CNN baselines on MNIST
- Try CIFAR-10 and compare against a small CNN
- Add dropout, weight decay and a learning-rate schedule
- Visualize attention maps
