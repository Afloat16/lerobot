## Paper

https://sjlee.cc/vq-bet/

## Codebook distances

The quantizer computes Euclidean distances from coordinate differences, including
when an input exactly matches a codebook entry. This avoids cancellation in the
squared-norm expansion, which can otherwise produce NaNs or choose a nearby code
instead of the exact match. Zero-distance gradients are finite when training with
cross-entropy commitment loss. The direct distance kernel can have a different
runtime cost from matrix multiplication, particularly for larger codebooks.

## Citation

```bibtex
@article{lee2024behavior,
  title={Behavior generation with latent actions},
  author={Lee, Seungjae and Wang, Yibin and Etukuru, Haritheja and Kim, H Jin and Shafiullah, Nur Muhammad Mahi and Pinto, Lerrel},
  journal={arXiv preprint arXiv:2403.03181},
  year={2024}
}
```
