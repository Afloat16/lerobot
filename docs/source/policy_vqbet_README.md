## Paper

https://sjlee.cc/vq-bet/

## Resuming discretization

VQ-BeT first trains the residual quantizer for `n_vqvae_training_steps` training batches before switching
to the behavior transformer. Validation losses do not advance this counter or freeze the quantizer.
New checkpoints save the counter, so resuming training reaches the phase boundary after the remaining
training batches.

Older checkpoints still load and retain their existing discretization and frozen-codebook flags. If an
older checkpoint was saved before discretization finished, its counter starts at zero because the
number of elapsed training batches cannot be recovered from the model weights alone.

## Citation

```bibtex
@article{lee2024behavior,
  title={Behavior generation with latent actions},
  author={Lee, Seungjae and Wang, Yibin and Etukuru, Haritheja and Kim, H Jin and Shafiullah, Nur Muhammad Mahi and Pinto, Lerrel},
  journal={arXiv preprint arXiv:2403.03181},
  year={2024}
}
```
