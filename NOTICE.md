# NOTICE

This repository is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0); see [`LICENSE`](LICENSE).

## NVIDIA EDM2 (`toy_example.py`)

- **Source:** https://github.com/NVlabs/edm2, file `toy_example.py`, commit `4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc` ("Autoguidance release").
- **Copyright:** © 2024, NVIDIA CORPORATION & AFFILIATES. All rights reserved. Licensed under CC BY-NC-SA 4.0 (`third_party/edm2/LICENSE.txt`).
- **Pinned copy:** `third_party/edm2/toy_example.py`, unmodified, kept as a reference.
- **Adapted:** only the ground-truth function `gt()`, in `python/gt_upstream.py`. That file keeps the NVIDIA header and adds a "Modified by" note listing the changes:
  - NumPy only;
  - float64 output of both classes' raw component parameters;
  - per-class normalization done by the caller.

  The branch geometry and RNG call order are unchanged. The dataset in `data/gmm.json` is derived from it.
- **Not used:** `ToyModel`, the training code (`do_train`) and the pretrained models.

The adapted material is shared under the same licence (CC BY-NC-SA 4.0), for non-commercial use, with this attribution.

## Paper

T. Karras, M. Aittala, T. Kynkäänniemi, J. Lehtinen, T. Aila, S. Laine. *Guiding a Diffusion Model with a Bad Version of Itself.* NeurIPS 2024. arXiv:2406.02507. The dataset construction follows its Appendix C.

## Vendored libraries

- **KaTeX 0.16.47:** © 2013–2020 Khan Academy and other contributors. MIT licence: `vendor/katex@0.16.47/LICENSE`.
- **D3 7.9.0:** © 2010–2023 Mike Bostock. ISC licence: `vendor/d3@7.9.0/LICENSE`.

These are unmodified copies; provenance and tarball hashes are in `vendor/README.md`.
