# Image features for the multimodal group

Status: the image-side interface is verified. The shared repository already records decision
D13 and implements first-token text pooling, separate L2 normalization and [text,image]
concatenation in `src/multimodal/model.py`. Full multimodal training/evaluation is pending.

| Item | Implemented image interface |
|---|---|
| Encoder | openai/clip-vit-base-patch32 at revision 3d74acf; frozen and in eval mode. |
| Input | Shared RGB image loader; official CLIPProcessor at the same revision; no extra augmentation. |
| Feature | vision_model(...).pooler_output after post-LayerNorm and before the 512-d projection. |
| Tensors | CPU float32, Train [5593,768], Validation [699,768]. |
| Extra normalization | None in the image baseline. These vectors are not L2-normalized. |
| Cache keys | sample_id, features, labels. |
| Alignment | Join by sample_id; check unique IDs, complete split membership and matching labels. |

The companion ZIP contains `features/20261006_code_fixes_validation_v2/` under the included
project. For a GitHub clone, extract the ZIP separately and copy its inner `features/` folder into
the repository root; see [the reproduction guide](Image_Reproduction.md). Test features are absent. Checkpoint files contain classifier heads,
not the image features or pretrained encoder; multimodal fusion should reuse the vectors.

```python
from pathlib import Path
import torch

# Run from meme-sarcasm-robustness/. Use sample_id to align with text features.
cache = torch.load(Path('features/20261006_code_fixes_validation_v2/train.pt'),
                   map_location='cpu', weights_only=True)
sample_ids, x_image, labels = cache['sample_id'], cache['features'], cache['labels']
assert x_image.shape == (5593, 768)
```

## Current shared implementation and integration checks

1. Accept this 768-d pooler_output, model revision and processor.
2. Use the implemented first-token text representation (768-d); changes require a new decision.
3. Decision D13 and the current model separately L2-normalize text/image representations
   and concatenate [text,image] to 1536-d before the 1536 -> 512 -> 2 MLP.
   Cached image features are stored before this additional normalization.
4. If fitting data-dependent scaling, fit statistics on Train only and apply to the other splits.

LayerNorm and extra L2 normalization are different operations. Equal feature dimensions do
not imply a shared semantic space. Unequal dimensions can still be concatenated.
