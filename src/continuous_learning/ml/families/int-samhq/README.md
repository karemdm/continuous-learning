# int-samhq

Click-to-segment for fine edges while labelling: a click, a box or both on an image give masks from SAM-HQ, which
sharpens the mask on thin structures and fine boundaries (wires, outlines, small parts). It is an annotation helper,
not an annotation type: an accepted mask is a label of the person, and the family has no model versions, no
artefact and no verdict. It is offered next to `int-sam21` (the Standard / Fine edges switch of the S tool), not
instead of it, and it is not the recommended family of any device.

## Method

1. **Encode.** The SAM-HQ image encoder runs once per image, as an `ml_sam_encode` job on the lane of the device;
   the image embedding and the early encoder features the HQ decoder fuses are cached in
   `cache/sam/samhq/<variant>/` (half precision by default).
2. **Decode.** A warm worker (`serve` mode) keeps the network loaded while the annotation view is open; each
   request runs only the prompt encoder and the HQ mask decoder on the cached embedding. The HQ decoder returns
   its best mask (one candidate) for any number of prompts.
3. **Accept.** The screen shows the mask as a suggestion; only a mask the person accepts is saved, as a
   `human` mask. A label of the person is never replaced.

## Variants

| Variant | SAM-HQ | Default |
|---|---|---|
| `tiny` | Light HQ-SAM (ViT-Tiny) | CPU |
| `base` | ViT-B | GPU |
| `large` | ViT-L | |
| `huge` | ViT-H | |

## Sources and licence

- SAM-HQ: Ke et al., "Segment Anything in High Quality", NeurIPS 2023; code Apache-2.0,
  <https://github.com/SysCV/sam-hq>. Weights: <https://huggingface.co/lkeab/hq-sam>, Apache-2.0, open (no gate, no
  login), built on the SAM v1 weights (Apache-2.0).
- The `segment-anything-hq` package of PyPI lists the MIT licence in its metadata while the repository carries
  Apache-2.0; both are permissive.
- This family: Apache-2.0.

## Limits

- On diffuse stains the gain over plain SAM is small, they have no edge: the brush, the eraser and the polygon stay
  first class next to it.
- The `sam2.1_hq_hiera_large` checkpoint of the same repository needs other code and is not included.
