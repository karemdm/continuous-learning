# int-sam21

Click-to-segment while labelling: a click, a box or both on an image give masks from SAM 2.1. It is an annotation
helper, not an annotation type: an accepted mask is a label of the person, and the family has no model versions,
no artefact and no verdict.

## Method

1. **Encode.** The SAM 2.1 image encoder runs once per image, as an `ml_sam_encode` job on the lane of the device;
   the embedding and the high-resolution features are cached in `cache/sam/sam21/<variant>/` (half precision by
   default) and shared with the families that use the `sam21` component.
2. **Decode.** A warm worker (`serve` mode) keeps the network loaded while the annotation view is open; each
   request runs only the prompt encoder and the mask decoder on the cached embedding. One or two prompts give
   three candidates (`multimask`), more prompts give the best one.
3. **Accept.** The screen shows the candidates as suggestions; only the one the person accepts is saved, as a
   `human` mask. A label of the person is never replaced.

## Variants

| Variant | SAM 2.1 | Default |
|---|---|---|
| `tiny` | Hiera-T | CPU |
| `small` | Hiera-S | GPU |
| `base_plus` | Hiera-B+ | |
| `large` | Hiera-L | |

## Sources and licence

- SAM 2.1: Ravi et al., "SAM 2: Segment Anything in Images and Videos", 2024; code and weights Apache-2.0,
  <https://github.com/facebookresearch/sam2>.
- Clicks to IoU 0.9: the NoC protocol of the interactive segmentation literature (each click on the largest
  error).
- This family: Apache-2.0.

## Limits

- On diffuse stains and textures SAM tends to take the whole part or an arbitrary piece: the brush, the eraser and
  the polygon stay first class next to it.
- The first click on an image waits for its encoder; the next image is prepared ahead.
