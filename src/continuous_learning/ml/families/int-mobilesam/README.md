# int-mobilesam

Click-to-segment in fast mode: a click, a box or both on an image give masks from MobileSAM, next to SAM 2.1
(`int-sam21`). It is an annotation helper, not an annotation type: an accepted mask is a label of the person, and
the family has no model versions, no artefact and no verdict.

## Method

MobileSAM keeps the prompt encoder and the mask decoder of SAM and replaces the image encoder with a small ViT
(TinyViT, 9.66 M parameters in all), so the encoder step per image is lighter. The protocol is the one of
`int-sam21`:

1. **Encode.** The encoder runs once per image, as an `ml_sam_encode` job on the lane of the device; the embedding
   is cached in `cache/sam/mobilesam/vit_t/` (half precision by default).
2. **Decode.** A warm worker keeps the network loaded while the annotation view is open; each request runs only the
   prompt encoder and the mask decoder on the cached embedding.
3. **Accept.** Only the mask the person accepts is saved, as a `human` mask.

The S tool switches between SAM 2.1 and MobileSAM. `bench --family int-mobilesam` records the encoder time per
image, the decoder time per click and the clicks to IoU 0.9, as for `int-sam21`.

## Variants

| Variant | Encoder | Default |
|---|---|---|
| `vit_t` | TinyViT-5M | all devices |

## Sources and licence

- MobileSAM: Zhang et al., "Faster Segment Anything: Towards Lightweight SAM for Mobile Applications", 2023;
  code Apache-2.0, <https://github.com/ChaoningZhang/MobileSAM>.
- Weights: `mobile_sam.pt`, pinned from the Hugging Face repository `dhkim2810/MobileSAM` (card: MIT); the same file
  ships in the code repository (Apache-2.0). Both are permissive; the licence is verified.
- This family: Apache-2.0.

## Limits

- The mask quality is below SAM 2.1 (a lighter encoder); use `int-sam21` when the edge matters.
- Same limits as `int-sam21` on diffuse stains and textures.
