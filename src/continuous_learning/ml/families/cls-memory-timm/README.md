# cls-memory-timm

Classification by examples, without training the network: a convolutional network already trained on ImageNet
(ConvNeXt-T or EfficientNet-B0, through timm) describes each image with numbers (embeddings) and a light head
fitted on the examples a person labelled answers for the other images. The same learning as `cls-memory-dinov2`
with another backbone.

## Method

1. **Embeddings.** The component `convnext` or `efficientnet` embeds every image once; each network keeps its
   own cache.
2. **Head and levels.** Shared with the other memory families: `prototype`, `ridge` or `knn` (`auto` by
   leave-one-out), levels in words, the option "Images with no right side up", the measure on the reference
   labels and the card.
3. **Near-duplicate groups.** The embed job groups near-duplicates like the DINOv2 one, with the same cosine
   threshold.

## Variants

| Variant | Network | Default on |
|---|---|---|
| `convnext-t` | ConvNeXt-T (`convnext_tiny.fb_in22k_ft_in1k`) | every device |
| `efficientnet-b0` | EfficientNet-B0 (`efficientnet_b0.ra_in1k`) | |

Two sizes on purpose. This family is the ImageNet CNN of the memory families: ConvNeXt-T as the default and
EfficientNet-B0 as the lightest. Larger CNNs cost much more for each image: ConvNeXt-S and -B take about 2 and
3.5 times the computation of ConvNeXt-T (8.7 and 15.4 against 4.5 GFLOPs at 224 px), and EfficientNet-B1 to
-B4 are made for inputs of 240 to 380 px, where they take about 2 to 11 times the computation of B0. A frozen
network with a light head fitted on a few examples gains little from a bigger supervised CNN; when the images
need a larger network, the self-supervised and image-text families give more for the work: DINOv2 ViT-B/14,
Perception Encoder (up to ViT-L/14) and TIPS (up to L/14).

## Sources and licence

- timm: <https://github.com/huggingface/pytorch-image-models>; code and weights Apache-2.0 (pinned commits and
  SHA-256 in the component files).
- This family: Apache-2.0.

## Limits

- ImageNet features suit natural objects; on textures and defects they are usually weaker than self-supervised
  ones, so compare versions before trusting one.
- The network is frozen; for fine-tuning use `cls-finetune-timm`.
