- Segmentation: a fine-tuned U-Net version (`sem-finetune-unet`) exports to ONNX from its version card, as its
  family declared; the request used to be refused with `model_not_exportable` and the card had no button. The file
  gives the softmax of the network with the background plane first, and `model.json` describes the classes in the
  order of the planes, the preprocessing (squash or tiles, with how the windows slide) and how the application reads
  the planes of the classes.
