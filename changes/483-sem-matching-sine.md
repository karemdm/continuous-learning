- SINE regions family (#483): `sem-matching-sine` draws the region of a few of your masks on a new image with
  SINE (a frozen DINOv2 ViT-L/14 and a matching transformer), with no training (GPU only, experimental, research
  only). New component `sine`, the checkpoint of the authors from Google Drive, pinned by SHA-256.
- A weights download that gets a web page instead of the file (a download limit or a notice of the host) now
  stops with a clear error, `weights_host_refused`, and keeps nothing.
