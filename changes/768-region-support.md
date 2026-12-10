- Segmentation: the region families by example (`sem-matching-patchknn`, `-insid3`, `-frost` and `-seggpt`)
  also score each image they learned from that is marked complete or has a class marked absent, leaving that
  image out (`support.regions/`), so the Likely level of regions can be calibrated with fewer validation
  images (#768).
