- SigLIP 2 keeps the near-duplicate groups of DINOv2 (#272): embedding a project with the SigLIP 2 component no
  longer replaces its near-duplicate groups. The 0.95 threshold was chosen on DINOv2 embeddings and joined almost
  every image under SigLIP 2 (1,313 of 1,344 on Magnetic Tile), which made the measure of a SigLIP 2 version and
  the Compare verdict bootstrap over a handful of groups. A component file can now say `"near_duplicates":
  false`; its embed job then leaves `groups.json` as it is.
