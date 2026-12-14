- Importing and exporting boxes and polygons keeps the Occluded, Truncated and Difficult flags: Pascal VOC
  (`difficult`, `truncated`, `occluded`), COCO (`iscrowd` reads as Difficult; `attributes` on export), CVAT XML
  (`occluded` and attributes) and LabelMe (`flags`). The import preview and report count the boxes by flag instead of
  saying the marks are ignored, and a COCO crowd box is imported as a Difficult box instead of being refused.
