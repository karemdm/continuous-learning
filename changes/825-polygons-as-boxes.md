- Import with boxes: a YOLO-seg folder (one polygon per object) is no longer a dead end. The preview offers
  "Turn the polygons into their boxes", which imports the smallest box that holds each polygon
  (`polygons_as_boxes` in the preview and the import body); without it the polygons are still refused as
  `box_shape`, and the primary button is now disabled when nothing would be imported.
