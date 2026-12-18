- A polygon traced from a mask (an accepted segmentation suggestion, Convert to polygon) no longer crosses itself
  or touches its holes, and is simplified with a tolerance by its size: a large object keeps tens of vertices
  instead of hundreds, still filling at least 97% of the mask (IoU).
