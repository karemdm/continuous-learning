- "Leave out difficult objects" in Evaluate now also works for polygons and masks. A polygon flagged Difficult is not
  counted as a miss or in n, a mask that matches only it is ignored, and in regions its pixels are not counted; the
  measure reads the saved choice, says how many objects were left out, and a version measured with the other choice
  offers **Measure again**.
