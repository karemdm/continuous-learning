- The Activity panel says which step of a job is running ("Training the model · Predicting the images") and the
  percentage of that step, instead of a bar that fills up once per step; the steps the app does itself (the
  download of the weights, measuring, writing the version and the suggestions) are named too, so the row never sits at
  100% with nothing said. The time left is now counted per step. Every download of weights now reports bytes,
  click-to-segment preparation and the example download have a name in the panel, and the anomaly families
  EfficientAD and Dinomaly say they score the images, not that they read the Normal ones, while they predict.
