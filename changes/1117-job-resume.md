- A training, a prediction or a measure that the app stopped goes back to the queue at the next start and goes
  on where it stopped: it keeps its job, its run folder and the number of its version, skips the images whose
  file it had written, and goes back once at most. The other jobs still end interrupted, at the time they were
  last written, and what they left behind (an empty version folder, a run folder) is removed at start.
