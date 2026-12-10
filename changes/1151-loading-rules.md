- The test suite passes again after the loading shape change: the placeholder is drawn by a helper of its own (the
  size rules allow no named function inside another), and the Label page test expects the call that draws it at once
  (#1151).
