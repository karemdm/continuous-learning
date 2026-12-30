- Security: the check that keeps exports, imports, New folder and archives out of the data folder of the app
  now sees through `\\?\`, `\\.\` and `\\localhost\C$` spellings, junctions and links; the rows of a labelled
  CSV are no longer read inside the data folder of the app or on a network share other than the CSV's (they
  are reported as not found), and a CSV inside the data folder is refused.
