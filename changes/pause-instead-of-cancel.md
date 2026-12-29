- Stopping a process is now **Pause** everywhere (Activity, Models > Runs and Train, the learn panels of Data and
  Label, `jobs pause` in the CLI): it keeps what was done, the process shows as Paused with what it kept, and Resume
  in Activity or Models > Runs goes on from there. A running process that cannot go on from the middle asks first,
  saying it would start again from the beginning. Jobs paused before this change show as Paused too.
