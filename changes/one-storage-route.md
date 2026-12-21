- API: the caches have one route, `/api/storage`. Its report also lists each weights file and the embeddings of
  each project, `POST /api/storage/embeddings/clear?project=<id>` clears one project, and every clear answers
  the `kind` and the `bytes` it freed. `/api/cache` is gone.
