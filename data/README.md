# data/

Only `sample/` is in git. Everything else lives in the team Google Drive and is synced locally:

- `raw/<source>/`: downloaded public datasets, read-only.
- `processed/<source>/{images,labels}/`: output of `python -m robotaxi_data.convert_<source>`.
- `val_golden/{images,labels}/`: our human-reviewed validation set (real Vietnamese streets only).
