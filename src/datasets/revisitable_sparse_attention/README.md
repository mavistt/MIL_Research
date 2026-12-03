# UNI2-h HDF5 adapter

This adapter is isolated from the CAMELYON16 NPY adapter. It reads one HDF5
bag on demand, converts features to float32, preserves coordinates and sample
metadata, and closes the HDF5 handle before returning. The latter is deliberate:
DataLoader workers never share an h5py file handle.

Use `collate_uni2h` for variable-length padded batches. The Phase 2A smoke test
uses `batch_size=1` and only Train/Validation records; Test HDF5 files are not
opened during model development.
