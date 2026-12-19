# Raw images and data identity

Raw roots may live outside the repository. In the supplied GoPro archive, use `{train,test}/<sequence>/blur_gamma/<frame>.png` and the same frame under `sharp/`. The alternative `blur/` is unused. In the supplied HIDE layout, use `test/test-close-ups/` and `test/test-long-shot/` paired by basename with `GT/`. HIDE training images are omitted. The optional test lists are checked against the observed directories when present. Subset summaries use the observed close-up and long-shot groups.

`prepare-data` decodes and audits all relevant pairs, verifies data identity and publishes canonical JSONL under `data/manifests/`. A source registry is generated under `data/downloads/`. For already-extracted data, enter the original archive, download date and checksum into the registry when independently available.

Sample IDs are NFC logical sharp paths relative to their configured roots, ordered by their UTF-8 bytes. On resume, identical hashes allow new absolute roots. Preflight verifies the actual image bytes against the stored manifest. Do not remove or overwrite a file used by a saved run.

## Deterministic sampling

The public stream identifiers are `deblur-shuffle-v1` and `deblur-crop-v1`. The hash input uses the fixed byte tag `V1_DOMAIN` in place of the package prefix. Only the prefix is mapped. The stream suffix, seed, epoch and sample ID retain their UTF-8 bytes. This preserves the shuffle and paired crop sequence across package renames. See [section 6](../PROJECT_SPEC.md#s06).
