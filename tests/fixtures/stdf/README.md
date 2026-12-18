# STDF test fixture

`HY-LOT-04_W01.stdf` is copied unchanged from the tsmap project:

- Upstream: https://github.com/wafertools/tsmap
- Commit: `9214f9b392dab87ed59d79e2704919464b436b76`
- Path: `sample_data/HY-LOT-04_W01.stdf`
- Size: 60,736 bytes
- SHA-256: `26422922dd77bb856bd2e2c338048f6af151bda04f32f3eef06872bbfb761ad2`
- Licence: MIT, Copyright (c) 2026 Paul Robins. The full notice is in `LICENSE-tsmap`.

tsmap's user guide says its sample files are synthetic. This one is one wafer of 145 dies tested
on four sites, written little-endian. Every die passes, so it checks that a file from another
writer reads and reconciles; the retest rules are checked on files built in
`tests/test_retest.py`.
