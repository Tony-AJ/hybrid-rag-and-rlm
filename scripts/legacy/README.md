# Legacy scripts

Pre-product scratch and smoke-test scripts that used to sit in the repository root.
They are kept for reference and are not part of the application, CI or the research
reproduction package. Run them from the repository root as modules so the root
packages import, for example:

```
python -m scripts.legacy.devforge_test_case
```

Several expect a running API on `localhost:8000` or a populated `db/` directory.
