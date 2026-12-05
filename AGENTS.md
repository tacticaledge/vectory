# Python package releases

- Include a package version update and release whenever changing the installable
  library or CLI, so `pip install --upgrade vectoryai` receives the merged behavior.
- Update `components.__version__` and the corresponding CLI version assertion.
- Run the package build, distribution validation, tests, and pull-request review
  before merging. Release the reviewed merge through the existing
  `Publish Python Package` workflow using a matching version tag.
- Verify the wheel and source distribution on PyPI and the configured internal
  package mirror. Report publication only after verifying the published version.
