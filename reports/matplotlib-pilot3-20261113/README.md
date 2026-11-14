# Matplotlib pilot, 13 November 2026

Six episodes, three predeclared issues per model, 30-turn cap. B0 and B1 each resolved 0/3. All six patches were applied and graded. B0 stopped on loop detection in all three episodes; B1 completed without an agent error. B1 fixed the target test for 24149 but failed 36 existing tests.

Per-issue reference and negative controls passed on the unmodified prebuilt images. Actual execution uses frozen v2 source. A launcher flag collision required recorded direct invocation of the same validating grading helper; saved inference was not repeated. Each grading attempt retains its initial launch error, recovery command, timings, test output and report. Future v3 uses JSON argument transport and has no pilot results.

Full backup: `/Users/mishagarg/Downloads/matplotlib-pilot3-results-20261113.tar.gz`. It includes raw trajectories, patches, controls, grading evidence, actual source and host logs.

SHA-256: `2dde9d5e6eab35d7b2b8c974e71e39ca69cd2dd5b70f96861347237ea7203573`. All saved stage artifacts and evidence inventories were verified after transfer (287 evidence files).

The model server and test containers were stopped. The EC2 instance remains running at the supplied $1.25/hour rate until stopped or terminated by the user.
