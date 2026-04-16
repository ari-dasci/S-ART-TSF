# Release Checklist

## Correctness
- Forward path runs with expected tensor ranks
- Output shapes match documented contract
- No hardcoded device assumptions

## Test Coverage
- Initialization test present
- Forward pass test present
- Explicit shape assertion test present
- Targeted test file executes successfully

## Documentation
- README model section updated and sorted alphabetically
- Paper link included
- Usage snippet reflects current constructor and forward signature
- Demo notebook executes key cells without errors

## Risk Scan
- Memory hotspots reviewed for 8GB VRAM constraints
- Optional mixed precision or checkpointing considered where relevant
- Public API changes documented if introduced
