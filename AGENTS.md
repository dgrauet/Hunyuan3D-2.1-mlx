# AGENTS.md

Fork of [Tencent-Hunyuan/Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) adding native Apple MLX inference (Apple Silicon) for the full pipeline: Stage 1 shape generation (image → mesh) and Stage 2 PBR texture synthesis (mesh + image → textured GLB).

## Iso-upstream rule (hard constraint)

This fork must stay trivially mergeable with upstream:

- **Never modify upstream PyTorch files.** All MLX code lives in additive `*_mlx.py` files (or `*_mlx/` packages) next to the upstream file they mirror, with the same module/class/method structure so a side-by-side diff shows only PyTorch↔MLX op substitutions.
- Config defaults must match the PyTorch reference exactly. Any deviation hides a port bug — match first, optimize only for a documented framework constraint (e.g. a Metal command-buffer budget), and drop the deviation once the constraint is gone.
- **Iso-upstream includes the runtime execution config, not just code structure**: dtype policy (upstream runs both stages in fp16 end-to-end), device semantics, scheduler precision islands. MLX type promotion is stricter than PyTorch's (0-d arrays are not weak like torch scalar tensors), so a single fp32 constant silently upcasts everything downstream — verify actual kernel dtypes with `smeltr record` + op summary after any pipeline change, don't trust the code diff.
- Keep `git fetch upstream` clean: the only tolerated upstream edits are the README MLX section and appended MLX deps in `hy3dshape/requirements.txt`.
- **Fidelity beats visual preference.** When the port's output differs from upstream, align it with upstream even if the deviation looks as good or better (a darker UniPC back view, a different UV inpainting); show the before/after, but keep a deviation only for a documented framework constraint. Every past "improvement" hid a port bug (`docs/forward_pass.md`).

## MLX pitfalls seen here

- `nn.Upsample(mode="linear")` returns fp32 for fp16 input: it made the DINO context fp32 and one CFG pass in three ran in fp32 (fixed in #16). Cast back after it.
- A memory peak read from the MLX allocator includes its buffer cache (freed buffers kept up to the limit): the 25 GB once blamed on RealESRGAN was cache, live arrays peak at ~10 GB during paint diffusion. Cap it with `mx.set_cache_limit`, don't tile for it.

## Workflow

- `main` is strictly protected: **no direct pushes**, even for admins. Branch → PR → green `unit-tests` check → merge.
- Commit messages follow **Conventional Commits** (enforced by the `commit-lint` CI job on PRs).
- All repo content — code, comments, docs, config strings — is written in **English**.
- Governance: intendant (`.intendant.toml`, advisory). Docs: `docs/forward_pass.md` (porting principle), `docs/adr/`.

## Tests

```bash
# Unit suite (~2 s, no weights needed) — this is what CI runs
.venv/bin/python -m pytest -q hy3dshape/tests hy3dpaint/tests \
  --ignore=hy3dpaint/tests/test_e2e_paint.py \
  --ignore=hy3dpaint/tests/test_e2e_mesh.py
```

- `.venv` is a uv-managed Python 3.12 env (`uv pip install --python .venv/bin/python <pkg>`); it has no pip.
- e2e scripts (`tests/test_stage1_to_stage2.py`, `hy3dpaint/tests/test_e2e_*.py`) need converted weights (HF `dgrauet/hunyuan3d-2.1-mlx`, override with `HUNYUAN3D_MLX_WEIGHTS_DIR`) and a real GPU — run manually, not in CI.
- Parity vs PyTorch (torch is a dev-only dep): `hy3dpaint/tests/compare_paint_pipeline_pytorch.py` runs the reference paint pipeline and the MLX one on the same inputs and noise; `hy3dpaint/tests/compare_mlx_pytorch.py` covers the plain UNet layer by layer. Validated status lives in `hy3dpaint/tests/DEBUGGING_STATUS.md`.
- Root `conftest.py` falls back to the MLX CPU backend when Metal is unavailable (CI runners).

## CI and the macOS runner budget

GitHub's macOS runners are scarce (jobs can queue for hours), so the macOS jobs in
`.github/workflows/ci.yml` are a final check, not the development loop: run the full
local gate before pushing and push a pull request once it is ready, not every commit.
They run on pull requests that change code, and with the full matrix on release PRs,
weekly and on demand (`gh workflow run CI`); they are skipped on draft PRs, docs-only
changes and pushes to `main`. Policy: `.github/scripts/ci-plan.sh`.

The repository owner can replace the macOS job of a pull request by a local run: when the
head commit carries a successful `local/macos (default)` status from the owner's account,
the plan job skips it. The status comes from [mac-gate](https://github.com/dgrauet/mac-gate),
run before pushing, and is tied to the commit: each new push needs a new run. Contributors
have nothing to do: without the status, the macOS job runs as usual. The weekly run always
uses GitHub's runners.
