"""MDX-C model families for `convert.py`: each module builds its model's stages and the backend variants.

A family module defines:

    CPU_STAGE_PASS   the stage pass that feeds the exports runs on CPU whatever `--device` says
    VERIFY_PLANS     every coarse plan is run end to end on ORT CPU by default (else only with `--verify-plans`)
    rewrites()       context manager: family-specific source rewrites active while tracing and exporting
    build_stages(info, model, audio, spec) -> [Stage]
    variants(tmp_dir, stages, trace_args, shapes) -> Plans: backend graphs (R7, R9) and coarse plans (R10),
                     called after every stage graph is exported, inside the rewrites
    compose_whole(tmp_dir, stages, shapes, whole) -> chunk rows: only families whose Plans has `whole`, called
                     once the stage memory is measured
"""

from dataclasses import dataclass, field

from sabiconv.stages import Stage


@dataclass
class Plans:
    """`plans`: (backends, DirectML graph fusion, stage chain) per coarse plan (manifest `plans`). `pool_factor`: a
    measured DirectML/CPU pool factor (manifest `poolFactor`), when the planner's 3x is too low. `whole`: a coarse
    stage `compose_whole` writes after the stage memory is measured."""

    plans: list = field(default_factory=list)
    pool_factor: int | None = None
    whole: Stage | None = None
