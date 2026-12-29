"""MDX-C model families for `convert.py`: each module builds its model's stages and the backend variants.

A family module defines:

    GEOMETRY         the STFT the model runs, read from the built module by `convert.py` Geometry: "roformer"
                     (`stft_kwargs`), "scnet" (`stft_config`, rect window, padRight), "mdx23c" (`stft`), "bandit"
                     (torchaudio Spectrogram), or a function (model, chunk) -> {n_fft, hop, win, normalized, window,
                     pad_right[, pad_mode, normalization]} in the manifest's terms; `wave_input`: the graph also reads
                     the chunk's waveform as `mix`
    CPU_STAGE_PASS   the stage pass that feeds the exports runs on CPU whatever `--device` says
    VERIFY_PLANS     every coarse plan is run end to end on ORT CPU by default (else only with `--verify-plans`)
    rewrites()       context manager: family-specific source rewrites active while tracing and exporting
    build_stages(info, model, audio, spec) -> [Stage]
    variants(tmp_dir, stages, trace_args, shapes) -> Plans: backend graphs (R7, R9) and coarse plans (R10),
                     called after every stage graph is exported, inside the rewrites
    compose_whole(tmp_dir, stages, shapes, whole) -> chunk rows: only families whose Plans has `whole`, called
                     once the stage memory is measured

An MSST-only family (a checkpoint from `tools/hf/models.json` with an `msst` block, `convert.py --msst`) is the
module `convert.py` FAMILIES names for its MSST model_type and also defines `build_msst(info) -> torch.nn.Module`
(the class as MSST's get_model_from_config builds it from `info.cfg`; `sabiconv.msst.build_model` loads the weights);
its model sources are vendored from MSST @ `sabiconv.msst.MSST_COMMIT` into `tools/vendor/msst/models/`.
"""

from dataclasses import dataclass, field

from sabiconv.stages import Stage


@dataclass
class Plans:
    """`plans`: (backends, DirectML graph fusion, stage chain) per coarse plan (manifest `plans`). `pool_factor`: a
    measured DirectML/CPU pool factor (manifest `poolFactor`), when the planner's 3x is too low. `whole`: a coarse
    stage `compose_whole` writes after the stage memory is measured. `stages_pool_factor`: a measured DirectML/CPU
    pool factor for the stage list itself (manifest `stagesPoolFactor`)."""

    plans: list = field(default_factory=list)
    pool_factor: int | None = None
    whole: Stage | None = None
    stages_pool_factor: int | None = None
