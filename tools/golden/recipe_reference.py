"""UVR's recipe steps around the separators (separate.py), run verbatim on stem files for parity references.

    recipe_reference.py denoiser --model <uvr>/models/VR_Models/<name>.pth --input <stem.wav> --out <dir>
                                 [--deverb] [--rest-of <mix.wav>] [--mix <mix.wav>] [--device cuda|cpu]
    recipe_reference.py rebalance --vocals <v.wav> [--inst <i.wav>] [--rate 0.9] [--subtype PCM_16|FLOAT] --out <o.wav>
    recipe_reference.py split --vocals <v.wav> [--inst <i.wav>] --primary <p.wav> --secondary <s.wav>
                              --primary-name backing_only|lead_only [--rebalance] [--save-inst]
                              [--order primary-first|secondary-first] [--subtype FLOAT] --base <name> --out <dir>

`denoiser` is `vr_denoiser` (deverber: `UVR-DeEcho-DeReverb.pth` with `4band_v3`, writes
`<base>_deverbed.wav` / `<base>_reverb_only.wav` as `deverb_vocals` names them; denoiser:
`UVR-DeNoise-Lite.pth`, writes `<base>_denoised.wav`). `--rest-of MIX` is `SeperateMDX.demix`'s
path for "No X"/Instrumental models: `mix - vr_denoiser(mix - stem)`; `--mix MIX` also writes
`<base>_rest.wav` = `mix - out` (the secondary stem UVR derives after denoising). The input stem is
read as UVR holds it in memory (float32 files are exact): `[2, samples]` for the denoiser, `[samples,
2]` for the deverber (`write_audio`'s `stem_source`).

`rebalance` is `process_chain_model`'s input to the vocal splitter: `reduce_mix_bv(inst, vocals,
rate)` (or the vocals as they are without `--rate`), written in `--subtype` (VR splitters read it
through `spec_utils.write_array_to_mem(subtype=wav_type_set)`; MDX ones take the array: FLOAT).

`split` is the splitter's `write_audio` (`save_voc_split_vocal` / `save_voc_split_instrumental`,
`is_bv_model_rebalenced`): from the splitter's two stems (its reference run on the `rebalance`
output) it writes `<base>_(Vocals_<stem>).wav` and, with `--save-inst`,
`<base>_(Instrumental_with_<lead|backing>_vocals).wav`. Outputs are float32.

The functions are the vendored `tools/vendor/uvr` modules (unmodified) with librosa 0.9.2's API from
`librosa09.py`; `vr_denoiser` and `loading_mix` are separate.py's, copied with the GUI plumbing removed.
"""

import argparse
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sabiconv import guard, uvr as uvr_mod, vr_uvr  # noqa: E402
import librosa09  # noqa: E402

LEAD_VOCAL_STEM, BV_VOCAL_STEM = "lead_only", "backing_only"


def read(path):
    """[2, samples] float32, as librosa.load(sr=44100, mono=False) returns a 44.1 kHz file."""
    y, _ = librosa09.load(path, sr=44100, mono=False)
    return np.asfortranarray([y, y]) if y.ndim == 1 else y


def write(path, source, subtype="FLOAT"):
    """`source` [samples, 2] in `subtype` (UVR's `wav_type_set`)."""
    sf.write(path, np.asarray(source, dtype=np.float32), 44100, subtype=subtype)


def loading_mix(X, mp):  # separate.py
    from lib_v5 import spec_utils
    X_wave, X_spec_s = {}, {}
    bands_n = len(mp.param['band'])
    for d in range(bands_n, 0, -1):
        bp = mp.param['band'][d]
        wav_resolution = 'polyphase'  # bp['res_type']
        if d == bands_n:  # high-end band
            X_wave[d] = X
        else:  # lower bands
            X_wave[d] = librosa09.resample(X_wave[d + 1], mp.param['band'][d + 1]['sr'], bp['sr'], res_type=wav_resolution)
        X_spec_s[d] = spec_utils.wave_to_spectrogram(X_wave[d], bp['hl'], bp['n_fft'], mp, band=d, is_v51_model=True)
    X_spec = spec_utils.combine_spectrograms(X_spec_s, mp)
    del X_wave, X_spec_s
    return X_spec


def vr_denoiser(X, device, uvr, hop_length=1024, n_fft=2048, cropsize=256, is_deverber=False, model_path=None):  # separate.py
    from lib_v5 import spec_utils
    from lib_v5.vr_network import nets_new
    from lib_v5.vr_network.model_param_init import ModelParameters
    batchsize = 4
    if is_deverber:
        nout, nout_lstm = 64, 128
        mp = ModelParameters(os.path.join(uvr, 'lib_v5', 'vr_network', 'modelparams', '4band_v3.json'))
        n_fft = mp.param['bins'] * 2
    else:
        mp = None
        hop_length = 1024
        nout, nout_lstm = 16, 128
    model = nets_new.CascadedNet(n_fft, nout=nout, nout_lstm=nout_lstm)
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.to(device)
    if mp is None:
        X_spec = spec_utils.wave_to_spectrogram_old(X, hop_length, n_fft)
    else:
        X_spec = loading_mix(X.T, mp)
    X_mag = np.abs(X_spec)
    X_phase = np.angle(X_spec)
    n_frame = X_mag.shape[2]
    pad_l, pad_r, roi_size = spec_utils.make_padding(n_frame, cropsize, model.offset)
    X_mag_pad = np.pad(X_mag, ((0, 0), (0, 0), (pad_l, pad_r)), mode='constant')
    X_mag_pad /= X_mag_pad.max()
    X_dataset = []
    patches = (X_mag_pad.shape[2] - 2 * model.offset) // roi_size
    for i in range(patches):
        start = i * roi_size
        X_dataset.append(X_mag_pad[:, :, start:start + cropsize])
    X_dataset = np.asarray(X_dataset)
    model.eval()
    with torch.no_grad():
        mask = []
        for i in range(0, patches, batchsize):
            X_batch = torch.from_numpy(X_dataset[i: i + batchsize]).to(device)
            pred = model.predict_mask(X_batch)
            pred = pred.detach().cpu().numpy()
            pred = np.concatenate(pred, axis=2)
            mask.append(pred)
        mask = np.concatenate(mask, axis=2)
    mask = mask[:, :, :n_frame]
    if is_deverber:
        v_spec = mask * X_mag * np.exp(1.j * X_phase)
        y_spec = (1 - mask) * X_mag * np.exp(1.j * X_phase)
    else:
        v_spec = (1 - mask) * X_mag * np.exp(1.j * X_phase)
    if mp is None:
        wave = spec_utils.spectrogram_to_wave_old(v_spec, hop_length=1024)
    else:
        wave = spec_utils.cmb_spectrogram_to_wave(v_spec, mp, is_v51_model=True).T
    wave = spec_utils.match_array_shapes(wave, X)
    if is_deverber:
        wave_2 = spec_utils.cmb_spectrogram_to_wave(y_spec, mp, is_v51_model=True).T
        wave_2 = spec_utils.match_array_shapes(wave_2, X)
        return wave, wave_2
    return wave


def cmd_denoiser(a, uvr):
    torch.set_grad_enabled(False)
    device = guard.torch_device(a.device, 6)
    os.makedirs(a.out, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.input))[0]
    stem = read(a.input)
    if a.deverb:
        deverbed, reverb = vr_denoiser(stem.T, device, uvr, is_deverber=True, model_path=a.model)
        write(os.path.join(a.out, f"{base}_deverbed.wav"), deverbed)
        write(os.path.join(a.out, f"{base}_reverb_only.wav"), reverb)
        return
    if a.rest_of:
        mix = read(a.rest_of)
        out = mix - vr_denoiser(mix - stem, device, uvr, model_path=a.model)
    else:
        out = vr_denoiser(stem, device, uvr, model_path=a.model)
    write(os.path.join(a.out, f"{base}_denoised.wav"), out.T)
    if a.mix:
        from lib_v5 import spec_utils
        mix = read(a.mix)
        write(os.path.join(a.out, f"{base}_rest.wav"), (mix - spec_utils.match_array_shapes(out, mix)).T)


def cmd_rebalance(a):
    from lib_v5 import spec_utils
    vocals = read(a.vocals).T
    if a.rate:
        source = spec_utils.reduce_mix_bv(read(a.inst).T, vocals, reduction_rate=a.rate)
    else:
        source = vocals
    sf.write(a.out, source, 44100, subtype=a.subtype)


def cmd_split(a):
    from lib_v5 import spec_utils
    master_vocal = read(a.vocals).T
    master_inst = read(a.inst).T if a.inst else None
    secondary_name = LEAD_VOCAL_STEM if a.primary_name == BV_VOCAL_STEM else BV_VOCAL_STEM
    stems = [(a.primary_name, read(a.primary).T), (secondary_name, read(a.secondary).T)]
    if a.order == "secondary-first":
        stems.reverse()
    os.makedirs(a.out, exist_ok=True)
    path = lambda stem, split: os.path.join(a.out, f"{a.base}_({stem}_{split}).wav")  # noqa: E731
    save_inst = a.save_inst and master_inst is not None
    for stem_name, stem_source in stems:  # write_audio of the splitter
        is_bv_model_lead = a.rebalance and stem_name == LEAD_VOCAL_STEM
        is_bv_rebalance_lead = a.rebalance and stem_name == BV_VOCAL_STEM
        if is_bv_rebalance_lead:
            master_voc_source = spec_utils.match_array_shapes(master_vocal, stem_source, is_swap=True)
            bv_rebalance_lead_source = stem_source - master_voc_source
        if is_bv_model_lead:
            continue
        write(path("Vocals", stem_name), stem_source, a.subtype)
        if is_bv_rebalance_lead:
            write(path("Vocals", LEAD_VOCAL_STEM), bv_rebalance_lead_source, a.subtype)
        if save_inst:
            def inst(name, source, invert=False):
                tag = "with_lead_vocals" if name == LEAD_VOCAL_STEM else "with_backing_vocals"
                source = -source if invert else source
                write(path("Instrumental", tag), spec_utils.combine_arrarys([master_inst, source], is_swap=True), a.subtype)
            inst(stem_name, stem_source)
            if is_bv_rebalance_lead:
                inst(LEAD_VOCAL_STEM, bv_rebalance_lead_source, invert=True)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--uvr-dir", default=None, help="UVR install (default: $SABITORI_UVR_DIR)")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("denoiser")
    d.add_argument("--model", required=True)
    d.add_argument("--input", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--deverb", action="store_true")
    d.add_argument("--rest-of")
    d.add_argument("--mix")
    d.add_argument("--device", choices=["cuda", "cpu"], default=None)
    r = sub.add_parser("rebalance")
    r.add_argument("--vocals", required=True)
    r.add_argument("--inst")
    r.add_argument("--rate", type=float, default=0.0)
    r.add_argument("--subtype", default="FLOAT")
    r.add_argument("--out", required=True)
    s = sub.add_parser("split")
    s.add_argument("--vocals", required=True)
    s.add_argument("--inst")
    s.add_argument("--primary", required=True)
    s.add_argument("--secondary", required=True)
    s.add_argument("--primary-name", required=True, choices=[LEAD_VOCAL_STEM, BV_VOCAL_STEM])
    s.add_argument("--rebalance", action="store_true")
    s.add_argument("--save-inst", action="store_true")
    s.add_argument("--order", choices=["primary-first", "secondary-first"], default="primary-first")
    s.add_argument("--base", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--subtype", default="FLOAT", help="output subtype (UVR wav_type_set)")
    a = p.parse_args()
    guard.start_ram_watchdog()
    uvr = uvr_mod.uvr_dir(a.uvr_dir)
    vr_uvr.setup(uvr)
    {"denoiser": lambda: cmd_denoiser(a, uvr), "rebalance": lambda: cmd_rebalance(a), "split": lambda: cmd_split(a)}[a.cmd]()


if __name__ == "__main__":
    main()
