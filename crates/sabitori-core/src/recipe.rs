//! What a job runs on each input: a [`Recipe`] (one model, or an ensemble of
//! models) plus the [`Chain`] UVR wraps around every main model (secondary
//! models, the vocal splitter, the deverb and denoise models). The settings
//! mirror UVR's GUI options; [`crate::separate::Separator`] runs them the way
//! UVR's `separate.py` / `UVR.py` do.

use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::{ensemble::Algorithm, mdx::MdxOptions, vr::VrOptions};

/// `gui_data/constants.py` stem names the recipes refer to.
pub const VOCALS: &str = "Vocals";
pub const INSTRUMENTAL: &str = "Instrumental";
/// `ALL_STEMS`: a multi-stem model writing every stem.
pub const ALL_STEMS: &str = "All Stems";
/// `LEAD_VOCAL_STEM` / `BV_VOCAL_STEM`: the vocal splitter's stems (file tags).
pub const LEAD: &str = "lead_only";
pub const BACKING: &str = "backing_only";
/// `LEAD_VOCAL_STEM_LABEL` / `BV_VOCAL_STEM_LABEL`: their labels (deverb choice, messages).
pub const LEAD_LABEL: &str = "Lead Vocals";
pub const BACKING_LABEL: &str = "Backing Vocals";

/// One model, or several whose stems are ensembled.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum Recipe {
    /// An MDX-Net `.onnx`, or a converted MDX-C, VR or Apollo folder.
    Single { model: PathBuf },
    /// UVR's "Ensemble Mode".
    Ensemble(Ensemble),
}

impl Recipe {
    /// The main models, in run order.
    pub fn models(&self) -> &[PathBuf] {
        match self {
            Recipe::Single { model } => std::slice::from_ref(model),
            Recipe::Ensemble(e) => &e.models,
        }
    }
}

/// UVR's "Ensemble Mode": every model separates the input, then the stems of
/// the same name are combined (`UVR.py` `Ensembler`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Ensemble {
    pub models: Vec<PathBuf>,
    pub stems: EnsembleStems,
    /// A stem pair takes UVR's `ENSEMBLE_TYPE` pair `"<primary>/<secondary>"`
    /// (e.g. `"Max Spec/Min Spec"`); "all stems" one of `"Max Spec"`,
    /// `"Min Spec"`, `"Average"` for every stem.
    pub algorithm: String,
    /// UVR "Ensemble Wavforms": Min/Max pick samples instead of spectrogram bins.
    #[serde(default)]
    pub wave: bool,
    /// UVR "Save All Outputs" (on by default): each model's stems are kept in
    /// `<out>/Ensembled_Outputs_<unix time>/<input>_<model>_(<stem>)`.
    #[serde(default = "save_all_default")]
    pub save_all: bool,
}

fn save_all_default() -> bool {
    true
}

/// UVR's "Main Stem Pair" choice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum EnsembleStems {
    /// e.g. `Vocals/Instrumental`: each model's primary and secondary stem.
    Pair { primary: String, secondary: String },
    /// "4 Stem Ensemble" / "Multi-stem Ensemble": every stem two or more models write.
    All,
}

impl Ensemble {
    /// The algorithms for the primary and the secondary stem (equal for [`EnsembleStems::All`]).
    pub fn algorithms(&self) -> Result<(Algorithm, Algorithm)> {
        match &self.stems {
            EnsembleStems::Pair { .. } => Algorithm::from_uvr_pair(&self.algorithm)
                .with_context(|| format!("ensemble algorithm {:?} is not a pair such as \"Max Spec/Min Spec\"", self.algorithm)),
            EnsembleStems::All => {
                let a = Algorithm::from_uvr(&self.algorithm).with_context(|| {
                    format!("ensemble algorithm {:?} is not one of \"Max Spec\", \"Min Spec\", \"Average\"", self.algorithm)
                })?;
                Ok((a, a))
            }
        }
    }
}

/// UVR's per-model processing around each main model.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Chain {
    #[serde(default)]
    pub secondary: SecondaryModels,
    #[serde(default)]
    pub vocal_split: Option<VocalSplit>,
    #[serde(default)]
    pub deverb: Option<Deverb>,
    /// UVR "Denoise Output: Denoise Model": `UVR-DeNoise-Lite` converted with a
    /// 256 window (`vr::DENOISER_WINDOW`). Implies "Standard" denoising for MDX-Net models, as in UVR.
    #[serde(default)]
    pub denoise_model: Option<PathBuf>,
}

impl Chain {
    pub fn is_empty(&self) -> bool {
        self.secondary.is_empty() && self.vocal_split.is_none() && self.deverb.is_none() && self.denoise_model.is_none()
    }
}

/// UVR's secondary model settings, one table per architecture (MDX-Net and
/// MDX-C share UVR's MDX table).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SecondaryModels {
    #[serde(default)]
    pub mdx: StemClassModels,
    #[serde(default)]
    pub vr: StemClassModels,
}

impl SecondaryModels {
    pub fn is_empty(&self) -> bool {
        self.mdx.is_empty() && self.vr.is_empty()
    }
}

/// A secondary model per UVR stem class of the main model's primary stem.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StemClassModels {
    #[serde(default)]
    pub voc_inst: Option<SecondaryModel>,
    #[serde(default)]
    pub other: Option<SecondaryModel>,
    #[serde(default)]
    pub drums: Option<SecondaryModel>,
    #[serde(default)]
    pub bass: Option<SecondaryModel>,
}

impl StemClassModels {
    pub fn is_empty(&self) -> bool {
        StemClass::ALL.iter().all(|&c| self.get(c).is_none())
    }

    pub fn get(&self, class: StemClass) -> Option<&SecondaryModel> {
        match class {
            StemClass::VocInst => self.voc_inst.as_ref(),
            StemClass::Other => self.other.as_ref(),
            StemClass::Drums => self.drums.as_ref(),
            StemClass::Bass => self.bass.as_ref(),
        }
    }

    pub fn set(&mut self, class: StemClass, model: SecondaryModel) {
        *match class {
            StemClass::VocInst => &mut self.voc_inst,
            StemClass::Other => &mut self.other,
            StemClass::Drums => &mut self.drums,
            StemClass::Bass => &mut self.bass,
        } = Some(model);
    }
}

/// `process_secondary_stem`: the main model's stem becomes
/// `stem * scale + secondary model's stem * (1 - scale)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SecondaryModel {
    pub model: PathBuf,
    pub scale: f64,
}

/// `UVR.py` `process_determine_secondary_model`: the table row a main model's primary stem picks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StemClass {
    VocInst,
    Other,
    Drums,
    Bass,
}

impl StemClass {
    pub const ALL: [Self; 4] = [Self::VocInst, Self::Other, Self::Drums, Self::Bass];

    pub fn of(primary_stem: &str) -> Option<Self> {
        Some(match primary_stem {
            "Vocals" | "Instrumental" => Self::VocInst,
            "Other" | "No Other" => Self::Other,
            "Drums" | "No Drums" => Self::Drums,
            "Bass" | "No Bass" => Self::Bass,
            _ => return None,
        })
    }

    /// UVR's default `*_secondary_model_scale`.
    pub fn default_scale(self) -> f64 {
        match self {
            Self::VocInst => 0.9,
            Self::Other => 0.7,
            Self::Drums | Self::Bass => 0.5,
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "voc-inst" | "vocinst" | "vocals" | "instrumental" => Self::VocInst,
            "other" => Self::Other,
            "drums" => Self::Drums,
            "bass" => Self::Bass,
            _ => bail!("stem class must be voc-inst, other, drums or bass, not {s:?}"),
        })
    }
}

/// UVR's "Vocal Splitter": a model run on the main model's vocals that splits
/// them into lead and backing vocals (`process_chain_model`).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VocalSplit {
    pub model: PathBuf,
    /// UVR "Save Split Instrumentals": also write the instrumental plus each split stem.
    #[serde(default)]
    pub save_inst: bool,
}

/// UVR's "Deverb Vocals" (`deverb_vocals`): `UVR-DeEcho-DeReverb` converted
/// with a 256 window (`vr::DENOISER_WINDOW`), run on the chosen vocal stems.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Deverb {
    pub model: PathBuf,
    pub stems: DeverbStems,
}

/// `DEVERB_MAPPER`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DeverbStems {
    /// "Main Vocals Only"
    Main,
    /// "Lead Vocals Only"
    Lead,
    /// "Backing Vocals Only"
    Backing,
    /// "All Vocal Types"
    All,
}

impl DeverbStems {
    /// `save_with_message`'s `is_deverb` for a stem saved under `label`.
    pub fn matches(self, label: &str) -> bool {
        match self {
            Self::Main => label == VOCALS,
            Self::Lead => label == LEAD_LABEL,
            Self::Backing => label == BACKING_LABEL,
            Self::All => [VOCALS, LEAD_LABEL, BACKING_LABEL].contains(&label),
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "main" => Self::Main,
            "lead" => Self::Lead,
            "backing" => Self::Backing,
            "all" => Self::All,
            _ => bail!("deverb stems must be main, lead, backing or all, not {s:?}"),
        })
    }
}

/// UVR's per-architecture settings, shared by every model of a recipe.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelOptions {
    pub mdx: MdxOptions,
    /// UVR "Overlap" for MDX-C models (2–50; UVR's default is 2).
    pub mdxc_overlap: usize,
    /// UVR's stem selector for a main MDX-C model with more than two stems (`mdxnet_stems_var`):
    /// `None` = "All Stems" (every stem under its name); a stem = that stem and its complement
    /// (`No <stem>`: the mix minus it), with primary/secondary-only output as for two stems.
    /// For a SAM-Audio model, the same choice among its prompts.
    #[serde(default)]
    pub mdxc_stem: Option<String>,
    /// UVR's Apollo "Overlap" (0–50; default 2). The chunk size is the Apollo export's.
    pub apollo_overlap: usize,
    pub vr: VrOptions,
    /// SAM-Audio steps, chunking and noise seed.
    #[serde(default)]
    pub sam: crate::sam_audio::SamOptions,
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self {
            mdx: MdxOptions::default(),
            mdxc_overlap: crate::mdxc::DEFAULT_OVERLAP,
            mdxc_stem: None,
            apollo_overlap: crate::apollo::DEFAULT_OVERLAP,
            vr: VrOptions::default(),
            sam: crate::sam_audio::SamOptions::default(),
        }
    }
}

impl ModelOptions {
    pub fn validate(&self) -> Result<()> {
        if let Some(o) = self.mdx.overlap {
            ensure!((0.0..1.0).contains(&o), "overlap must be in [0, 1), got {o}");
        }
        ensure!((1..=50).contains(&self.mdxc_overlap), "MDX-C overlap must be 1..=50, got {}", self.mdxc_overlap);
        ensure!(
            self.apollo_overlap <= crate::apollo::MAX_OVERLAP,
            "Apollo overlap must be 0..={}, got {}",
            crate::apollo::MAX_OVERLAP,
            self.apollo_overlap
        );
        self.sam.validate()?;
        Ok(())
    }
}
