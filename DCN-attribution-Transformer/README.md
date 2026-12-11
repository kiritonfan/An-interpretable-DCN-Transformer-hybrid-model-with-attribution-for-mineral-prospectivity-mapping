# Attribution-Guided DCN-Transformer for Mineral Prospectivity Mapping

This repository contains the data preparation, model training, spatial validation, prediction, and interpretation code for an interpretable mineral prospectivity mapping workflow. The principal model combines a deformable convolutional network (DCNv2) with a Transformer encoder. DCNv2 extracts spatially adaptive local patterns from 42-channel 9×9 windows, while the Transformer models interactions among spatial tokens. An attribution branch uses DeepLIFT with a reference state derived from non-mineralized training windows. Its factor contributions are mapped to spatial features and used to guide attention and feature fusion.

The repository also contains controlled CNN and Transformer ablations, spatially grouped cross-validation, study-area prediction, Grad-CAM, DeepLIFT, and Transformer-attention analyses.

## Environment

The code was developed and tested with:

- Python 3.9.13
- PyTorch 2.8.0
- CUDA 11.8 or 12.1

The exact PyTorch and torchvision builds should be selected for the available CUDA version. DCNv2 uses `torchvision.ops.DeformConv2d`, so the PyTorch and torchvision versions must be compatible.

## Requirements

```text
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.23.0
scikit-learn>=1.2.0
scipy>=1.9.0
opencv-python>=4.7.0
joblib>=1.2.0
matplotlib>=3.6.0
pandas>=1.5.0
tqdm>=4.64.0
Pillow>=9.4.0
einops>=0.6.0
captum>=0.6.0
```

`captum` is required by the full-map DeepLIFT attribution script. Some visualization scripts also require georeferenced raster inputs and compatible coordinate rasters.

## Data representation

The workflow expects a study-area data cube with shape `(height, width, 42)`. Each labeled sample is represented by a 9×9 spatial window centered on a labeled pixel. The 42 channels contain geochemical factors and geological controls, including the three structural channels `Strata`, `Faults`, and `Granite`.

Training standardization is fitted on the training partition and then reused for validation, testing, and study-area prediction. Attribution analyses use a reference state derived from the mean of non-mineralized training windows. Invalid windows, raster boundaries, and no-data pixels are excluded from prediction and spatial attribution maps.

## Experimental workflow

```text
Study-area cube and label rasters
                ↓
build_samples.py
                ↓
Development and independent-test samples
                ↓
spatial_grouped_fivefold_cv.py
                ↓
Spatially validated model checkpoints and metrics
                ↓
prediction pipeline
                ↓
Study-area mineralization probability maps
                ↓
Grad-CAM, DeepLIFT, and Transformer-attention analyses
```

The training-fold augmentation and standardization are performed inside the spatial cross-validation workflow. The independent test partition is kept spatially separated from the development samples by the grouping protocol.

## File structure and functions

### Data preparation and evaluation

| File | Function |
| --- | --- |
| `build_samples.py` | Extracts 9×9 windows from the 42-channel cube, constructs spatial groups using a Chebyshev-distance rule, creates development and independent-test partitions, and writes sample manifests and an audit JSON file. |
| `spatial_grouped_fivefold_cv.py` | Runs repeated spatially grouped five-fold cross-validation across seven model variants. It performs inner epoch selection, training-fold 3×3 center-shift augmentation, fold-specific standardization, class weighting, test-time augmentation, metric reporting, gradient checks, and module-effect checks. |
| `Dense_transformers.py` | Provides Transformer layers, branch-fusion modules, the shared training and validation pipeline, checkpoint writing, and study-area prediction. |

The seven model identifiers supported by the cross-validation script are:

```text
cnn_only
cnn_transformer
dcn_only
dcn_transformer
transformer_only
attribution_guided_cnn
attribution_guided
```

The reported classification metrics include accuracy, precision, recall, F1 score, ROC-AUC, Cohen's kappa, and Matthews correlation coefficient.

### Model architectures

| File | Function |
| --- | --- |
| `CNN.py` | Standard three-stage convolutional baseline for 42-channel windows. |
| `DCN.py` | Deformable-convolution baseline using DCNv2 blocks. |
| `Transformer.py` | Transformer-only comparison model with a convolutional input projection. |
| `CNN_Transformer.py` | Standard CNN feature extractor followed by a Transformer encoder. |
| `DCN_Transformer.py` | DCNv2 feature extractor followed by a Transformer encoder. |
| `Attribution_Guided_CNN_Transformer.py` | Attribution-guided architecture using standard CNN features. |
| `Attribution_Guided_DCN_Transformer.py` | Main attribution-guided DCN-Transformer architecture. |
| `attribution_guided_model.py` | Implements the factor DeepLIFT branches, attribution network, attribution-guided attention, reference initialization, and model factory. |
| `dcnv2_model.py` | Implements deformable convolution, offsets, modulation masks, and reusable DCNv2 feature-extraction blocks. |

The architecture files define models and factories. Complete training and prediction are orchestrated by the shared pipeline rather than by the individual baseline modules.

### Interpretation and visualization

| File | Function |
| --- | --- |
| `visualize_gradcam_deposits.py` | Computes Grad-CAM responses from the DCN feature block for known deposit windows and produces deposit-level spatial response figures. |
| `visualize_gradcam_study_area.py` | Computes study-area Grad-CAM maps, prediction-probability maps, optional Gaussian-smoothed maps, coordinate-aware figures, and GIS-ready CSV output. |
| `visualize_transformer_attention.py` | Aggregates Transformer attention across heads and layers and maps received attention at the central token across the study area. |
| `visualize_deeplift_deposits.py` | Computes deposit-level factor DeepLIFT contributions using a non-mineralized training-window reference, reports completeness errors, and generates local and aggregate contribution plots. Integrated Gradients and SmoothGrad are not used. |
| `visualize_deeplift_global.py` | Performs factor-level global DeepLIFT analysis across valid study-area windows and creates contribution rankings and beeswarm plots. |
| `visualize_deeplift_global_attribution.py` | Accumulates signed DeepLIFT contributions over all valid windows to produce channel-wise spatial attribution maps, CSV summaries, and global completeness diagnostics. |

The two global DeepLIFT scripts address different analysis targets. `visualize_deeplift_global.py` summarizes factor contributions across windows, whereas `visualize_deeplift_global_attribution.py` maps the accumulated contribution of each channel over the study area.

## Interpretation methods

- **DeepLIFT factor attribution:** quantifies signed factor contributions relative to a reference built from non-mineralized training windows. The contribution sum is checked against the model output difference through a completeness error.
- **Grad-CAM:** measures the gradient-weighted response of an intermediate convolutional feature block for the target class. It indicates spatial feature activation and should not be interpreted as a direct causal attribution.
- **Transformer attention:** summarizes information-reception patterns across attention heads and layers. Attention maps describe token interaction patterns and are complementary to factor attribution.

Because these methods explain different model components, their maps should be compared as complementary evidence rather than treated as interchangeable importance measures.

## Main outputs

The workflow can generate the following artifacts:

- `development_data.npy`, `development_labels.npy`, and development coordinates/groups;
- `independent_test_data.npy`, `independent_test_labels.npy`, and independent-test coordinates/groups;
- `sample_manifest.csv` and `dataset_audit.json`;
- training histories, validation metrics, checkpoints, and prediction metadata;
- `mineralization_probability.npy` and `mineralization_probability.csv`;
- Grad-CAM maps, combined maps, and GIS-ready CSV files;
- DeepLIFT contribution maps, ranking tables, completeness summaries, and deposit-level figures;
- Transformer attention maps and central-token CSV files.

## Reproducibility

For reproducible experiments, record the random seed, model identifier, fold and seed index, batch size, epoch and patience settings, class-weighting configuration, standardization parameters, and checkpoint hash. The cross-validation script also records the spatial grouping protocol, attribution baseline, augmentation policy, and model configuration in its output metadata.

## Methodological limitations

- Overlapping 9×9 windows are spatially dependent, even when spatial grouping reduces leakage between partitions.
- Study-area maps cover valid window centers and exclude boundary and no-data pixels.
- DeepLIFT results depend on the reference state and model architecture.
- Grad-CAM and attention maps describe model responses, but neither is a substitute for a causal geological interpretation.
- Mineralization probabilities are model outputs and should be calibrated before being interpreted as empirical probabilities.
- Spatial extrapolation remains sensitive to the quality and representativeness of the input geochemical and geological layers.

## Compatibility note

`visualize_deeplift_global_attribution.py` currently imports `visualize_deeplift_attribution_map` as a source module. That module is not present in this directory, so the corresponding script requires the source module to be supplied separately or the import to be updated before execution.
