# Changelog

Changes of DISSeCT-imu-python, the Python implementation of DISSeCT maintained by [TheSpatialBrain](https://github.com/TheSpatialBrain). Version 0.0.1 is the original code of [rfayat/DISSeCT](https://github.com/rfayat/DISSeCT), by Romain Fayat. Versions follow [semantic versioning](https://semver.org): before 1.0.0, a new minor version (0.x.0) may change results or functions.

## 0.3.0 (2026-12-28)

Adds the processing of a batch of recordings, for new data, such as the dataset of the article on EBRAINS (notebook `06_batch`). Results of the existing functions are unchanged.

### Added

- `dissect.recordings`: finds the files of a folder and its subfolders (CSV, text, Parquet, pickle), matches their column names loosely (time; acceleration; angular velocity `g` or `w`; gravitational acceleration `aG` or `_G`; optional quaternions `q`, `quat`, `quaternion`), and checks each file: columns, missing values, a time that increases without gaps, a sampling rate common to all the files, a gravitational acceleration in g, quaternions complete, of unit norm and agreeing with the gravitational acceleration. The attitude is estimated beforehand.
- `dissect.batch`: one segmentation model for all the recordings (z-scores and kernel bandwidth pooled over them, `fit_shared_model()`); change point detection of all the recordings with their chunks in one pool of processes (`segment_recordings()`, the same change points as `kernelcpd_parallel()` on each); a last chunk too short for two segments is joined to the one before it (`chunk_bounds()`), where `kernelcpd_parallel()` would fail; the first and last segment of each recording marked `edge` (`segments_table()`) and left out of the features (`compute_features_recordings()`); `process_folder()` runs it all.
- `compute_feature_without_quaternions()` (`dissect.imu_feature_extraction`): the 192 kinematic features that need no quaternions, the same as those of `compute_feature_all()`; `HEADING_FEATURES`, the 6 that need them.
- `dissect.clustering.ArticleModel` and `assign_to_article()`: put new segments in the clusters of the article, its mixture rebuilt in the space of the features available (98.3% of the article's segments get back their cluster without the heading features, 99.2% with all 240).
- Notebook `06_batch`: the pipeline on the whole dataset of the article, downloaded from EBRAINS (32 recordings, 1.6 GB, into `data/ebrains/`, ignored by git): 33 recordings once one is split at its gap, 51,691 segments; 47.8% of the article's segments have the same boundaries in the files, and 98.6% of those land in the same cluster.
- Recordings without a time column (such as those of the EBRAINS dataset of the article, 10.25493/8ATR-V87, which have a sample counter): with the sampling rate given (`sr`), the time is built from a counter column (`counter`, `count`, `sample_index`...) or from the row number. Missing samples (seen in the time or the counter) are filled, up to `max_fill` in a row (5 by default: `fill_gaps()`, linear interpolation, slerp for the quaternions); longer gaps split the recording into parts (`<recording>-part1`...; `split=False` rejects the file instead). Without gravitational acceleration columns, it is computed from the quaternions, as in the example data. `check_recordings()` gives one row per recording or part, with `part`, `time_from`, `filled` and `gravity_from_quaternions`; `process_folder()` and the batch functions take `sr`, `max_fill` and `split` (`read_options`) and the `parts` to read.
- Positions of the segments in the files: a recording as read keeps the `row` of each sample in the file (-1 if filled), its `counter` if any, and its `part`; `file_positions()`, `segment_recordings(..., return_positions=True)` and `segments_table(..., positions)` give `row_start`, `row_end`, `counter_start` and `counter_end` of each segment (the counter links the segments to the video frames of the EBRAINS dataset). `process_folder()` gives them.
- The same functions in DISSeCT-imu-R, checked against these (the same checks and messages, change points, features and clusters).

## 0.2.0 (2026-12-28)

Adds the clustering pipeline as functions of the package. Results are the same as with 0.1.0.

### Added

- `dissect.clustering`: the clustering pipeline of notebook 03 as functions, the same as in the R implementation. `detect_outliers()`, `fit_scaler()`, `fit_pca()`, `fit_gmm()`, `predict_clusters()` and `umap_embedding()` are the steps; `cluster_segments()` runs them all and returns a summary laid out as `data/summary_table.parquet`. `gmm_from_probabilities()` and `article_gmm()` rebuild the mixture of the article from the probabilities of its summary table (99.2% of the segments get their cluster of the article), to assign segments, new ones included, to its clusters. `mean_head_angles()` gives the mean head roll and pitch of the segments.
- Notebook 03 uses these functions, and a new section compares the clusters with the article's.
- `tests/`: tests of `dissect.clustering` (`uv run pytest`).

## 0.1.0 (2026-12-22)

First release of the fork. Some results and functions differ from 0.0.1: see "Changes that affect results" and "Removed or moved".

### Changes that affect results

- **Time-frequency features**: `dissect.time_frequency` now implements the wavelet transform used for the article (WaveletComp's Morlet transform, after Torrence & Compo, 1998), in NumPy. `compute_feature_cwt()` reproduces the 42 time-frequency features of the article (to within 1e-13 on the example recording), with its column names (`gx-2.5-5.0`, ...) and order. Version 0.0.1 used ssqueezepy and gave different values. `compute_cwt()` takes `quantity` (`"power"` by default), and `get_linearly_spaced_cwt()` computes one scale at a time to save memory.
- **Zero crossings**: `number_crossing_m()` counts the passages through exactly `m` in both directions; it counted them upwards only. The gyroscope zero-crossing features change in 2 to 5% of the segments; the other kinematic features are unchanged.
- **Attitude estimate**: computed with the EKF of IMU-analysis (port of `ahrs` 0.4.0, with `frame="NED"`) instead of `ahrs` 0.3.0, whose measurement Jacobian is incorrect. The example data keeps the attitude of the article; notebook 00 shows how much it differs (5.9 degrees in median for the direction of gravity).
- **Segmentation**: `approximate_gamma()` draws its subsample with a seed (`random_state=0`), so the segmentation is the same at every run; it changed between runs (3784 to 3843 change points on the example recording).

### Removed or moved

- `dissect.angles`: removed. `get_angle()` is `imu_analysis.sphere.angle_between()`, `get_azimuth_estimate()` is `imu_analysis.sphere.heading_vector()` (quaternions in the order w, x, y, z), and `interpolate_saturated()` is `imu_analysis.interpolate_saturated()`. The AHRS helpers (`compute_quaternion_sensor2earth()`, `get_gravitational_acc()`) are replaced by `imu_analysis.ahrs.ekf()` and `gravity_in_sensor_frame()`.
- `dissect.plotting_helpers`: keeps the colors and reference lines; the sphere plots (`plot_sphere`, `plot_xyz`, `plot_gradient`, `cmap_from_range`, `plot_projected_euclidean_gradient`) are in `imu_analysis.sphere_plotting`.
- The `polar` extra (cartopy, angle_visualization) and the dependency on ssqueezepy are removed.

### Fixes

- `compute_feature_all()` passes each argument to the function that takes it (any argument other than `sr` raised a TypeError), and checks that the last change point is `len(imu)`.
- `compute_imu_features_basic()` computes the correlations on its `col_acc_R` and `col_gyr` arguments, not on the default columns.
- `compute_autoregressive_coef()`: the robust variant returned the transpose of the ordinary one.
- `split_and_map()` and `kernelcpd_parallel()` work with pandas 3.
- `skeleton`: `bodyparts_from_scheme()` keeps the order of the scheme; `translate_pose()` selects only the coordinate columns.
- Smaller fixes in `utils` and `plotting_helpers` (clear errors instead of NameErrors, no mutable default arguments).

### Installation and data

- Installation with [uv](https://docs.astral.sh/uv/) (`uv sync`) instead of conda, step by step for Windows, macOS and Linux. Python 3.11 to 3.14 (3.13 by default).
- The package is in `src/dissect`. `import dissect` gives access to the submodules and the main functions, and `dissect.__version__`.
- The example data is in `data/`, as Parquet files instead of pickles (readable from R too), described in `data/README.md`. The R implementation, [DISSeCT-imu-R](https://github.com/TheSpatialBrain/DISSeCT-imu-R), reads the same files.
- Notebook `00_preprocessing` is renamed `00_attitude_estimation`. The notebooks run with the current versions of the packages, and notebook 02 compares the features with the article's.
- The README explains the differences from the article.

## 0.0.1 (2024-09-21)

Original code of [rfayat/DISSeCT](https://github.com/rfayat/DISSeCT), by Romain Fayat, for Fayat et al., PLoS Biology, 2025.
