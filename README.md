# CogRegion preprocessing

This is the reference implementation for structural T1-weighted MRI preprocessing in Section IV-B of the CogRegion manuscript. It covers N4 bias correction, brain extraction, registration to MNI152 space and AAL label resampling. The repository contains source code, tests and a resource manifest. You supply your own authorized inputs and obtain the reference resources separately.

## Run the reference workflow

Run the commands below from the repository root. Keep only authorized 3D T1-weighted NIfTI images in the input directory. Use a new output directory outside the input tree and this checkout. Use Python 3.12 in an isolated environment.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-brain.txt
python fetch_assets.py
python run_adni_pipeline.py --check-only
python run_adni_pipeline.py --start-from nifti -i /path/to/t1 -o /path/to/new-output --threads 2
```

For DICOM series, use `--start-from dicom --stop-after nifti` first. The optional converter screens SeriesDescription and ProtocolName for T1 sequences. Directory names do not influence selection. Review the converted images, then run the NIfTI workflow above on the confirmed T1 series. The converter prefers [dcm2niix](https://github.com/rordenlab/dcm2niix) when installed and otherwise uses [dicom2nifti](https://github.com/icometrix/dicom2nifti). Append `--dry-run` to inspect the planned stages. The pipeline processes one image at a time.

1. Correct the bias field with N4. The shrink factor is 4, with four levels of 50 iterations, tolerance 1e-7 and spline parameter 200.
2. Estimate the brain probability with ANTsPyNet for T1. Threshold at 0.5, retain the largest connected component and fill internal holes.
3. Register the extracted brain to the 1 mm MNI152 brain template using ANTs `antsRegistrationSyNQuick[s]` with registration seed 42. Resample the standard-space AAL labels from 2 mm to the 1 mm template grid by nearest-neighbor interpolation. The inverse transform produces a separate native-space map.

The registration check in `qc.json` measures overlap using positive registered intensities. This diagnostic is separate from the nonzero mask used by the downstream model. Inspect `brain_mni.nii.gz`, `aal_mni.nii.gz` and `qc.png` in each registration output. Review alignment before regional pooling. Keep all outputs, including overlays, transforms and manifests with paths or identifiers, within your authorized environment.

## Reference resources

[The resource manifest](assets/asset_manifest.json) lists upstream URLs, file sizes and SHA-256 digests. Review upstream terms before use. The fetcher checks each file against this manifest. It does not change the expected hashes or overwrite existing files that fail verification.

- [FSL standard data](https://fsl.fmrib.ox.ac.uk/fsl/docs/other/datasets.html) provide the MNI152 brain template. If the upstream download is unavailable, use `python fetch_assets.py --local-mni /path/to/MNI152_T1_1mm_brain.nii.gz` with a matching local copy.
- [FieldTrip AAL](https://github.com/fieldtrip/fieldtrip/tree/master/template/atlas/aal) provides the original 116-label atlas and label table. Cite Tzourio-Mazoyer et al., NeuroImage, 2002.
- [ANTsPyNet](https://github.com/ANTsX/ANTsPyNet) provides the T1 brain extraction network and its internal S_template3 reference. Registration uses the separate MNI152 template.

For offline resource setup, use `python fetch_assets.py --local-assets /path/to/assets` with the same directory layout as in the manifest. This option reads local files only. Install Python dependencies separately.

## Tests

After preparing the resources, run the following commands from the repository root.

```sh
python -m pip install pytest
python -m pytest -q tests
python smoke_test_public.py --output ../cogregion-smoke
```

The smoke test uses a public template as input and a 2 mm registration grid for speed. The study reference workflow uses 1 mm. The test checks whether the workflow runs. Assess alignment separately for each new dataset.

## License

The source code in this repository is released under the [MIT License](LICENSE). Third-party software, templates, atlases and pretrained weights retain their respective licenses.
