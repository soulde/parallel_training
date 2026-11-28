# Robot description provenance

## Packaged descriptions

- `mjcf/xpang_urdf_aligned.xml` is the repository's closed-chain simulation model. Git history records the repository's repair and snapshot work (`392930f`, `f6448c6`); its current model includes the ankle rods, passive ankle joints, and four `equality/connect` constraints.
- `urdf/robot.urdf` is a separate serial description. Its embedded robot name is `custom_biped_cad_inertial_v6`; its meshes use `package://URDF/meshes/...` references in the original source. It does not encode the MJCF's parallel rods or equality constraints.
- Mesh files were moved with the descriptions into this package. Geometry and model semantics were retained during the package move.

## License and source ownership

The repository contains a BSD 3-Clause `LICENSE`, copied to the asset distribution. No asset-specific copyright, source URL, author, or redistribution statement was found in the packaged URDF, MJCF, or their repository history during this refactor. Therefore the original authorship, source repository, and whether the repository license explicitly covers these model and mesh files remain **unresolved**. Do not treat the package-level license file as evidence that upstream asset rights have been independently verified.

## Model roles and joint mapping

The URDF is a serial representation; the MJCF is the closed-chain physics model used by the AMP training tasks. Their topologies are intentionally distinct. The policy's 12-motor order is recorded in `profile.json` and `deploy/amp_motor_flat/deploy.json`; the AMP reference joint order includes the four passive ankle coordinates. These documents and `parallel_asset.joints` define the supported interfaces.
