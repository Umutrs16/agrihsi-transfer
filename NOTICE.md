# Third-party material

- `resources/cascade_labels.csv` is the crop-hierarchy table of the H2Crop code release
  (https://github.com/flyakon/H2Crop), distributed under the Apache License 2.0. It contains class names only.
- `resources/enmap_l2a_nominal_bands.csv` transcribes the nominal EnMAP Level-2A band centres and widths from the
  first STAC `eo:bands` list of the public DLR tutorial notebook
  https://github.com/dlr-eoc/ukis-data-tutorials/blob/main/enmap/enmap_datasets.ipynb.

Not included, and downloaded by the user (data_access/public_data_sources.md):

- the H2Crop HDF5 archive, data lists and parcel files;
- the Czech EnMAP, PRISMA and Sentinel-2 tables of Lukeš (2024);
- the Sentinel-2 spectral response functions (ESA document COPE-GSEG-EOPG-TN-15-0007, version 4.0);
- Sentinel-2 L2A harmonized image data and Google Cloud Score+ quality maps accessed through Google Earth Engine.

The individual-observation summaries are derived from modified Copernicus Sentinel data (2022–2023)
and Google Cloud Score+ for Sentinel-2. Image identifiers refer to the Earth Engine data catalogue.
The repository licence applies to the original code, not third-party products. Consult the source
records and their terms before acquiring or redistributing inputs.

`predictions/czech_predictions.*` contain the land-user identifiers (ID_UZ) and crop groups of the public Czech table
together with the predictions of this study.
