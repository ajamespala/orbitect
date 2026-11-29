# three.js, vendored

Version 0.180.0, MIT license (see `LICENSE`), copied unchanged from the npm package
`three@0.180.0` so the viewer works offline and loads no third-party scripts.

| File | From |
| --- | --- |
| `three.module.min.js`, `three.core.min.js` | `build/` |
| `OrbitControls.js` | `examples/jsm/controls/` |
| `Line2.js`, `LineGeometry.js`, `LineMaterial.js`, `LineSegments2.js`, `LineSegmentsGeometry.js` | `examples/jsm/lines/` |

To update: `npm pack three@<version>`, copy the same files over these and change
the version here. The files import `three` by name; `index.html` maps that name to
this folder.
