# Third-Party Notices

SessionPrep is licensed under LGPL-3.0-or-later (see [LICENSE](../LICENSE)).
Source checkouts and standalone binary releases also use or bundle the following
open-source projects and references.

## Bundled Runtime Dependencies

Standalone builds (`sessionprep-gui` and `sessionprep`) redistribute compiled
or packaged versions of the following third-party libraries (exact versions are
pinned in [uv.lock](../uv.lock)):

| Component | License | Upstream | Bundled in |
|---|---|---|---|
| PySide6 / Qt for Python | LGPL-3.0-only (used under LGPL-3.0) | https://pyside.org | GUI |
| NumPy | BSD-3-Clause | https://numpy.org | CLI & GUI |
| SciPy | BSD-3-Clause | https://scipy.org | CLI & GUI |
| SoundFile (`python-soundfile`) | BSD-3-Clause | https://github.com/bastibe/python-soundfile | CLI & GUI |
| libsndfile (bundled by SoundFile) | LGPL-2.1-or-later | https://libsndfile.github.io/libsndfile/ | CLI & GUI |
| python-sounddevice | MIT | https://github.com/spatialaudio/python-sounddevice | GUI |
| PortAudio (bundled by sounddevice on Windows/macOS; system library on Linux) | MIT | https://www.portaudio.com | GUI |
| packaging | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging | CLI & GUI |
| Rich | MIT | https://github.com/Textualize/rich | CLI |
| dawproject (`dawproject-py`) | MIT | https://github.com/roex-audio/dawproject-py | GUI |
| py-ptsl (optional Pro Tools Utils companion; omitted on Windows ARM64) | BSD-3-Clause | https://github.com/iluvcapra/py-ptsl | GUI (x64 & macOS/Linux ARM64) |
| gRPC (`grpcio`, transitive via `py-ptsl`) | Apache-2.0 | https://grpc.io | GUI (x64 & macOS/Linux ARM64) |
| Protocol Buffers (`protobuf`, transitive via `py-ptsl`) | BSD-3-Clause | https://developers.google.com/protocol-buffers/ | GUI (x64 & macOS/Linux ARM64) |

LGPL-licensed components (Qt / PySide6 and libsndfile) are dynamically linked as
shared libraries in standalone distributions so users can replace them in
accordance with the LGPL. Full license texts for each Python package are also
available from their upstream repositories and package metadata.

## Reference Definitions

### knobmob/ptx-session-kit

- Source: https://github.com/knobmob/ptx-session-kit (v0.7.0)
- License: MIT License
- Copyright: Copyright (c) 2026 John Forward (`jbl>>FF`) / knobmob prod.

```text
MIT License

Copyright (c) 2026 John Forward (jbl>>FF) / knobmob prod.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
