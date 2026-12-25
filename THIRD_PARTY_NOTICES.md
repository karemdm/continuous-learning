# Third-party notices

Continuous Learning is under the Apache License 2.0 ([LICENSE](LICENSE)). This file lists the third-party code that
is included in it, and what is downloaded at run time instead.

## Included

| Where | What | Source | Licence |
|---|---|---|---|
| `src/continuous_learning/ml/workers/_gfsam.py` | GF-SAM (point prompts chosen by a graph), ported to NumPy | [ANDYZAQ/GF-SAM](https://github.com/ANDYZAQ/GF-SAM), `matcher/GFSAM.py` at `f227d1d856c6cd33b420b18411e28369365bec02` | MIT, Copyright (c) 2024 ANDYZAQ |
| `src/continuous_learning/ml/workers/_matcher.py` | Matcher (prompts from patches matched both ways, masks scored by an EMD), ported to NumPy | [aim-uofa/Matcher](https://github.com/aim-uofa/Matcher), `matcher/Matcher.py` at `d59b6c761f427d52b1ba00132a6b3488f169d039` | BSD-2-Clause, Copyright (c) 2023 Advanced Intelligent Machines (AIM); the authors also state that the project is for academic use |
| `src/continuous_learning/ml/workers/_sansa.py` | The AdaptFormer adapter of SANSA | [ClaudiaCuttano/SANSA](https://github.com/ClaudiaCuttano/SANSA), `models/sansa/adapter.py` | MIT, Copyright (c) 2025 ClaudiaCuttano |
| `src/continuous_learning/ml/workers/_tips.py`, `_tips_text.py` | The image and text towers of TIPS, a compact PyTorch copy | [google-deepmind/tips](https://github.com/google-deepmind/tips) | Apache-2.0, Copyright Google LLC |

The licence texts follow. Each ported file also carries its notice in its module docstring.

### MIT License (GF-SAM, SANSA)

Copyright (c) 2024 ANDYZAQ; Copyright (c) 2025 ClaudiaCuttano

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of
the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

### BSD 2-Clause License (Matcher)

Copyright (c) 2023 Advanced Intelligent Machines (AIM)

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the
following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following
   disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
   following disclaimer in the documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES,
INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

### Apache License 2.0 (TIPS)

The same licence as this project: see [LICENSE](LICENSE).

## Downloaded at run time, not included

Python packages are installed by pip with their own licences (`pyproject.toml` lists them, by extra). Model weights
are downloaded from pinned copies, each checked by its SHA-256, only after the person agrees, and the licence of
each is shown before the download and recorded in the card of every version.

Some optional model families have their own licences, and some of them allow research and other non-commercial use
only. The model code of DEIMv2 (DEIMv2 License, research and other non-commercial use only) is one of them: it is
not included, and is downloaded unchanged from
[Intellindust-AI-Lab/DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2) at a pinned commit, each file checked
by its SHA-256, only after the person accepts that licence. Every family and its licence are in the licence table of
[docs/RESEARCH.md](docs/RESEARCH.md#8-model-and-package-licences).

## Container image

The optional image is built on the official `python:3.12-slim` image (Debian packages, each under its own licence, and
CPython under the Python Software Foundation License), plus `git` (GPL-2.0-only), which the app uses to install a few
packages from a pinned commit. The image carries LICENSE, NOTICE and this file in `/usr/share/doc/continuous-learning/`.
The Python packages inside it are the ones of `pyproject.toml` and their dependencies, all under permissive licences:
MIT, BSD (2 and 3 clauses), Apache-2.0, MIT-CMU (also called HPND, Pillow), the Python Software Foundation License
(typing-extensions) and, for NumPy, the licences of the parts it bundles (BSD-3-Clause, 0BSD, MIT, Zlib, CC0-1.0).
