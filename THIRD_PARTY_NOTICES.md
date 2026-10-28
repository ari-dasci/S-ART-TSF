# Third-party notices

Several model implementations in `s_transformers_lib/models/` are adapted from the
reference code released by their authors or from the Time-Series-Library collection.
Those works are distributed under permissive licences that require their copyright
notices and licence terms to accompany any copy, which this file provides.

S-TransformerTS itself is licensed under the Apache License 2.0 (`LICENSE`); the
pretrained weights of Chronos-2, Chronos-Bolt, Lag-Llama, TimesFM and Toto 2.0 are
downloaded from their authors' repositories at run time under their own licences and are
not redistributed with the library. Those licences are Apache-2.0, except the default
TimesFM 3.0 weights (`google/timesfm-3.0-pytorch`), released under the **TimesFM
Non-Commercial License v1.0**: non-commercial, non-production use only. TimesFM 2.5
(`google/timesfm-2.5-200m-pytorch`, Apache-2.0) can be selected instead through the model's
`model_id`. The TimesFM inference code (`timesfm` package) is Apache-2.0.

## Origins by model

| Model (`s_transformers_lib/models/...`) | Adapted from | Licence |
|---|---|---|
| `autoformer`, `informer`, `nonstationary_transformer`, `transformer`, `timexer`, `multipatchformer` | [thuml/Time-Series-Library](https://github.com/thuml/Time-Series-Library) | MIT |
| `autoformer` | [thuml/Autoformer](https://github.com/thuml/Autoformer) | MIT |
| `informer` | [zhouhaoyi/Informer2020](https://github.com/zhouhaoyi/Informer2020) | Apache-2.0 |
| `nonstationary_transformer` | [thuml/Nonstationary_Transformers](https://github.com/thuml/Nonstationary_Transformers) | MIT |
| `fedformer` | [MAZiqing/FEDformer](https://github.com/MAZiqing/FEDformer), Time-Series-Library | MIT |
| `etsformer` | [salesforce/ETSformer](https://github.com/salesforce/ETSformer), Time-Series-Library | BSD-3-Clause, MIT |
| `pyraformer` | [ant-research/Pyraformer](https://github.com/ant-research/Pyraformer), Time-Series-Library | Apache-2.0, MIT |
| `crossformer` | [Thinklab-SJTU/Crossformer](https://github.com/Thinklab-SJTU/Crossformer), Time-Series-Library | Apache-2.0, MIT |
| `itransformer` | [thuml/iTransformer](https://github.com/thuml/iTransformer) | MIT |
| `patchtst` | [yuqinie98/PatchTST](https://github.com/yuqinie98/PatchTST) | Apache-2.0 |
| `cats` | [dongbeank/CATS](https://github.com/dongbeank/CATS) | MIT |
| `deformable_tst` | [luodhhh/DeformableTST](https://github.com/luodhhh/DeformableTST) | MIT |
| `quatformer` | [DAMO-DI-ML/KDD2022-Quatformer](https://github.com/DAMO-DI-ML/KDD2022-Quatformer) | MIT |
| `earthformer` | [amazon-science/earth-forecasting-transformer](https://github.com/amazon-science/earth-forecasting-transformer) | Apache-2.0 |
| `contiformer_fast` (and the ContiFormer code it builds on) | [microsoft/physiopro](https://github.com/microsoft/physiopro), [microsoft/SeqML](https://github.com/microsoft/SeqML) | MIT |
| `reformer` | [google/trax](https://github.com/google/trax) | Apache-2.0 |
| `spacetimeformer` | [QData/spacetimeformer](https://github.com/QData/spacetimeformer) | MIT |
| `tft` | [google-research/google-research](https://github.com/google-research/google-research/tree/master/tft) | Apache-2.0 |
| `lag_llama` | [time-series-foundation-models/lag-llama](https://github.com/time-series-foundation-models/lag-llama) (reimplementation of its inference, validated against it) | Apache-2.0 |

## MIT License

The following copyright notices apply to the MIT-licensed works listed above:

- Copyright (c) 2021 THUML @ Tsinghua University (Time-Series-Library, Autoformer)
- Copyright (c) 2022 THUML @ Tsinghua University (Non-stationary Transformers, iTransformer)
- Copyright (c) 2021 DAMO Academy @ Alibaba (FEDformer)
- Copyright (c) 2024 Dongbin Kim (CATS)
- Copyright (c) 2024 luodhhh (DeformableTST)
- Copyright (c) 2022 DAMO-DI-ML (Quatformer)
- Copyright (c) 2022 Microsoft (PhysioPro, SeqML)
- Copyright (c) 2021 PrePublic-Repos for MachineLearningQdata Group at University of Virginia (Spacetimeformer)

```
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

## BSD-3-Clause License

Copyright (c) 2022, Salesforce.com, Inc. (ETSformer). All rights reserved.

```
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software
   without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Apache License 2.0

The Apache-2.0-licensed works listed above (Informer, Pyraformer, Crossformer,
PatchTST, Earthformer, Reformer/Trax, Temporal Fusion Transformer, Lag-Llama) are
used under the same licence as this library, whose full text is in `LICENSE`.
The adapted modules name the work they come from in their docstrings, and were modified
to fit this library's unified training and inference contract.
