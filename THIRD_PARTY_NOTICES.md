# Third-party notices for the gfx906 port

Basalt-gfx906 is [Basalt](https://github.com/jesdga95/basalt) (MIT License, Copyright (c) 2026 Jesús Gulfo; see
[LICENSE](LICENSE)) with a HIP port for gfx906. Upstream Basalt's own third-party notices are in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES) and still apply. This file covers the third-party code that the gfx906
port adds.

## File mapping

| File | Derived from | License |
|---|---|---|
| `src/prefill/mmq/mmq_g906.cu` | The items layout of `k_mmqk_items` (`mv_mmq.inc`) and the `Mmqk<T>` block decoders of [ruby-gfx906](https://github.com/G0ldd1/ruby-gfx906); the decoders follow ggml's block byte layouts | MIT, Copyright (c) 2026 G0ldd1; MIT, Copyright (c) 2023-2026 The ggml authors |
| `src/kernels/cuda/g906_mv.cuh` | The ROW kernel (per-chunk decoders, header sharing) of the gfx906 llama.cpp patch in [mi50-playground](https://github.com/G0ldd1/mi50-playground) (`ggml/src/ggml-cuda/g906-mmvq.cuh`), as ported to ruby-gfx906 (`src/kernels/mv_row.inc`). Q8_0, the row slots and the grouped mode are new in this port. | MIT (mi50-playground, see below); MIT, Copyright (c) 2026 G0ldd1; MIT, Copyright (c) 2023-2026 The ggml authors |
| `src/kernels/cuda/g906_mv.cu`, `include/basalt/kernels/g906_mv.hpp` | Launch code and interface for the kernels in `g906_mv.cuh` | As `g906_mv.cuh` |

`tests_hip/mmq_g906_test.cpp` mentions ruby-gfx906 only in comments (as a point of comparison) and contains no code from
it. No other file added by the port contains third-party code.

The build container in `docker/gfx906/Dockerfile` is based on an image from
[mixa3607/ML-gfx906](https://github.com/mixa3607/ML-gfx906) (MIT License). The image is pulled at build time and not
redistributed here.

## ruby-gfx906

https://github.com/G0ldd1/ruby-gfx906

```
MIT License

Copyright (c) 2026 G0ldd1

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

## mi50-playground

https://github.com/G0ldd1/mi50-playground. The repository's LICENSE names the copyright holders below. The file
`g906-mmvq.cuh` sits in its llama.cpp tree and carries the ggml notice (next section).

```
MIT License

Copyright (c) 2026 Peasant Smith and the Project Maya contributors
Copyright (c) 2026 Niko1221 and the Strata contributors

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

## ggml and llama.cpp

https://github.com/ggml-org/ggml, https://github.com/ggml-org/llama.cpp. Upstream's THIRD_PARTY_LICENSES already
reproduces this licence for the code Basalt extracted from llama.cpp; it is repeated here for the two gfx906 files above.

```
MIT License

Copyright (c) 2023-2026 The ggml authors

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
