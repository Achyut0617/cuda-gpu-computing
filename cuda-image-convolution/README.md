# CUDA Image Convolution

A Gaussian blur of a 4096 × 4096 grayscale image, written four ways to show
how the memory a kernel reads from decides its speed.

| Version | Where the data comes from | Multiply-adds per pixel (R = 3) |
|---|---|---|
| naive | image and filter both from global memory | 49 |
| constant memory | filter in `__constant__`: one broadcast per warp per weight | 49 |
| shared-memory tile | each 16×16 block loads its 22×22 input tile (halo included) once into shared memory | 49 |
| separable | row pass then column pass with a 1D filter, via an intermediate image | 14 |

Borders clamp to the nearest edge pixel. Every version is checked against a
CPU convolution before its time is printed (`PASS` / `FAIL`).

Source: [`src/convolution.cu`](src/convolution.cu).

## Build and run

Needs an NVIDIA GPU, the CUDA Toolkit (11.0+) and a C++17 compiler. `ARCH` is
your GPU generation: `sm_86` for RTX 30-series laptops such as the RTX 2050,
`sm_75` for RTX 20 / GTX 16, `sm_89` for RTX 40.

```bash
make            # builds bin/convolution
make run        # runs it and saves output to results/
bin/convolution 1920 1080 8    # width, height, radius (0..8)
```

## Results

Measured on: _pending — run `make run`_

| Version | Time (ms) | Throughput |
|---|---|---|
| naive (filter in global) | | GB/s |
| filter in constant memory | | GB/s |
| shared-memory tile + halo | | GB/s |
| separable (rows, then cols) | | GB/s |

Throughput counts the ideal traffic (each pixel read once and written once),
so it can be compared with the GPU's peak bandwidth. Try a larger radius
(`bin/convolution 4096 4096 8`): the 2D versions slow down with (2R+1)²,
the separable one only with 2(2R+1).

## Next

- Separable passes that also stage their rows / columns in shared memory
- Read the image through the texture path (`cudaTextureObject_t`), which
  does edge clamping in hardware
- Load real images (PGM / PNG) and write the blurred result
