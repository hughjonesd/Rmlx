# Control Global Compilation Behavior

- `mlx_disable_compile()` prevents all compilation globally. Compiled
  functions will execute without optimization.

- `mlx_enable_compile()` enables compilation (overrides the
  `MLX_DISABLE_COMPILE` environment variable).

## Usage

``` r
mlx_disable_compile()

mlx_enable_compile()
```

## Value

Invisibly returns `NULL`.

## Details

These functions control whether MLX compilation is enabled globally.

These are useful for debugging (to check if compilation is causing
issues) or benchmarking (to measure compilation overhead vs speedup).

You can also disable compilation by setting the `MLX_DISABLE_COMPILE`
environment variable before loading the package.

## Examples

``` r
demo_fn <- mlx_compile(function(x) x + 1)
x <- mlx_rand_normal(c(4, 4))

# Disable compilation for debugging
mlx_disable_compile()
demo_fn(x)  # Runs without optimization
#> mlx array [4 x 4]
#>   dtype: float32
#>   values:
#>            [,1]      [,2]       [,3]      [,4]
#> [1,] -0.1203578 0.9178429 -0.2181740 2.0239024
#> [2,] -0.2121426 1.2850293  0.9459829 0.7351419
#> [3,] -0.1403881 1.4063503  1.0200932 0.8035845
#> [4,]  1.4974536 1.6495306  0.7573309 1.2045815

# Re-enable compilation
mlx_enable_compile()
demo_fn(x)  # Runs with optimization
#> mlx array [4 x 4]
#>   dtype: float32
#>   values:
#>            [,1]      [,2]       [,3]      [,4]
#> [1,] -0.1203578 0.9178429 -0.2181740 2.0239024
#> [2,] -0.2121426 1.2850293  0.9459829 0.7351419
#> [3,] -0.1403881 1.4063503  1.0200932 0.8035845
#> [4,]  1.4974536 1.6495306  0.7573309 1.2045815
```
