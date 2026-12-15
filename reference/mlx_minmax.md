# Minimum and maximum over array axes

Minimum and maximum over array axes

## Usage

``` r
mlx_minmax(x, axes = NULL, drop = TRUE)
```

## Arguments

- x:

  An mlx array, or an R array/matrix/vector that will be converted via
  [`as_mlx()`](https://hughjonesd.github.io/Rmlx/reference/as_mlx.md).

- axes:

  Integer vector of axes (1-indexed). Supply positive integers between 1
  and the array rank. Many helpers interpret `NULL` to mean "all
  axes"—see the function details for specifics.

- drop:

  If `TRUE` (default), drop dimensions of length 1. If `FALSE`, retain
  all dimensions. Equivalent to `keepdims = TRUE` in underlying mlx
  functions.

## Value

A named list of two mlx arrays, `min` and `max`. By default these are
the overall minimum and maximum. Set `drop = FALSE` to keep each reduced
axis with length one.

## See also

[mlx.core.minmax](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.minmax.html)

## Examples

``` r
x <- matrix(1:6, 2, 3)
mlx_minmax(x)
#> $min
#> mlx array []
#>   dtype: float32
#>   values:
#> [1] 1
#> 
#> $max
#> mlx array []
#>   dtype: float32
#>   values:
#> [1] 6
#> 
mlx_minmax(x, axes = 1)$max
#> mlx array [3]
#>   dtype: float32
#>   values:
#> [1] 2 4 6
```
