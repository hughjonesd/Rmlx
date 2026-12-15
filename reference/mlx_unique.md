# Sorted unique values of a fixed size

Sorted unique values of a fixed size

## Usage

``` r
mlx_unique(
  x,
  size,
  return_index = FALSE,
  return_inverse = FALSE,
  return_counts = FALSE,
  fill_value = NULL
)
```

## Arguments

- x:

  An mlx array, or an R array/matrix/vector that will be converted via
  [`as_mlx()`](https://hughjonesd.github.io/Rmlx/reference/as_mlx.md).

- size:

  Number of values to return, a non-negative integer.

- return_index:

  Include the first position of each value in `x`?

- return_inverse:

  Include the position of each input element in the result?

- return_counts:

  Include the frequency of each value?

- fill_value:

  A scalar or a one-element R or mlx array used to pad the result after
  the last unique value. The default (`NULL`) uses the first sorted
  unique value. If `x` is empty and `size` is positive, supply a fill
  value.

## Value

An mlx array of sorted values. If any extra outputs are requested, a
named list of mlx arrays containing `values` and the requested `index`,
`inverse` and `counts`. Indices are one-based in R's column-major order.
`inverse` has the shape of `x`.

## Details

If `size` is too small, MLX drops the largest values and clamps their
inverse indices to the last position. If `size` is too large, padded
entries have zero counts and reuse the index of the first sorted unique
value.

## See also

[mlx.core.unique](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.unique.html)

## Examples

``` r
x <- c(3, 1, 3, 2)
mlx_unique(x, 3)
#> mlx array [3]
#>   dtype: float32
#>   values:
#> [1] 1 2 3
mlx_unique(x, 4, return_counts = TRUE, fill_value = -1)
#> $values
#> mlx array [4]
#>   dtype: float32
#>   values:
#> [1]  1  2  3 -1
#> 
#> $counts
#> mlx array [4]
#>   dtype: int32
#>   values:
#> [1] 1 1 2 0
#> 
```
