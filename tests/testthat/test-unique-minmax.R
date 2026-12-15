test_that("unique returns sorted values and optional R indices and counts", {
  x <- matrix(c(3L, 1L, 3L, 2L, 1L, 2L), 2)
  values <- sort(unique(c(x)))
  expect_equal(as.vector(mlx_unique(x, 3)), values)

  u <- mlx_unique(as_mlx(x), 4, return_index = TRUE, return_inverse = TRUE,
                  return_counts = TRUE, fill_value = -1)
  expect_named(u, c("values", "index", "inverse", "counts"))
  expect_equal(as.vector(u$values), c(values, -1L))
  expect_equal(as.vector(u$index)[1:3], match(values, x))
  expect_equal(as.matrix(u$inverse), matrix(match(x, values), 2))
  expect_equal(as.vector(u$counts), c(2L, 2L, 2L, 0L))
})

test_that("unique follows MLX padding and truncation rules", {
  x <- c(4, 2, 2, 3)
  expect_equal(as.vector(mlx_unique(x, 4)), c(2, 3, 4, 2))
  u <- mlx_unique(x, 2, return_inverse = TRUE)
  expect_named(u, c("values", "inverse"))
  expect_equal(as.vector(u$inverse), c(2, 1, 1, 2))
  expect_equal(as.vector(mlx_unique(x, 2, return_counts = TRUE)$counts), c(2, 1))
  expect_equal(length(mlx_unique(x, 0)), 0L)
  expect_error(mlx_unique(x, -1), "size")
  expect_error(mlx_unique(x, 1.5), "size")
  expect_error(mlx_unique(x, 2, fill_value = 1:2), "one element")
})

test_that("minmax reduces all or selected axes and preserves remaining dimnames", {
  x <- array(1:24, 2:4, dimnames = list(NULL, letters[1:3], NULL))
  bounds <- mlx_minmax(x)
  expect_named(bounds, c("min", "max"))
  expect_equal(as.numeric(bounds$min), min(x))
  expect_equal(as.numeric(bounds$max), max(x))
  expect_equal(mlx_shape(mlx_minmax(x, drop = FALSE)$min), rep(1L, 3))
  by_col <- mlx_minmax(as_mlx(x), axes = c(1, 3), drop = FALSE)
  expect_equal(mlx_shape(by_col$max), c(1L, 3L, 1L))
  expect_equal(dimnames(by_col$min), dimnames(x))
  expect_equal(as.vector(by_col$min), unname(apply(x, 2, min)))
  expect_equal(as.vector(by_col$max), unname(apply(x, 2, max)))
  expect_error(mlx_minmax(x, axes = 4))
})

test_that("unique pads empty arrays and works on CPU", {
  with_device("cpu", {
    u <- mlx_unique(integer(), 2, return_counts = TRUE, fill_value = as_mlx(9L))
    expect_equal(as.vector(u$values), c(9L, 9L))
    expect_equal(as.vector(u$counts), c(0L, 0L))
    expect_equal(as.vector(mlx_unique(c(4, 1, 4), 2, return_index = TRUE)$index), c(2, 1))
    expect_equal(as.numeric(mlx_minmax(c(4, 1, 4))$max), 4)
  })
})
