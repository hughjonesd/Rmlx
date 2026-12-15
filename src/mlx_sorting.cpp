// Sorting and partitioning operations
#include "colmajor_helpers.hpp"
#include "mlx_helpers.hpp"
#include <mlx/mlx.h>
#include <Rcpp.h>

using namespace Rcpp;
using namespace rmlx;
using namespace mlx::core;

// [[Rcpp::export]]
SEXP cpp_mlx_sort(SEXP xp_, Rcpp::Nullable<int> axis) {
  array arr = get_mlx_array(xp_);

  array result = [&]() -> array {
    if (axis.isNotNull()) {
      int ax = Rcpp::as<int>(axis.get());
      ax = normalize_axis(arr, ax);
      return sort(arr, ax);
    }
    return sort(arr);
  }();
  return make_mlx_xptr(std::move(result));
}

// [[Rcpp::export]]
SEXP cpp_mlx_argsort(SEXP xp_, Rcpp::Nullable<int> axis) {
  array arr = get_mlx_array(xp_);

  array result = [&]() -> array {
    if (axis.isNotNull()) {
      int ax = Rcpp::as<int>(axis.get());
      ax = normalize_axis(arr, ax);
      array idx = argsort(arr, ax);
      idx = idx + 1;
      return idx;
    }
    array idx = argsort(arr);
    idx = idx + 1;
    return idx;
  }();
  return make_mlx_xptr(std::move(result));
}

// [[Rcpp::export]]
SEXP cpp_mlx_topk(SEXP xp_, int k, Rcpp::Nullable<int> axis) {
  if (k <= 0) {
    Rcpp::stop("k must be positive.");
  }

  array arr = get_mlx_array(xp_);

  array result = [&]() -> array {
    if (axis.isNotNull()) {
      int ax = Rcpp::as<int>(axis.get());
      ax = normalize_axis(arr, ax);
      int axis_size = static_cast<int>(arr.shape()[ax]);
      if (k > axis_size) {
        Rcpp::stop("k (%d) exceeds size of axis %d (%d).", k, ax + 1, axis_size);
      }
      return topk(arr, k, ax);
    } else {
      int total = static_cast<int>(arr.size());
      if (k > total) {
        Rcpp::stop("k (%d) exceeds number of elements (%d).", k, total);
      }
      return topk(arr, k);
    }
  }();
  return make_mlx_xptr(std::move(result));
}

// [[Rcpp::export]]
SEXP cpp_mlx_partition(SEXP xp_, int kth, Rcpp::Nullable<int> axis) {
  array arr = get_mlx_array(xp_);

  if (kth < 0) {
    Rcpp::stop("kth must be non-negative.");
  }

  array result = [&]() -> array {
    if (axis.isNotNull()) {
      int target_axis = normalize_axis(arr, Rcpp::as<int>(axis.get()));
      int axis_size = static_cast<int>(arr.shape()[target_axis]);
      if (kth >= axis_size) {
        Rcpp::stop("kth (%d) exceeds size of axis %d (%d).", kth, target_axis + 1, axis_size);
      }
      return partition(arr, kth, target_axis);
    }
    int total = static_cast<int>(arr.size());
    if (kth >= total) {
      Rcpp::stop("kth (%d) exceeds number of elements (%d).", kth, total);
    }
    return partition(arr, kth);
  }();
  return make_mlx_xptr(std::move(result));
}

// [[Rcpp::export]]
SEXP cpp_mlx_argpartition(SEXP xp_, int kth, Rcpp::Nullable<int> axis) {
  array arr = get_mlx_array(xp_);

  if (kth < 0) {
    Rcpp::stop("kth must be non-negative.");
  }

  array result = [&]() -> array {
    if (axis.isNotNull()) {
      int target_axis = normalize_axis(arr, Rcpp::as<int>(axis.get()));
      int axis_size = static_cast<int>(arr.shape()[target_axis]);
      if (kth >= axis_size) {
        Rcpp::stop("kth (%d) exceeds size of axis %d (%d).", kth, target_axis + 1, axis_size);
      }
      array idx = argpartition(arr, kth, target_axis);
      idx = idx + 1;
      return idx;
    }
    int total = static_cast<int>(arr.size());
    if (kth >= total) {
      Rcpp::stop("kth (%d) exceeds number of elements (%d).", kth, total);
    }
    array idx = argpartition(arr, kth);
    idx = idx + 1;
    return idx;
  }();
  return make_mlx_xptr(std::move(result));
}

// [[Rcpp::export]]
List cpp_mlx_unique(SEXP xp_, int size, bool return_index, bool return_inverse,
                    bool return_counts, SEXP fill_) {
  array x = get_mlx_array(xp_);
  std::optional<array> fill;
  if (!Rf_isNull(fill_)) {
    fill = get_mlx_array(fill_);
  }

  // MLX flattens in row-major order. Reverse axes for R linear indices.
  bool reverse_axes = return_index && x.ndim() > 1;
  auto out = mlx::core::unique(reverse_axes ? transpose_between_mlx_and_r(x) : x,
                              size, return_index, return_inverse, return_counts, fill);
  List result;
  result["values"] = make_mlx_xptr(std::move(out[0]));
  int i = 1;
  if (return_index) {
    result["index"] = make_mlx_xptr(out[i++] + 1);
  }
  if (return_inverse) {
    array inverse = out[i++] + 1;
    result["inverse"] = make_mlx_xptr(reverse_axes ? transpose_between_mlx_and_r(inverse)
                                                  : std::move(inverse));
  }
  if (return_counts) {
    result["counts"] = make_mlx_xptr(std::move(out[i]));
  }
  return result;
}
