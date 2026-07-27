# Narrow R bridge for experiments.lib.specialists.rerf.
#
# RegEnRF 1.0.0 is an independent CRAN implementation based on Zhang, Nettleton and Zhu; it is
# not software released by those authors. This bridge deliberately treats RegEnRF::RegEnRF and
# its S3 prediction method as a black box. Python owns only numeric-file transport, validation,
# and the exceptional p=1 duplicate-column transport required by glmnet/RegEnRF.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L) {
  stop("usage: rerf_reference.R {versions|fit|predict} ...")
}

mode <- args[[1L]]
top_packages <- c("RegEnRF", "glmnet", "randomForest")

script_argument <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
if (length(script_argument) != 1L) {
  stop("cannot resolve rerf_reference.R location")
}
bridge_path <- normalizePath(
  sub("^--file=", "", script_argument[[1L]]),
  mustWork = TRUE
)
repo_root <- dirname(dirname(dirname(dirname(bridge_path))))
library_override <- Sys.getenv("RERF_R_LIBRARY")
reference_library <- if (nzchar(library_override)) {
  path.expand(library_override)
} else {
  file.path(repo_root, ".groupc_r_lib")
}
reference_library <- normalizePath(reference_library, mustWork = FALSE)
stack_marker <- file.path(reference_library, ".groupc-rerf-stack.tsv")
if (!dir.exists(reference_library) || !file.exists(stack_marker)) {
  stop(sprintf(
    paste(
      "missing completed isolated RegEnRF stack at %s;",
      "run Rscript --vanilla requirements-rerf.R"
    ),
    reference_library
  ))
}
marker_lines <- readLines(stack_marker, warn = FALSE)
is_cran_r46_arm64_macos <- (
  identical(Sys.info()[["sysname"]], "Darwin") &&
  startsWith(R.version$platform, "aarch64-apple-darwin") &&
  identical(paste(R.version$major, strsplit(R.version$minor, ".", fixed = TRUE)[[1L]][1L],
                  sep = "."), "4.6")
)
randomforest_marker <- if (is_cran_r46_arm64_macos) {
  paste(
    "randomForest",
    "4.7-1.2",
    "official CRAN R 4.6 arm64 macOS binary",
    "62c1e181e80233c1d232d7ea16e97277d56faa9b539bce12550e3f1d37810f4a",
    sep = "\t"
  )
} else {
  paste(
    "randomForest",
    "4.7-1.2",
    "CRAN source",
    "aad33227b648bad50412849d7e0fed00fd07f1d1d4a14fa015b4b9f939b04a11",
    sep = "\t"
  )
}
expected_marker_lines <- c(
  "schema\t1",
  sprintf("R\t%s", paste(R.version$major, R.version$minor, sep = ".")),
  sprintf("platform\t%s", R.version$platform),
  paste(
    "glmnet",
    "5.0",
    "CRAN source",
    "f0b23da6383a45d502cd138b64da6300422d9b8d7b2c4f14627d412cde79d2a0",
    sep = "\t"
  ),
  randomforest_marker,
  paste(
    "RegEnRF",
    "1.0.0",
    "CRAN source",
    "92b3ee2b7313a03afd7f56dffc078efe381c08ae1e37ba66b056e06b52e072bb",
    sep = "\t"
  )
)
if (!identical(marker_lines, expected_marker_lines)) {
  stop(sprintf(
    paste(
      "isolated RegEnRF stack marker has incompatible",
      "R/platform/package artifact provenance for %s / %s"
    ),
    R.version.string,
    R.version$platform
  ))
}
.libPaths(unique(c(reference_library, .libPaths())))

release_version <- function(package) {
  as.character(utils::packageDescription(package, fields = "Version"))
}

require_reference_packages <- function(
  expected_regenrf = NULL,
  expected_glmnet = NULL,
  expected_rf = NULL
) {
  for (package in top_packages) {
    if (!requireNamespace(package, quietly = TRUE)) {
      stop(sprintf("missing R package '%s'", package))
    }
    package_path <- find.package(package)
    if (!identical(
      normalizePath(dirname(package_path), mustWork = TRUE),
      normalizePath(reference_library, mustWork = TRUE)
    )) {
      stop(sprintf(
        "%s resolved outside the isolated reference library: %s",
        package,
        package_path
      ))
    }
  }
  # packageVersion() normalizes randomForest's CRAN release string 4.7-1.2 to 4.7.1.2.
  # DESCRIPTION preserves the exact published release spelling used by the source pin.
  got <- stats::setNames(
    vapply(top_packages, release_version, character(1L)),
    top_packages
  )
  expected <- c(
    RegEnRF = expected_regenrf,
    glmnet = expected_glmnet,
    randomForest = expected_rf
  )
  for (package in names(expected)) {
    if (!is.null(expected[[package]]) && got[[package]] != expected[[package]]) {
      stop(sprintf(
        "%s version %s != required %s",
        package,
        got[[package]],
        expected[[package]]
      ))
    }
  }
  invisible(got)
}

read_numeric_matrix <- function(path) {
  value <- as.matrix(utils::read.csv(path, header = TRUE, check.names = FALSE))
  storage.mode(value) <- "double"
  if (length(value) == 0L || any(!is.finite(value))) {
    stop(sprintf("invalid numeric matrix in %s", path))
  }
  value
}

read_response <- function(path) {
  value <- as.numeric(utils::read.csv(path, header = TRUE)[[1L]])
  if (length(value) == 0L || any(!is.finite(value))) {
    stop(sprintf("invalid numeric response in %s", path))
  }
  value
}

transport_matrix <- function(x, duplicate_single_feature) {
  if (isTRUE(duplicate_single_feature)) {
    if (ncol(x) != 1L) {
      stop("saved p=1 transport is inconsistent with the supplied matrix")
    }
    # An exact duplicate preserves the only informative coordinate. A constant-zero dummy would
    # instead be sampled by randomForest's default mtry and materially degrade the residual model.
    x <- cbind(x, .rerf_duplicate = x[, 1L])
  }
  x
}

with_checked_warnings <- function(expression, context, allowed = character()) {
  seen <- character()
  value <- withCallingHandlers(
    expression,
    warning = function(condition) {
      seen <<- c(seen, conditionMessage(condition))
      invokeRestart("muffleWarning")
    }
  )
  unexpected <- seen[
    !vapply(seen, function(message) {
      any(vapply(allowed, grepl, logical(1L), x = message, fixed = TRUE))
    }, logical(1L))
  ]
  if (length(unexpected) > 0L) {
    stop(sprintf(
      "%s emitted unexpected warning(s): %s",
      context,
      paste(unique(unexpected), collapse = " | ")
    ))
  }
  list(value = value, warnings = unique(seen))
}

validate_lasso_status <- function(fit, context) {
  if (
    is.null(fit$lasso$jerr) ||
    length(fit$lasso$jerr) != 1L ||
    !is.finite(fit$lasso$jerr) ||
    fit$lasso$jerr != 0L
  ) {
    stop(sprintf("%s glmnet jerr=%s", context, paste(fit$lasso$jerr, collapse = ",")))
  }
  invisible(fit)
}

sanitize_metadata <- function(value) {
  value <- enc2utf8(as.character(value))
  gsub("[\t\r\n]+", " ", value)
}

emit_metadata <- function(values) {
  for (name in names(values)) {
    cat(name, "\t", sanitize_metadata(values[[name]]), "\n", sep = "")
  }
}

package_provenance <- function() {
  installed <- utils::installed.packages()
  dependencies <- tools::package_dependencies(
    packages = top_packages,
    db = installed,
    which = c("Depends", "Imports", "LinkingTo"),
    recursive = TRUE
  )
  packages <- sort(unique(c(top_packages, unlist(dependencies, use.names = FALSE))))
  packages <- packages[packages %in% rownames(installed)]

  values <- c(
    R = paste(R.version$major, R.version$minor, sep = "."),
    "runtime/version_string" = R.version.string,
    "runtime/platform" = R.version$platform,
    "runtime/os" = paste(
      unname(Sys.info()[c("sysname", "release", "machine")]),
      collapse = " "
    ),
    "runtime/BLAS" = unname(extSoftVersion()[["BLAS"]]),
    "runtime/LAPACK" = as.character(La_version()),
    "runtime/R_home" = R.home(),
    "runtime/reference_library" = reference_library,
    "runtime/reference_stack_marker_sha256" = unname(tools::sha256sum(stack_marker)),
    "runtime/library_paths" = paste(.libPaths(), collapse = " | "),
    "runtime/locale" = Sys.getlocale()
  )
  for (package in packages) {
    description_path <- file.path(find.package(package), "DESCRIPTION")
    built <- utils::packageDescription(package, fields = "Built")
    if (is.na(built) || length(built) == 0L) {
      built <- ""
    }
    values[[paste0("package/", package, "/version")]] <- release_version(package)
    values[[paste0("package/", package, "/built")]] <- as.character(built)
    values[[paste0("package/", package, "/library")]] <- find.package(package)
    values[[paste0("package/", package, "/description_sha256")]] <-
      unname(tools::sha256sum(description_path))
  }
  # Stable convenience keys used for exact-version enforcement in Python.
  for (package in top_packages) {
    values[[package]] <- release_version(package)
  }
  values
}

if (mode == "versions") {
  require_reference_packages()
  emit_metadata(package_provenance())
} else if (mode == "fit") {
  if (length(args) != 10L) {
    stop(
      paste(
        "fit expects x.csv y.csv model.rds lambda seed",
        "regenrf_version glmnet_version rf_version"
      )
    )
  }
  x_path <- args[[2L]]
  y_path <- args[[3L]]
  model_path <- args[[4L]]
  lambda <- as.numeric(args[[5L]])
  seed <- as.integer(args[[6L]])
  expected_regenrf <- args[[7L]]
  expected_glmnet <- args[[8L]]
  expected_rf <- args[[9L]]
  # The tenth argument is an explicit schema token, preventing an older Python/R bridge pair from
  # silently interpreting a shifted argument list.
  schema <- args[[10L]]
  if (schema != "regenrf-v1") {
    stop(sprintf("unsupported RERF bridge schema %s", schema))
  }
  versions <- require_reference_packages(expected_regenrf, expected_glmnet, expected_rf)

  x_original <- read_numeric_matrix(x_path)
  y <- read_response(y_path)
  if (nrow(x_original) != length(y)) {
    stop("X/y shape mismatch")
  }
  if (!is.finite(lambda) || lambda <= 0 || is.na(seed)) {
    stop("invalid fixed RERF configuration")
  }

  duplicate_single_feature <- ncol(x_original) == 1L
  x <- transport_matrix(x_original, duplicate_single_feature)
  set.seed(seed)
  fit_result <- with_checked_warnings(
    RegEnRF::RegEnRF(x = x, y = y, lambda = lambda),
    "RegEnRF fit",
    # RegEnRF 1.0.0 subtracts glmnet's n-by-1 prediction matrix from vector y. R 4.6 warns about
    # that upstream vector/array recycling even though dimensions and numeric values agree.
    allowed = "Recycling array of length 1 in vector-array arithmetic is deprecated."
  )
  fit <- fit_result$value
  if (!inherits(fit, "RegEnRF")) {
    stop("RegEnRF::RegEnRF returned an object with the wrong class")
  }
  validate_lasso_status(fit, "RegEnRF fit")

  expected_mtry <- max(1L, floor(ncol(x) / 3L))
  if (
    is.null(fit$rf$ntree) ||
    fit$rf$ntree != 500L ||
    is.null(fit$rf$mtry) ||
    fit$rf$mtry != expected_mtry
  ) {
    stop(sprintf(
      "RegEnRF/randomForest defaults changed (ntree=%s, mtry=%s; expected 500, %s)",
      paste(fit$rf$ntree, collapse = ","),
      paste(fit$rf$mtry, collapse = ","),
      expected_mtry
    ))
  }

  saveRDS(
    list(
      schema = "regenrf-v1",
      fit = fit,
      lambda = lambda,
      seed = seed,
      n_features_original = ncol(x_original),
      n_features_transport = ncol(x),
      duplicate_single_feature = duplicate_single_feature,
      expected_mtry = expected_mtry,
      allowed_fit_warnings = fit_result$warnings,
      versions = versions
    ),
    model_path
  )
} else if (mode == "predict") {
  if (length(args) != 8L) {
    stop(
      paste(
        "predict expects model.rds x.csv pred.csv",
        "regenrf_version glmnet_version rf_version"
      )
    )
  }
  model <- readRDS(args[[2L]])
  if (!identical(model$schema, "regenrf-v1")) {
    stop("unsupported or missing saved RERF model schema")
  }
  versions <- require_reference_packages(args[[5L]], args[[6L]], args[[7L]])
  if (!identical(unname(model$versions), unname(versions))) {
    stop("RERF reference-package versions changed between fit and predict")
  }
  if (args[[8L]] != "regenrf-v1") {
    stop(sprintf("unsupported RERF bridge schema %s", args[[8L]]))
  }

  x_original <- read_numeric_matrix(args[[3L]])
  if (ncol(x_original) != model$n_features_original) {
    stop("prediction feature-count mismatch")
  }
  x <- transport_matrix(x_original, model$duplicate_single_feature)
  validate_lasso_status(model$fit, "saved RegEnRF model")
  prediction_result <- with_checked_warnings(
    as.numeric(stats::predict(model$fit, newx = x)),
    "RegEnRF prediction"
  )
  prediction <- prediction_result$value
  if (length(prediction) != nrow(x) || any(!is.finite(prediction))) {
    stop("invalid or non-finite RegEnRF prediction")
  }
  utils::write.table(
    prediction,
    file = args[[4L]],
    sep = ",",
    row.names = FALSE,
    col.names = FALSE
  )
} else {
  stop(sprintf("unknown mode %s", mode))
}
