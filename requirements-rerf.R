# R dependencies for the independent RegEnRF reference-package adapter.
#
# Run from anywhere with:
#   Rscript --vanilla requirements-rerf.R
#
# The three direct reference packages are installed into a staged, isolated repo-local library.
# A completed stack replaces the prior one only after every checksum, install, version, path, and
# load check succeeds. In particular, install.packages() warnings are fatal: R must never accept a
# visible older same-version package after a failed source build.

cran <- "https://cloud.r-project.org"
archive_override <- Sys.getenv("RERF_ARCHIVE_DIR")
if (nzchar(archive_override)) {
  archive_override <- normalizePath(path.expand(archive_override), mustWork = TRUE)
}

script_argument <- grep("^--file=", commandArgs(trailingOnly = FALSE), value = TRUE)
if (length(script_argument) != 1L) {
  stop("cannot resolve requirements-rerf.R location")
}
script_path <- normalizePath(
  sub("^--file=", "", script_argument[[1L]]),
  mustWork = TRUE
)
repo_root <- dirname(script_path)
library_override <- Sys.getenv("RERF_R_LIBRARY")
reference_library <- if (nzchar(library_override)) {
  path.expand(library_override)
} else {
  file.path(repo_root, ".groupc_r_lib")
}
reference_library <- normalizePath(reference_library, mustWork = FALSE)
if (
  identical(reference_library, normalizePath(repo_root, mustWork = TRUE)) ||
  identical(dirname(reference_library), reference_library) ||
  identical(reference_library, normalizePath(path.expand("~"), mustWork = TRUE))
) {
  stop(sprintf("refusing unsafe RERF reference-library path: %s", reference_library))
}
dir.create(dirname(reference_library), recursive = TRUE, showWarnings = FALSE)
if (file.access(dirname(reference_library), 2L) != 0L) {
  stop(sprintf(
    "RERF reference-library parent is not writable: %s",
    dirname(reference_library)
  ))
}

source_spec <- function(package, version, sha256) {
  archive <- sprintf("%s_%s.tar.gz", package, version)
  list(
    version = version,
    sha256 = sha256,
    artifact = "CRAN source",
    archive = archive,
    type = "source",
    urls = c(
      sprintf("%s/src/contrib/%s", cran, archive),
      sprintf("%s/src/contrib/Archive/%s/%s", cran, package, archive)
    )
  )
}

glmnet_spec <- source_spec(
  "glmnet",
  "5.0",
  "f0b23da6383a45d502cd138b64da6300422d9b8d7b2c4f14627d412cde79d2a0"
)
regenrf_spec <- source_spec(
  "RegEnRF",
  "1.0.0",
  "92b3ee2b7313a03afd7f56dffc078efe381c08ae1e37ba66b056e06b52e072bb"
)

is_cran_r46_arm64_macos <- (
  identical(Sys.info()[["sysname"]], "Darwin") &&
  startsWith(R.version$platform, "aarch64-apple-darwin") &&
  identical(paste(R.version$major, strsplit(R.version$minor, ".", fixed = TRUE)[[1L]][1L],
                  sep = "."), "4.6")
)
randomforest_spec <- if (is_cran_r46_arm64_macos) {
  # randomForest contains Fortran. The official CRAN R 4.6 arm64 binary is the reproducible
  # no-toolchain artifact for the target laptop; it is still archive- and checksum-pinned.
  list(
    version = "4.7-1.2",
    sha256 = "62c1e181e80233c1d232d7ea16e97277d56faa9b539bce12550e3f1d37810f4a",
    artifact = "official CRAN R 4.6 arm64 macOS binary",
    archive = "randomForest_4.7-1.2.tgz",
    type = .Platform$pkgType,
    urls = sprintf(
      "%s/bin/macosx/sonoma-arm64/contrib/4.6/randomForest_4.7-1.2.tgz",
      cran
    )
  )
} else {
  source_spec(
    "randomForest",
    "4.7-1.2",
    "aad33227b648bad50412849d7e0fed00fd07f1d1d4a14fa015b4b9f939b04a11"
  )
}

# Dependency order matters: RegEnRF is installed only after both engines.
required <- list(
  glmnet = glmnet_spec,
  randomForest = randomforest_spec,
  RegEnRF = regenrf_spec
)

staging_library <- tempfile(
  pattern = paste0(basename(reference_library), "-staging-"),
  tmpdir = dirname(reference_library)
)
if (!dir.create(staging_library, recursive = FALSE, showWarnings = FALSE)) {
  stop(sprintf("could not create staged RERF library: %s", staging_library))
}

install_with_fatal_warnings <- function(...) {
  withCallingHandlers(
    utils::install.packages(...),
    warning = function(condition) {
      stop(sprintf(
        "R package installation warning treated as fatal: %s",
        conditionMessage(condition)
      ), call. = FALSE)
    }
  )
}

release_version <- function(package, library) {
  description <- try(
    utils::packageDescription(package, lib.loc = library, fields = "Version"),
    silent = TRUE
  )
  if (inherits(description, "try-error") || length(description) == 0L || is.na(description)) {
    return(NA_character_)
  }
  as.character(description)
}

install_exact <- function(package, spec, library) {
  download_directory <- tempfile(pattern = paste0(package, "-archive-"))
  if (!dir.create(download_directory, showWarnings = FALSE)) {
    stop(sprintf("could not create download directory for %s", package))
  }
  # macOS install.packages() recognizes a local binary only under its canonical
  # PACKAGE_VERSION.tgz archive name.
  target <- file.path(download_directory, spec$archive)
  on.exit(unlink(download_directory, recursive = TRUE, force = TRUE), add = TRUE)
  downloaded <- FALSE
  if (nzchar(archive_override)) {
    cached <- file.path(archive_override, spec$archive)
    if (!file.exists(cached) || !file.copy(cached, target, overwrite = TRUE)) {
      stop(sprintf("missing cached pinned archive %s", cached))
    }
    downloaded <- file.info(target)$size > 0L
  } else {
    for (url in spec$urls) {
      if (file.exists(target)) {
        unlink(target)
      }
      attempt <- try(
        suppressWarnings(utils::download.file(url, target, mode = "wb", quiet = TRUE)),
        silent = TRUE
      )
      if (
        !inherits(attempt, "try-error") &&
        file.exists(target) &&
        file.info(target)$size > 0L
      ) {
        downloaded <- TRUE
        break
      }
    }
  }
  if (!downloaded) {
    stop(sprintf("could not download pinned archive %s", spec$archive))
  }
  got_sha256 <- unname(tools::sha256sum(target))
  if (!identical(got_sha256, spec$sha256)) {
    stop(sprintf(
      "%s checksum %s != required %s",
      spec$archive,
      got_sha256,
      spec$sha256
    ))
  }

  install_with_fatal_warnings(
    target,
    repos = NULL,
    type = spec$type,
    lib = library
  )
  installed_path <- find.package(package, lib.loc = library, quiet = TRUE)
  if (
    length(installed_path) != 1L ||
    !identical(
      normalizePath(dirname(installed_path), mustWork = TRUE),
      normalizePath(library, mustWork = TRUE)
    )
  ) {
    stop(sprintf(
      "%s did not install inside the staged reference library %s",
      package,
      library
    ))
  }
  got <- release_version(package, library)
  if (!identical(got, spec$version)) {
    stop(sprintf(
      "%s version %s was installed, but the clean run requires %s",
      package,
      got,
      spec$version
    ))
  }
}

completed <- FALSE
tryCatch(
  {
    old_libraries <- .libPaths()
    .libPaths(unique(c(staging_library, old_libraries)))

    # Local exact-archive installation does not resolve dependencies. Bootstrap only packages
    # absent from the current R installation; their realized versions/builds are recorded in the
    # clean manifest and are not described as archive-pinned.
    bootstrap <- c(
      "Matrix",
      "foreach",
      "shape",
      "survival",
      "Rcpp",
      "RcppEigen",
      "iterators"
    )
    missing_bootstrap <- bootstrap[
      !vapply(bootstrap, requireNamespace, logical(1L), quietly = TRUE)
    ]
    if (length(missing_bootstrap) > 0L) {
      message(
        "Installing unpinned bootstrap dependencies from CRAN: ",
        paste(missing_bootstrap, collapse = ", ")
      )
      install_with_fatal_warnings(
        missing_bootstrap,
        repos = cran,
        lib = staging_library,
        dependencies = c("Depends", "Imports", "LinkingTo")
      )
    }
    still_missing <- bootstrap[
      !vapply(bootstrap, requireNamespace, logical(1L), quietly = TRUE)
    ]
    if (length(still_missing) > 0L) {
      stop(sprintf(
        "could not install required bootstrap dependencies: %s",
        paste(still_missing, collapse = ", ")
      ))
    }

    for (package in names(required)) {
      install_exact(package, required[[package]], staging_library)
    }
    for (package in names(required)) {
      if (!requireNamespace(package, lib.loc = staging_library, quietly = TRUE)) {
        stop(sprintf(
          "%s was installed but cannot load from staged library %s",
          package,
          staging_library
        ))
      }
      loaded_path <- getNamespaceInfo(asNamespace(package), "path")
      if (!identical(
        normalizePath(dirname(loaded_path), mustWork = TRUE),
        normalizePath(staging_library, mustWork = TRUE)
      )) {
        stop(sprintf(
          "%s resolved outside the staged reference library: %s",
          package,
          loaded_path
        ))
      }
    }

    marker <- c(
      "schema\t1",
      sprintf("R\t%s", paste(R.version$major, R.version$minor, sep = ".")),
      sprintf("platform\t%s", R.version$platform),
      vapply(names(required), function(package) {
        spec <- required[[package]]
        paste(
          package,
          spec$version,
          spec$artifact,
          spec$sha256,
          sep = "\t"
        )
      }, character(1L))
    )
    writeLines(marker, file.path(staging_library, ".groupc-rerf-stack.tsv"))

    backup_library <- paste0(reference_library, ".previous-", Sys.getpid())
    if (file.exists(backup_library) || dir.exists(backup_library)) {
      stop(sprintf("refusing existing RERF library backup path: %s", backup_library))
    }
    had_previous <- dir.exists(reference_library)
    if (had_previous && !file.rename(reference_library, backup_library)) {
      stop(sprintf("could not stage previous RERF library: %s", reference_library))
    }
    if (!file.rename(staging_library, reference_library)) {
      if (had_previous && !file.rename(backup_library, reference_library)) {
        stop(sprintf(
          "could not activate staged RERF library or restore backup %s",
          backup_library
        ))
      }
      stop("could not activate staged RERF reference library")
    }
    completed <- TRUE
    if (had_previous) {
      unlink(backup_library, recursive = TRUE, force = TRUE)
    }
  },
  error = function(condition) {
    stop(condition)
  },
  finally = {
    if (!completed && dir.exists(staging_library)) {
      unlink(staging_library, recursive = TRUE, force = TRUE)
    }
  }
)

message(
  "Isolated checksum-pinned RegEnRF stack ready in ",
  reference_library,
  ": ",
  paste(vapply(names(required), function(package) {
    spec <- required[[package]]
    sprintf("%s %s [%s]", package, spec$version, spec$artifact)
  }, character(1L)), collapse = ", ")
)
message(
  "Bootstrap dependencies are not archive-pinned; the clean Group-C manifest records their ",
  "exact installed versions, DESCRIPTION hashes, build fields, and library paths."
)
