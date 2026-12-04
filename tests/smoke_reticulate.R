config <- reticulate::py_config()
print(config)
cat(R.version.string, "with reticulate", as.character(packageVersion("reticulate")), "\n")
stopifnot(identical(
  normalizePath(config$python, mustWork = TRUE),
  normalizePath(Sys.getenv("RETICULATE_PYTHON"), mustWork = TRUE)
))

source(commandArgs(trailingOnly = TRUE)[[1L]])

set.seed(17)
data <- matrix(rnorm(17L * 4L, mean = 3), nrow = 17L)
dimnames(data) <- list(paste0("cell", seq_len(nrow(data))),
                       paste0("feature", seq_len(ncol(data))))
masks <- matrix(0, nrow(data), ncol(data))
masks[seq(1L, nrow(data), by = 2L), 1L] <- -1
data[masks == -1] <- 0

checkpoint_dir <- tempfile("scvaeit-checkpoint-")
result <- vae(
  data, masks, batches_cate = NULL, batches_cont = NULL,
  dimensions = 8L, dim_latent = 2L, dim_block_embed = 3L,
  dim_block_enc = 6L, dim_block_dec = 6L, num_epoch = 1L,
  num_repeat = 1L, batch_size = 8L, batch_size_inference = 8L,
  L = 2L, seed = 17L, model_dir = checkpoint_dir, verbose = FALSE
)

stopifnot(
  identical(dimnames(result$X_imp), dimnames(data)),
  identical(dimnames(result$X_blend), dimnames(data)),
  all(is.finite(result$X_imp)),
  identical(result$X_blend[masks == 0], data[masks == 0]),
  identical(result$X_blend[masks == -1], result$X_imp[masks == -1]),
  file.exists(file.path(checkpoint_dir, "checkpoint"))
)
unlink(checkpoint_dir, recursive = TRUE)
