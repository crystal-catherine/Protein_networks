#!/usr/bin/env Rscript

# Confidence-weighted STRING network clustering for significant mediation indirect-effect proteins.
# Inputs are the significant indirect_proteins,
# and protein_index2.csv, whose non-missing protein columns define the background.

suppressPackageStartupMessages({
  library(readxl)
  library(readr)
  library(dplyr)
  library(stringr)
  library(tibble)
  library(purrr)
  library(igraph)
  library(STRINGdb)
})

`%||%` <- function(x, y) {
  if (is.null(x)) y else x
}

project_dir <- ".."
default_test_dir <- file.path(project_dir, "AAA_results/02_Protein_Mediation/prot_env-beha_new_SES/test")
default_mediation_table <- file.path(default_test_dir, "significant_indirect_effects_protein_index2_filtered.xlsx")
default_protein_index <- file.path(project_dir, "AAB_dataset/All/3_protein/protein_index2.csv")
default_outdir <- file.path(default_test_dir, "STRING_MCL_from_significant_indirect")
default_best_parameters_file <- file.path(
  default_test_dir,
  "STRING_MCL_grid_search",
  "STRING_MCL_best_parameters_by_comp.csv"
)

discard_empty <- function(x) {
  x[!is.na(x) & x != ""]
}

extract_symbol <- function(feature) {
  str_split_fixed(as.character(feature), ";", 2)[, 1] %>% str_trim()
}

parse_bool_arg <- function(x, arg_name) {
  value <- tolower(str_trim(as.character(x)))
  if (value %in% c("true", "t", "1", "yes", "y")) {
    return(TRUE)
  }
  if (value %in% c("false", "f", "0", "no", "n")) {
    return(FALSE)
  }
  stop(arg_name, " must be true or false.", call. = FALSE)
}

parse_args <- function(args) {
  parsed <- list(
    mediation_table = default_mediation_table,
    protein_index = default_protein_index,
    outdir = default_outdir,
    comps = "all",
    directions = "all", # all,positive,negative
    string_version = "12.0",
    species = "9606",
    score_cutoff = "700", # 150–400 low，400–700 medium，700–900 high，>900 highest confidence
    use_best_parameters = "true",
    best_parameters_file = default_best_parameters_file,
    min_cluster_size = "2",
    p_adjust_cutoff = "0.05",
    run_enrichment = "true",
    download_timeout = "600",
    string_input_directory = "",
    mcl_backend = "auto",
    mcl_expansion = "2",
    mcl_inflation = "2",
    mcl_max_iterations = "100",
    mcl_convergence_tol = "1e-6",
    mcl_prune_threshold = "1e-7",
    mcl_assignment_threshold = "1e-4"
  )

  for (arg in args) {
    if (!startsWith(arg, "--") || !str_detect(arg, "=")) {
      stop("Unsupported argument format: ", arg, call. = FALSE)
    }
    key_value <- strsplit(sub("^--", "", arg), "=", fixed = TRUE)[[1]]
    if (length(key_value) != 2) {
      stop("Unsupported argument format: ", arg, call. = FALSE)
    }
    key <- key_value[[1]]
    value <- key_value[[2]]
    if (!key %in% names(parsed)) {
      stop("Unknown argument: --", key, call. = FALSE)
    }
    parsed[[key]] <- value
  }

  parsed$comps <- strsplit(parsed$comps, ",", fixed = TRUE)[[1]] %>%
    str_trim() %>%
    discard_empty()
  parsed$directions <- strsplit(parsed$directions, ",", fixed = TRUE)[[1]] %>%
    str_trim() %>%
    discard_empty()
  parsed$run_enrichment <- parse_bool_arg(parsed$run_enrichment, "--run_enrichment")
  parsed$use_best_parameters <- parse_bool_arg(parsed$use_best_parameters, "--use_best_parameters")

  unsupported_directions <- setdiff(parsed$directions, c("all", "positive", "negative"))
  if (length(unsupported_directions) > 0) {
    stop("Unsupported directions: ", paste(unsupported_directions, collapse = ", "), call. = FALSE)
  }

  unsupported_backend <- setdiff(parsed$mcl_backend, c("auto", "builtin", "MCL"))
  if (length(unsupported_backend) > 0) {
    stop("--mcl_backend must be one of auto, builtin, MCL.", call. = FALSE)
  }

  parsed$species <- as.integer(parsed$species)
  parsed$score_cutoff <- as.integer(parsed$score_cutoff)
  if (is.na(parsed$score_cutoff)) {
    stop("--score_cutoff must be an integer STRING combined_score threshold.", call. = FALSE)
  }
  parsed$min_cluster_size <- as.integer(parsed$min_cluster_size)
  parsed$p_adjust_cutoff <- as.numeric(parsed$p_adjust_cutoff)
  parsed$download_timeout <- as.integer(parsed$download_timeout)
  parsed$mcl_expansion <- as.integer(parsed$mcl_expansion)
  parsed$mcl_inflation <- as.numeric(parsed$mcl_inflation)
  parsed$mcl_max_iterations <- as.integer(parsed$mcl_max_iterations)
  parsed$mcl_convergence_tol <- as.numeric(parsed$mcl_convergence_tol)
  parsed$mcl_prune_threshold <- as.numeric(parsed$mcl_prune_threshold)
  parsed$mcl_assignment_threshold <- as.numeric(parsed$mcl_assignment_threshold)

  parsed
}

read_best_parameters <- function(path, comps) {
  if (!file.exists(path)) {
    stop("Best-parameter table not found: ", path, call. = FALSE)
  }

  parameters <- readr::read_csv(path, show_col_types = FALSE)
  required <- c("Comp", "score_cutoff", "mcl_inflation")
  missing <- setdiff(required, colnames(parameters))
  if (length(missing) > 0) {
    stop("Best-parameter table is missing columns: ", paste(missing, collapse = ", "), call. = FALSE)
  }

  parameters <- parameters %>%
    transmute(
      Comp = as.character(Comp),
      score_cutoff = suppressWarnings(as.integer(score_cutoff)),
      mcl_inflation = suppressWarnings(as.numeric(mcl_inflation))
    )

  duplicated_comps <- parameters$Comp[duplicated(parameters$Comp)]
  if (length(duplicated_comps) > 0) {
    stop("Best-parameter table contains duplicate Comp values: ", paste(unique(duplicated_comps), collapse = ", "), call. = FALSE)
  }
  invalid <- parameters %>%
    filter(is.na(score_cutoff) | score_cutoff < 0 | is.na(mcl_inflation) | mcl_inflation <= 1)
  if (nrow(invalid) > 0) {
    stop("Best-parameter table contains invalid score_cutoff or mcl_inflation values.", call. = FALSE)
  }
  missing_comps <- setdiff(comps, parameters$Comp)
  if (length(missing_comps) > 0) {
    stop("Best-parameter table has no parameters for: ", paste(missing_comps, collapse = ", "), call. = FALSE)
  }

  parameters %>%
    filter(Comp %in% comps) %>%
    arrange(Comp)
}

resolve_comp_args <- function(args, comp, best_parameters) {
  if (!args$use_best_parameters) {
    return(args)
  }

  selected <- best_parameters %>% filter(Comp == comp)
  comp_args <- args
  comp_args$score_cutoff <- selected$score_cutoff[[1]]
  comp_args$mcl_inflation <- selected$mcl_inflation[[1]]
  comp_args
}

read_filtered_mediation <- function(path) {
  message("Reading filtered mediation table: ", path)
  if (str_detect(path, "\\.xlsx$")) {
    data <- readxl::read_xlsx(path, sheet = "significant_indirect")
  } else {
    data <- readr::read_csv(path, show_col_types = FALSE)
  }

  required <- c("Comp", "M", "protein_symbol", "Effect", "p_fdr_bh")
  missing <- setdiff(required, colnames(data))
  if (length(missing) > 0) {
    stop("Filtered mediation table is missing columns: ", paste(missing, collapse = ", "), call. = FALSE)
  }

  data %>%
    mutate(
      Comp = as.character(Comp),
      M = as.character(M),
      protein_symbol = ifelse(
        is.na(protein_symbol) | protein_symbol == "",
        extract_symbol(M),
        as.character(protein_symbol)
      ),
      Effect = suppressWarnings(as.numeric(Effect)),
      p_fdr_bh = suppressWarnings(as.numeric(p_fdr_bh))
    ) %>%
    filter(!is.na(M), M != "", !is.na(protein_symbol), protein_symbol != "")
}

read_background_proteins <- function(path) {
  message("Reading protein background from protein_index2: ", path)
  data <- readr::read_csv(path, na = c("", "NA", "NaN", "nan"), show_col_types = FALSE)
  protein_cols <- setdiff(colnames(data), "eid")
  has_values <- vapply(
    protein_cols,
    function(col) {
      values <- data[[col]]
      any(!is.na(values) & str_trim(as.character(values)) != "")
    },
    logical(1)
  )
  valid <- protein_cols[has_values]

  tibble(
    M = valid,
    protein_symbol = extract_symbol(valid)
  ) %>%
    filter(!is.na(protein_symbol), protein_symbol != "") %>%
    distinct(protein_symbol, .keep_all = TRUE)
}

filter_direction <- function(data, direction) {
  if (direction == "positive") {
    return(data %>% filter(!is.na(Effect), Effect > 0))
  }
  if (direction == "negative") {
    return(data %>% filter(!is.na(Effect), Effect < 0))
  }
  data
}

initialize_stringdb <- function(args) {
  input_directory <- args$string_input_directory
  if (is.null(input_directory) || input_directory == "") {
    input_directory <- file.path(args$outdir, "STRINGdb_cache")
  }
  dir.create(input_directory, recursive = TRUE, showWarnings = FALSE)

  cache_prefix <- paste0(args$species, ".protein")
  cache_paths <- c(
    aliases = file.path(input_directory, paste0(cache_prefix, ".aliases.v", args$string_version, ".txt.gz")),
    info = file.path(input_directory, paste0(cache_prefix, ".info.v", args$string_version, ".txt.gz")),
    links = file.path(input_directory, paste0(cache_prefix, ".links.v", args$string_version, ".txt.gz"))
  )
  if (all(file.exists(cache_paths))) {
    message("Using local STRING cache without network access: ", input_directory)
    return(initialize_local_stringdb(cache_paths))
  }

  STRINGdb::STRINGdb$new(
    version = args$string_version,
    species = args$species,
    score_threshold = 0,
    input_directory = input_directory
  )
}

initialize_local_stringdb <- function(cache_paths) {
  aliases <- readr::read_tsv(cache_paths[["aliases"]], show_col_types = FALSE, progress = FALSE)
  names(aliases)[[1]] <- "STRING_id"
  aliases <- aliases %>%
    transmute(
      lookup_key = str_to_upper(str_trim(as.character(alias))),
      STRING_id = as.character(STRING_id)
    )

  protein_info <- readr::read_tsv(cache_paths[["info"]], show_col_types = FALSE, progress = FALSE)
  names(protein_info)[[1]] <- "STRING_id"
  preferred_names <- protein_info %>%
    transmute(
      lookup_key = str_to_upper(str_trim(as.character(preferred_name))),
      STRING_id = as.character(STRING_id)
    )

  lookup <- bind_rows(preferred_names, aliases) %>%
    filter(!is.na(lookup_key), lookup_key != "", !is.na(STRING_id), STRING_id != "") %>%
    distinct(lookup_key, .keep_all = TRUE)

  links <- readr::read_delim(
    cache_paths[["links"]],
    delim = " ",
    col_select = c(protein1, protein2, combined_score),
    show_col_types = FALSE,
    progress = FALSE,
    trim_ws = TRUE
  ) %>%
    transmute(
      from = as.character(protein1),
      to = as.character(protein2),
      combined_score = suppressWarnings(as.numeric(combined_score))
    )

  local_db <- new.env(parent = emptyenv())
  local_db$backgroundV <- character()
  local_db$map <- function(data, column, removeUnmappedRows = FALSE) {
    mapped <- tibble::as_tibble(data) %>%
      mutate(
        .input_order = row_number(),
        .lookup_key = str_to_upper(str_trim(as.character(.data[[column]])))
      ) %>%
      left_join(lookup, by = c(".lookup_key" = "lookup_key")) %>%
      arrange(.input_order) %>%
      dplyr::select(-.input_order, -.lookup_key)
    if (removeUnmappedRows) {
      mapped <- mapped %>% filter(!is.na(STRING_id), STRING_id != "")
    }
    as.data.frame(mapped)
  }
  local_db$get_interactions <- function(string_ids) {
    selected_ids <- unique(as.character(string_ids))
    links %>%
      filter(from %in% selected_ids, to %in% selected_ids)
  }
  local_db$set_background <- function(string_ids) {
    local_db$backgroundV <- unique(as.character(string_ids))
    invisible(TRUE)
  }
  local_db
}

map_to_string_ids <- function(string_db, proteins) {
  input <- tibble(protein_symbol = unique(proteins)) %>%
    filter(!is.na(protein_symbol), protein_symbol != "")

  if (nrow(input) == 0) {
    return(tibble(protein_symbol = character(), STRING_id = character()))
  }

  message("Converting ", nrow(input), " protein symbols/aliases to STRING IDs.")
  string_db$map(as.data.frame(input), "protein_symbol", removeUnmappedRows = FALSE) %>%
    as_tibble() %>%
    distinct(protein_symbol, STRING_id, .keep_all = TRUE)
}

convert_selected_to_string_ids <- function(string_db, selected) {
  mapped <- map_to_string_ids(string_db, selected$protein_symbol)
  selected %>%
    left_join(mapped %>% dplyr::select(protein_symbol, STRING_id), by = "protein_symbol") %>%
    filter(!is.na(STRING_id), STRING_id != "")
}

set_string_background <- function(string_db, background_mapped) {
  if (nrow(background_mapped) == 0) {
    return(FALSE)
  }

  ok <- tryCatch(
    {
      string_db$set_background(background_mapped$STRING_id)
      TRUE
    },
    error = function(e) {
      message("STRINGdb background could not be set directly: ", conditionMessage(e))
      FALSE
    }
  )
  ok
}

get_weighted_edges <- function(string_db, mapped, score_cutoff) {
  if (nrow(mapped) < 2) {
    return(tibble(from = character(), to = character(), combined_score = numeric()))
  }

  interactions <- string_db$get_interactions(mapped$STRING_id) %>%
    as_tibble()

  if (nrow(interactions) == 0) {
    return(tibble(from = character(), to = character(), combined_score = numeric()))
  }

  interactions %>%
    mutate(combined_score = suppressWarnings(as.numeric(combined_score))) %>%
    filter(!is.na(combined_score), combined_score >= score_cutoff) %>%
    semi_join(mapped, by = c("from" = "STRING_id")) %>%
    semi_join(mapped, by = c("to" = "STRING_id")) %>%
    filter(from != to) %>%
    distinct(from, to, .keep_all = TRUE)
}

normalize_columns <- function(mat) {
  col_sums <- colSums(mat)
  zero_cols <- which(col_sums == 0)
  if (length(zero_cols) > 0) {
    mat[cbind(zero_cols, zero_cols)] <- 1
    col_sums <- colSums(mat)
  }
  sweep(mat, 2, col_sums, "/")
}

run_builtin_mcl <- function(adj, args) {
  if (nrow(adj) == 0) {
    return(adj)
  }

  max_weight <- max(adj)
  if (is.finite(max_weight) && max_weight > 1) {
    adj <- adj / max_weight
  }
  diag(adj) <- 1
  mat <- normalize_columns(adj)

  for (iteration in seq_len(args$mcl_max_iterations)) {
    previous <- mat
    expanded <- mat
    for (i in seq_len(args$mcl_expansion - 1)) {
      expanded <- expanded %*% mat
    }
    inflated <- expanded ^ args$mcl_inflation
    inflated[inflated < args$mcl_prune_threshold] <- 0
    diag(inflated) <- pmax(diag(inflated), args$mcl_prune_threshold)
    mat <- normalize_columns(inflated)

    if (max(abs(mat - previous)) < args$mcl_convergence_tol) {
      message("MCL converged after ", iteration, " iterations.")
      break
    }
  }

  mat
}

run_mcl <- function(adj, args) {
  if (args$mcl_backend %in% c("auto", "MCL") && requireNamespace("MCL", quietly = TRUE)) {
    package_result <- tryCatch(
      {
        mcl_fun <- get("mcl", envir = asNamespace("MCL"))
        mcl_fun(adj, addLoops = TRUE, expansion = args$mcl_expansion, inflation = args$mcl_inflation)
      },
      error = function(e) {
        message("MCL package call failed; using builtin MCL fallback. Error: ", conditionMessage(e))
        NULL
      }
    )

    if (is.matrix(package_result)) {
      return(package_result)
    }
    if (is.list(package_result) && !is.null(package_result$M) && is.matrix(package_result$M)) {
      return(package_result$M)
    }
    if (is.list(package_result) && !is.null(package_result$matrix) && is.matrix(package_result$matrix)) {
      return(package_result$matrix)
    }
  }

  if (args$mcl_backend == "MCL") {
    stop("The MCL package was requested but did not return a matrix-like result.", call. = FALSE)
  }

  run_builtin_mcl(adj, args)
}

clusters_from_flow <- function(flow, vertex_names, threshold) {
  if (length(vertex_names) == 0) {
    return(integer())
  }

  linked <- (flow > threshold) | (t(flow) > threshold)
  diag(linked) <- FALSE
  edge_idx <- which(linked, arr.ind = TRUE)

  vertices <- tibble(name = vertex_names)
  if (nrow(edge_idx) == 0) {
    return(seq_along(vertex_names))
  }

  edges <- tibble(
    from = vertex_names[edge_idx[, "row"]],
    to = vertex_names[edge_idx[, "col"]]
  ) %>%
    filter(from != to) %>%
    distinct()

  graph <- igraph::graph_from_data_frame(edges, directed = FALSE, vertices = vertices)
  as.integer(igraph::components(graph)$membership)
}

build_mcl_clusters <- function(mapped, edges, args) {
  if (nrow(mapped) == 0) {
    return(tibble(STRING_id = character(), protein_symbol = character(), cluster = integer()))
  }

  vertices <- mapped %>%
    transmute(name = STRING_id, protein_symbol = protein_symbol) %>%
    distinct(name, .keep_all = TRUE)

  if (nrow(edges) == 0) {
    return(vertices %>% transmute(STRING_id = name, protein_symbol, cluster = row_number()))
  }

  graph <- igraph::graph_from_data_frame(
    d = edges %>% transmute(from, to, weight = combined_score),
    directed = FALSE,
    vertices = vertices
  ) %>%
    igraph::simplify(edge.attr.comb = list(weight = "max", "ignore"))

  adj <- igraph::as_adjacency_matrix(graph, attr = "weight", sparse = FALSE)
  flow <- run_mcl(adj, args)
  membership <- clusters_from_flow(flow, igraph::V(graph)$name, args$mcl_assignment_threshold)

  tibble(
    STRING_id = igraph::V(graph)$name,
    protein_symbol = igraph::V(graph)$protein_symbol,
    cluster = membership
  ) %>%
    arrange(cluster, protein_symbol)
}

map_symbols_to_entrez <- function(symbols) {
  mapped <- AnnotationDbi::mapIds(
    org.Hs.eg.db::org.Hs.eg.db,
    keys = unique(symbols),
    keytype = "SYMBOL",
    column = "ENTREZID",
    multiVals = "first"
  )

  tibble(
    SYMBOL = names(mapped),
    ENTREZID = unname(mapped)
  ) %>%
    filter(!is.na(ENTREZID), ENTREZID != "") %>%
    distinct(SYMBOL, ENTREZID)
}

build_enrichment_background <- function(background_proteins) {
  background_symbols <- background_proteins %>%
    filter(!is.na(protein_symbol), protein_symbol != "") %>%
    distinct(protein_symbol) %>%
    pull(protein_symbol)

  background_entrez_map <- map_symbols_to_entrez(background_symbols)

  list(
    symbols = background_symbols,
    entrez = background_entrez_map$ENTREZID,
    entrez_map = background_entrez_map
  )
}

format_enrich_result <- function(enrich_obj, cluster_id, comp, direction, db_name) {
  if (is.null(enrich_obj) || nrow(enrich_obj@result) == 0) {
    return(tibble())
  }

  as_tibble(enrich_obj@result) %>%
    transmute(
      Comp = comp,
      Direction = direction,
      Cluster = cluster_id,
      Database = db_name,
      ID,
      Description,
      GeneRatio,
      BgRatio,
      pvalue,
      p.adjust,
      qvalue,
      geneID,
      Count
    )
}

filter_enrich_result <- function(data, p_adjust_cutoff) {
  if (nrow(data) == 0 || !"p.adjust" %in% colnames(data)) {
    return(tibble())
  }

  data %>%
    filter(!is.na(.data$p.adjust), .data$p.adjust <= p_adjust_cutoff)
}

kegg_annotation_cache <- local({
  initialized <- FALSE
  annotation <- NULL

  function() {
    if (!initialized) {
      initialized <<- TRUE
      annotation <<- tryCatch({
        kegg <- clusterProfiler:::download_KEGG(
          species = "hsa",
          keggType = "KEGG",
          keyType = "ncbi-geneid"
        )
        term2gene <- as_tibble(kegg$KEGGPATHID2EXTID)
        term2name <- as_tibble(kegg$KEGGPATHID2NAME)
        names(term2gene) <- c("term", "gene")
        names(term2name) <- c("term", "name")
        list(term2gene = term2gene, term2name = term2name)
      }, error = function(e) {
        message("Unable to retrieve KEGG annotation once for this run: ", conditionMessage(e))
        NULL
      })
    }
    annotation
  }
})

annotate_cluster <- function(symbols, cluster_id, comp, direction, p_adjust_cutoff, background) {
  symbol_map <- map_symbols_to_entrez(symbols)
  entrez <- symbol_map$ENTREZID

  if (length(entrez) < 2) {
    return(list(GO_BP = tibble(), KEGG = tibble(), Reactome = tibble()))
  }

  go_bp <- tryCatch(
    clusterProfiler::enrichGO(
      gene = symbols,
      universe = background$symbols,
      OrgDb = org.Hs.eg.db::org.Hs.eg.db,
      keyType = "SYMBOL",
      ont = "BP",
      pAdjustMethod = "BH",
      pvalueCutoff = 1,
      qvalueCutoff = 1,
      readable = TRUE
    ),
    error = function(e) NULL
  )

  kegg_annotation <- kegg_annotation_cache()
  kegg <- if (is.null(kegg_annotation)) {
    NULL
  } else {
    tryCatch(
      clusterProfiler::enricher(
        gene = entrez,
        universe = background$entrez,
        TERM2GENE = kegg_annotation$term2gene,
        TERM2NAME = kegg_annotation$term2name,
        pAdjustMethod = "BH",
        pvalueCutoff = 1,
        qvalueCutoff = 1
      ),
      error = function(e) NULL
    )
  }

  reactome <- tryCatch(
    ReactomePA::enrichPathway(
      gene = entrez,
      universe = background$entrez,
      organism = "human",
      pAdjustMethod = "BH",
      pvalueCutoff = 1,
      qvalueCutoff = 1,
      readable = TRUE
    ),
    error = function(e) NULL
  )

  list(
    GO_BP = format_enrich_result(go_bp, cluster_id, comp, direction, "GO_BP"),
    KEGG = format_enrich_result(kegg, cluster_id, comp, direction, "KEGG"),
    Reactome = format_enrich_result(reactome, cluster_id, comp, direction, "Reactome")
  ) %>%
    map(filter_enrich_result, p_adjust_cutoff = p_adjust_cutoff)
}

annotate_clusters <- function(cluster_table, comp, direction, args, background) {
  if (nrow(cluster_table) == 0) {
    empty <- tibble()
    return(list(GO_BP = empty, KEGG = empty, Reactome = empty))
  }

  eligible_clusters <- cluster_table %>%
    count(cluster, name = "cluster_size") %>%
    filter(cluster_size >= args$min_cluster_size)

  if (nrow(eligible_clusters) == 0) {
    empty <- tibble()
    return(list(GO_BP = empty, KEGG = empty, Reactome = empty))
  }

  annotated <- eligible_clusters$cluster %>%
    map(function(cluster_id) {
      symbols <- cluster_table %>%
        filter(cluster == cluster_id) %>%
        pull(protein_symbol)
      annotate_cluster(symbols, cluster_id, comp, direction, args$p_adjust_cutoff, background)
    })

  list(
    GO_BP = bind_rows(map(annotated, "GO_BP")),
    KEGG = bind_rows(map(annotated, "KEGG")),
    Reactome = bind_rows(map(annotated, "Reactome"))
  )
}

write_table <- function(data, path) {
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  readr::write_csv(data, path)
}

process_comp_direction <- function(comp, direction, mediation_df, args, string_db, background, background_mapped) {
  message("Processing ", comp, " ", direction)
  selected <- mediation_df %>%
    filter(Comp == comp) %>%
    filter_direction(direction) %>%
    arrange(p_fdr_bh, desc(abs(Effect)), protein_symbol)

  outdir <- file.path(args$outdir, comp, direction)
  dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

  selected_string <- convert_selected_to_string_ids(string_db, selected)
  mapped <- selected_string %>%
    distinct(protein_symbol, STRING_id)
  edges <- get_weighted_edges(string_db, mapped, args$score_cutoff)
  clusters <- build_mcl_clusters(mapped, edges, args)

  cluster_members <- clusters %>%
    group_by(cluster) %>%
    mutate(cluster_size = n()) %>%
    ungroup() %>%
    left_join(
      selected_string %>% dplyr::select(M, protein_symbol, STRING_id, Effect, SE, p, LLCI, ULCI, p_bonferroni, p_fdr_bh),
      by = "protein_symbol"
    ) %>%
    mutate(
      mediation_effect_direction = case_when(
        is.na(Effect) ~ "unknown",
        Effect > 0 ~ "positive",
        Effect < 0 ~ "negative",
        TRUE ~ "zero"
      )
    ) %>%
    relocate(mediation_effect_direction, .after = Effect) %>%
    arrange(cluster, p_fdr_bh, protein_symbol)

  empty_annotations <- list(GO_BP = tibble(), KEGG = tibble(), Reactome = tibble())
  annotations <- if (args$run_enrichment) {
    annotate_clusters(clusters, comp, direction, args, background)
  } else {
    empty_annotations
  }

  write_table(selected, file.path(outdir, "input_selected_indirect_effects.csv"))
  write_table(selected_string, file.path(outdir, "input_selected_with_STRING_ids.csv"))
  write_table(mapped, file.path(outdir, "string_mapped_proteins.csv"))
  write_table(edges, file.path(outdir, paste0("string_edges_weighted_score_cutoff_", args$score_cutoff, ".csv")))
  write_table(cluster_members, file.path(outdir, "string_mcl_clusters.csv"))
  if (args$run_enrichment) {
    write_table(annotations$GO_BP, file.path(outdir, "cluster_GO_BP_enrichment.csv"))
    write_table(annotations$KEGG, file.path(outdir, "cluster_KEGG_enrichment.csv"))
    write_table(annotations$Reactome, file.path(outdir, "cluster_Reactome_enrichment.csv"))
  }

  tibble(
    Comp = comp,
    Direction = direction,
    Input_proteins = nrow(selected),
    STRING_mapped_proteins = nrow(mapped),
    Background_proteins = length(background$symbols),
    STRING_mapped_background = nrow(background_mapped),
    STRING_score_cutoff = args$score_cutoff,
    MCL_inflation = args$mcl_inflation,
    Weighted_edges = nrow(edges),
    MCL_clusters = n_distinct(clusters$cluster),
    Enrichment_run = args$run_enrichment,
    Clusters_annotated = if (args$run_enrichment) {
      clusters %>%
        count(cluster) %>%
        filter(n >= args$min_cluster_size) %>%
        nrow()
    } else {
      NA_integer_
    },
    GO_BP_terms = if (args$run_enrichment) nrow(annotations$GO_BP) else NA_integer_,
    KEGG_terms = if (args$run_enrichment) nrow(annotations$KEGG) else NA_integer_,
    Reactome_terms = if (args$run_enrichment) nrow(annotations$Reactome) else NA_integer_
  )
}

main <- function() {
  args <- parse_args(commandArgs(trailingOnly = TRUE))
  dir.create(args$outdir, recursive = TRUE, showWarnings = FALSE)
  options(timeout = max(getOption("timeout"), args$download_timeout))

  mediation_df <- read_filtered_mediation(args$mediation_table)
  background_proteins <- read_background_proteins(args$protein_index)
  background_symbols <- background_proteins %>%
    distinct(protein_symbol) %>%
    pull(protein_symbol)
  background <- if (args$run_enrichment) {
    build_enrichment_background(background_proteins)
  } else {
    message("Skipping enrichment analysis; running STRING + MCL only.")
    list(symbols = background_symbols, entrez = character(), entrez_map = tibble())
  }

  if (!"all" %in% args$comps) {
    mediation_df <- mediation_df %>% filter(Comp %in% args$comps)
  }
  comps <- sort(unique(mediation_df$Comp))
  if (length(comps) == 0) {
    stop("No matching Comp values found in mediation table.", call. = FALSE)
  }
  best_parameters <- if (args$use_best_parameters) {
    message("Reading Comp-specific STRING + MCL parameters: ", args$best_parameters_file)
    read_best_parameters(args$best_parameters_file, comps)
  } else {
    tibble(
      Comp = comps,
      score_cutoff = args$score_cutoff,
      mcl_inflation = args$mcl_inflation
    )
  }

  if (args$run_enrichment) {
    message(
      "Using protein_index2 background: ",
      length(background$symbols),
      " protein symbols; ",
      length(background$entrez),
      " mapped Entrez IDs."
    )
  } else {
    message("Using protein_index2 STRING background: ", length(background$symbols), " protein symbols.")
  }

  string_db <- initialize_stringdb(args)
  background_mapped <- map_to_string_ids(string_db, background$symbols)
  background_set <- set_string_background(string_db, background_mapped)
  write_table(background_proteins, file.path(args$outdir, "protein_index2_nonmissing_background.csv"))
  write_table(background_mapped, file.path(args$outdir, "string_mapped_background.csv"))
  write_table(best_parameters, file.path(args$outdir, "STRING_MCL_parameters_used.csv"))

  run_summary <- map_dfr(comps, function(comp) {
    comp_args <- resolve_comp_args(args, comp, best_parameters)
    message(
      "Using parameters for ", comp,
      ": score_cutoff=", comp_args$score_cutoff,
      "; mcl_inflation=", comp_args$mcl_inflation
    )
    map_dfr(args$directions, function(direction) {
      process_comp_direction(comp, direction, mediation_df, comp_args, string_db, background, background_mapped)
    })
  })

  write_table(run_summary, file.path(args$outdir, "STRING_MCL_run_summary.csv"))
  writeLines(
    c(
      paste0("mediation_table=", args$mediation_table),
      paste0("protein_index=", args$protein_index),
      paste0("comps=", paste(comps, collapse = ",")),
      paste0("directions=", paste(args$directions, collapse = ",")),
      paste0("use_best_parameters=", args$use_best_parameters),
      paste0("best_parameters_file=", args$best_parameters_file),
      paste0("manual_score_cutoff=", args$score_cutoff),
      paste0("manual_mcl_inflation=", args$mcl_inflation),
      paste0("run_enrichment=", args$run_enrichment),
      paste0("download_timeout=", args$download_timeout),
      paste0("string_input_directory=", ifelse(args$string_input_directory == "", file.path(args$outdir, "STRINGdb_cache"), args$string_input_directory)),
      paste0("mcl_backend=", args$mcl_backend),
      paste0("mcl_expansion=", args$mcl_expansion),
      paste0("string_background_set=", background_set),
      paste0("output_dir=", args$outdir)
    ),
    file.path(args$outdir, "STRING_MCL.log")
  )
  message("Finished. Results written to: ", args$outdir)
}

main()
