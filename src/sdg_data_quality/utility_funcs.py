import uuid
from typing import Literal

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from duckdb import DuckDBPyConnection
from sdg_utils.db import (
    ddb_append_rows_to_table,
    ddb_col_exists,
    ddb_create_empty_table_from_cols,
    ddb_create_table_from_df,
    ddb_read_table_as_df,
    ddb_add_and_populate_col_from_df
)
from pandas import DataFrame
from scipy.stats import kurtosis, skew
from sklearn.feature_extraction.text import CountVectorizer


def compute_cosine_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    method: Literal["angular", "raw_cosine"] = "angular",
) -> torch.Tensor:
    """
    Computes cosine-based distance(s) between `x` and `y`.

    The distance can be computed using various methods,
    where a method is a function mapping the cosine
    of the angle between `x` and `y` is to a scalar representing
    "distance". Each method emphasizes different ranges of
    the angle.

    Note that the cosine of an angle (often referred to as
    "cosine similarity") does not satisfy the axioms of a
    metric space. Therefore, no cosine-based
    distance/similarity measure is a formal metric in the
    strict mathematical sense, so the use of terms such as
    "distance" and "metric" in this context is conventional,
    but not formal.

    Args:
        x, y (torch.Tensor): Tensors representing vectors, or
            batches of vectors.
        method (Literal["angular", "raw_cosine"]): The distance
            calculation method. The `angular` distance depends
            linearly on the angle. The `raw_cosine` distance
            symmetrically de-emphasizes very small and very
            large angles (i.e. angles close to 0 and pi),
            losing precision in these ranges [3].

    Returns:
        torch.Tensor: The distance tensor. A distance of 0 represents
            "maximum similarity", while 1 represents "no similarity".
            If `x` and `y` are both 1-D, a scalar tensor is returned.
            If either `x` or `y` is 2-D, a matrix of distances is
            returned with shape `(x.shape[0], y.shape[0])`.

    Raises:
        ValueError: If `x` and `y` do not both have 1 or 2 dimensions,
            or if the `method` is invalid.

    Notes:
        The default `method` is `angular`, also known as "angular
        cosine distance", because "studies suggest that it performs
        better on average than raw cosine similarity [1, 2].

    References:
        1. https://arxiv.org/pdf/1803.11175
        2. https://dl.acm.org/doi/pdf/10.1145/3411764.34 b45782
        3. https://math.stackexchange.com/questions/2874940/cosine-similarity-vs-angular-distance
        4. https://dl.acm.org/doi/pdf/10.1145/3411764.3445782
    """
    # single VS batch vectors
    if x.dim() == 1 and y.dim() == 1:
        cos_of_angle = F.cosine_similarity(x, y, dim=0).clamp(-1, 1)
    elif x.dim() == 2 and y.dim() == 2:
        cos_of_angle = F.cosine_similarity(
            x[:, None, :], y[None, :, :], dim=2
        ).clamp(-1, 1)
    else:
        raise ValueError(
            f"""Cannot calculate distance between x and y. 
            They must both be 1-D or 2-D tensors, instead
            {x.dim()=}, and {y.dim()=}."""
        )
    # get distance based on method
    if method == "raw_cosine":
        # raw cosine distance in [0,1], following [3]
        return 0.5 * (cos_of_angle +1)
    elif method == "angular":
        # angular distance in [0,1], following [1] (inverted), and [4]
        return torch.arccos(cos_of_angle) / torch.pi
    else:
        raise ValueError(
            f"""Cannot calculate distance between x and y. 
            Invalid distance method: '{method}'."""
        )


def batch_compute_and_store_distance_matrix(
    *,
    count_m: int,
    vector_torch_m: torch.tensor,
    all_uuid_lst_m: list[str],
    vector_torch_n: torch.tensor,
    all_uuid_lst_n: list[str],
    out_table_nm: str,
    conn: DuckDBPyConnection,
    method: Literal["angular", "raw_cosine"] = "angular",
    batch_size: int = 250,
) -> None:
    """Compute and store distance matrix to Duckdb table in batches."""
    if not isinstance(out_table_nm, str):
        raise TypeError(
            f"Parameter 'out_table_nm' must be string type.\
                Received '{type(out_table_nm)}' instead."
        )
    # create table w/ N+1 cols (mapping to UUID's of table N + uuid col)
    table_cols_metadata = {
        "uuid": "UUID",
        **dict.fromkeys(all_uuid_lst_n, "FLOAT"),
    }
    ddb_create_empty_table_from_cols(
        table_nm=out_table_nm,
        table_cols_metadata=table_cols_metadata,
        add_uuid_col=False,
        conn=conn,
    )
    # use gpu
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device:{device}")
    vector_torch_m = vector_torch_m.to(device)
    vector_torch_n = vector_torch_n.to(device)
    # compute distance matrix in batches
    for start in range(0, count_m, batch_size):
        end = min(start + batch_size, count_m)
        # slice batch on gpu
        batch_vectors = vector_torch_m[start:end]
        # compute distances on gpu -> M x N torch
        dist_batch_gpu_torch = compute_cosine_distance(
            batch_vectors, vector_torch_n, method=method
        )
        # move results to cpu for duckdb
        dist_batch_cpu = dist_batch_gpu_torch.cpu().numpy()
        dist_batch_df = pd.DataFrame(dist_batch_cpu, columns=all_uuid_lst_n)
        dist_batch_df.insert(
            0, "uuid", [uuid.UUID(u) for u in all_uuid_lst_m[start:end]]
        )
        # if intra-dataset, enforce 0 as distance from self (bc rounding errors)
        if all_uuid_lst_m == all_uuid_lst_n:
            for i, u in enumerate(all_uuid_lst_m[start:end]):
                dist_batch_df.at[i, u] = 0.0
        # append to duckdb table
        ddb_append_rows_to_table(
            table_nm=out_table_nm,
            to_append_df=dist_batch_df,
            conn=conn,
            ignore_table_uuid=False,
        )
        print(f"Inserted rows {start}–{end - 1} → {out_table_nm}")


def format_distance_params(
    *,
    table_nm: str,
    uuid_col_nm: str,
    vector_col_nm: str,
    conn: DuckDBPyConnection,
) -> tuple[DataFrame, list[str], torch.tensor]:
    """Returns parameters needed to calculate distance matrix."""
    df = conn.execute(
        f""" SELECT "{uuid_col_nm}", "{vector_col_nm}"
        FROM "{table_nm}" ORDER BY "{uuid_col_nm}" """
    ).fetchdf()
    num_rows = df.shape[0]
    all_uuid_lst = [str(u) for u in df[uuid_col_nm].tolist()]
    vector_torch = torch.tensor(
        np.array(df[vector_col_nm].tolist()), dtype=torch.float32
    )
    return num_rows, all_uuid_lst, vector_torch


def intra_compute_and_store_distance_matrix(
    *,
    vector_col_nm: str,
    uuid_col_nm: str,
    table_nm: str,
    conn: DuckDBPyConnection,
    out_table_nm: str | None = None,
    method: Literal["angular", "raw_cosine"] = "angular",
    batch_size: int = 250,
) -> None:
    """
    Compute an intra-dataset pairwise distance matrix from vectors
    in a DuckDB table.

    This function computes distances within the same dataset, i.e., every
    vector in the table is compared against every other vector from the
    same table. For a dataset of size N (ordered by uuid), the output is
    therefore a square, hollow-symmetric distance matrix stored in a
    N x (N+1) Duckdb table:

    - N Rows: one per UUID from the dataset, stored in a dedicated
        "uuid" column of UUID type.

    - N+1 Columns: one per UUID from the dataset of type FLOAT, containing
        the distances, plus the "uuid" column.

    - Diagonal: always 0.0 across the diagonal (distance of each vector
        to itself).

    - Symmetry: distance(i, j) == distance(j, i) for i,j from 1 to N.

    Distances are calculated in batches using cosine-based methods
    ('angular' or 'raw_cosine') and written to a DuckDB table.

    Args:
        vector_col_nm (str): Name of the table column storing vectors.
        uuid_col_nm (str): Name of the table column storing UUIDs.
        table_nm (str): Name of the source DuckDB table with columns
            'vector_col_nm' and 'uuid_col_nm'.
        conn (DuckDBPyConnection): Active DuckDB connection.
        out_table_nm (str | None, optional): Name of output table. If None,
            defaults to '{table_nm}_dist_mtx'. Defaults to None.
        method (Literal["angular", "raw_cosine"], optional): Distance method.
            Defaults to 'angular'.
        batch_size (int, optional): Number of vectors to process per batch.
            Defaults to 250.

    Raises:
        ValueError: If required columns are missing from the source table.

    Notes:
        Uses GPU if available, else CPU. The function processes vectors in
        batches to avoid memory issues.
    """
    # required cols must exist
    for col in [uuid_col_nm, vector_col_nm]:
        if not ddb_col_exists(table_nm=table_nm, col_nm=col, conn=conn):
            raise ValueError(
                f"Cannot calculate the intra-dataset distance matrix for table "
                f"'{table_nm}'. Column '{col}' does not exist in the table."
            )
    # set out_table_nm if undefined
    if out_table_nm is None:
        out_table_nm = f"{table_nm}_dist_mtx"
    # log compute going ahead
    print(
        f"Computing distance matrix table '{out_table_nm}' "
        f"for the vector column '{vector_col_nm}' "
        f"in table '{table_nm}'."
    )
    # get variables for computing distance matrix
    num_n, all_uuid_lst, vector_torch = format_distance_params(
        table_nm=table_nm,
        uuid_col_nm=uuid_col_nm,
        vector_col_nm=vector_col_nm,
        conn=conn,
    )
    # batch compute distance matrix
    batch_compute_and_store_distance_matrix(
        count_m=num_n,
        vector_torch_m=vector_torch,
        all_uuid_lst_m=all_uuid_lst,
        vector_torch_n=vector_torch,
        all_uuid_lst_n=all_uuid_lst,
        out_table_nm=out_table_nm,
        conn=conn,
        method=method,
        batch_size=batch_size,
    )
    print(
        f"\nIntra-distance matrix table "
        f"({num_n} x {num_n}+1) computation complete → "
        f"'{out_table_nm}'\n"
    )


def inter_compute_and_store_distance_matrix(
    *,
    vector_col_nm_m: str,
    vector_col_nm_n: str,
    uuid_col_nm_m: str,
    uuid_col_nm_n: str,
    table_nm_m: str,
    table_nm_n: str,
    conn: DuckDBPyConnection,
    out_table_nm: str | None = None,
    method: Literal["angular", "raw_cosine"] = "angular",
    batch_size: int = 250,
) -> None:
    """
    Compute an inter-dataset pairwise distance matrix from vectors
    in a DuckDB table, outputting an M x N + 1 table.
    """
    table_col_map = {
        table_nm_m: {"cols": [vector_col_nm_m, uuid_col_nm_m], "dim": "m"},
        table_nm_n: {"cols": [vector_col_nm_n, uuid_col_nm_n], "dim": "n"},
    }
    # required cols must exist
    for table_nm, table_metadata in table_col_map.items():
        for col in table_metadata["cols"]:
            if not ddb_col_exists(table_nm=table_nm, col_nm=col, conn=conn):
                raise ValueError(
                    "Cannot calculate inter-dataset distance matrix for "
                    f"table '{table_nm}'. Column '{col}' does not exist."
                )
    # set out_table_nm if undefined
    if out_table_nm is None:
        out_table_nm = f"{table_nm_m}_as_m_{table_nm_n}_as_n_dist_mtx"
    # log compute going ahead
    print(
        f"Computing distance matrix table '{out_table_nm}' "
        f"with column '{vector_col_nm_m}' from table '{table_nm_m}' as M, "
        f"and column '{vector_col_nm_n}' from table '{table_nm_n}' as N."
    )
    # get variables for computing distance matrix
    count_m, all_uuid_lst_m, vector_torch_m = format_distance_params(
        table_nm=table_nm_m,
        uuid_col_nm=uuid_col_nm_m,
        vector_col_nm=vector_col_nm_m,
        conn=conn,
    )
    count_n, all_uuid_lst_n, vector_torch_n = format_distance_params(
        table_nm=table_nm_n,
        uuid_col_nm=uuid_col_nm_n,
        vector_col_nm=vector_col_nm_n,
        conn=conn,
    )
    # batch compute distance matrix
    batch_compute_and_store_distance_matrix(
        count_m=count_m,
        vector_torch_m=vector_torch_m,
        all_uuid_lst_m=all_uuid_lst_m,
        vector_torch_n=vector_torch_n,
        all_uuid_lst_n=all_uuid_lst_n,
        out_table_nm=out_table_nm,
        conn=conn,
        method=method,
        batch_size=batch_size,
    )
    print(
        f"\nInter-distance matrix table "
        f"({count_m} x {count_n} + 1) computation complete → "
        f"{out_table_nm}\n"
    )


def compute_central_tendencies_row(
        *,
        uuid_series: pd.Series,
        distance_mtx_np: np.ndarray
) -> DataFrame:
    """
    Compute central tendency & disperson statistics for each row
    of a distance matrix.

    Parameters
    ----------
    uuid_series (pd.Series): Series of UUIDs (length M), one per
        row in the distance matrix.
    distance_mtx_np (np.ndarray): Numpy array of shape (M, N)
        containing distances. Self-distances should already be
        set to NaN when appropriate (for intra-dataset matrices).

    Returns
    -------
    DataFrame: A dataframe with the UUID plus computed metrics.
    """
    if not isinstance(distance_mtx_np, np.ndarray):
        raise TypeError(
            f"`distance_mtx_np` must be a numpy array, got {type(distance_mtx_np)}"
        )

    if distance_mtx_np.ndim != 2:
        raise ValueError(
            f"`distance_mtx_np` must be 2-dimensional, got shape {distance_mtx_np.shape}"
        )

    M = uuid_series.shape[0]
    if distance_mtx_np.shape[0] != M:
        raise ValueError(
            f"Dimension mismatch: uuid_series has length {M}, "
            f"but distance_mtx_np has {distance_mtx_np.shape[0]} rows."
        )
    # check if uuid_series and distance_mtx_np match in dimension. raise error if not.
    return pd.DataFrame(
        {
            "uuid": uuid_series,
            "min": np.nanmin(distance_mtx_np, axis=1),
            "max": np.nanmax(distance_mtx_np, axis=1),
            "mean": np.nanmean(distance_mtx_np, axis=1),
            "percentile_25": np.nanpercentile(
                distance_mtx_np, 25, axis=1),
            "percentile_50": np.nanpercentile(
                distance_mtx_np, 50, axis=1),
            "percentile_75": np.nanpercentile(
                distance_mtx_np, 75, axis=1),
            # no degrees of freedom, following methodology in [4]
            "std": np.nanstd(distance_mtx_np, axis=1, ddof=0),
            "iqr": np.nanpercentile(distance_mtx_np, 75, axis=1)
            - np.nanpercentile(distance_mtx_np, 25, axis=1),
            "cv": np.nanstd(distance_mtx_np, axis=1)
            / np.nanmean(distance_mtx_np, axis=1),
            "range": np.nanmax(distance_mtx_np, axis=1)
            - np.nanmin(distance_mtx_np, axis=1),
            "kurtosis": kurtosis(
                distance_mtx_np, axis=1, nan_policy="omit"),
            "skew": skew(distance_mtx_np, axis=1, nan_policy="omit"),
        }
    )


def compute_central_tendencies_pairwise(
        distance_mtx_np: np.ndarray
) -> DataFrame:
    """
    Compute central tendency & dispersion statistics for the
    pairwise distances in a hollow symmetric square matrix.

    Args:
        distance_mtx_np (np.ndarray): Numpy array of shape (N, N)
            containing distances. Diagonal should be NaN.
    
    Raises:
        TypeError: If input is not a numpy array.
        ValueError: If input is not square, hollow, or symmetric.
    
    Returns:
        pd.DataFrame: A single-row dataframe with computed metrics.
    """
    # check ndarray
    if not isinstance(distance_mtx_np, np.ndarray):
        raise TypeError(f"`distance_mtx_np` must be a numpy array, got {type(distance_mtx_np)}")
    # check 2D
    if distance_mtx_np.ndim != 2:
        raise ValueError(f"`distance_mtx_np` must be 2-dimensional, got shape {distance_mtx_np.shape}")
    # check symmetry
    if not np.allclose(distance_mtx_np, distance_mtx_np.T, equal_nan=True):
        raise ValueError("Distance matrix is not symmetric")
    # Diagonal must be NaN
    if not np.all(np.isnan(np.diag(distance_mtx_np))):
        raise ValueError("Distance matrix is not hollow: diagonal must be NaN")
    # Take upper triangle, excluding diagonal
    n_rows, _ = distance_mtx_np.shape
    pairwise_distances = distance_mtx_np[np.triu_indices(n_rows, k=1)]
    # Compute metrics
    df = pd.DataFrame({
        "pairwise_dist_min": [np.nanmin(pairwise_distances)],
        "pairwise_dist_max": [np.nanmax(pairwise_distances)],
        "pairwise_dist_mean": [np.nanmean(pairwise_distances)],
        "pairwise_dist_percentile_25": [np.nanpercentile(pairwise_distances, 25)],
        "pairwise_dist_percentile_50": [np.nanpercentile(pairwise_distances, 50)],
        "pairwise_dist_percentile_75": [np.nanpercentile(pairwise_distances, 75)],
        "pairwise_dist_std": [np.nanstd(pairwise_distances, ddof=0)],
        "pairwise_dist_iqr": [np.nanpercentile(pairwise_distances, 75) - np.nanpercentile(pairwise_distances, 25)],
        "pairwise_dist_cv": [np.nanstd(pairwise_distances) / np.nanmean(pairwise_distances)],
        "pairwise_dist_range": [np.nanmax(pairwise_distances) - np.nanmin(pairwise_distances)],
        "pairwise_dist_kurtosis": [kurtosis(pairwise_distances, nan_policy="omit")],
        "pairwise_dist_skew": [skew(pairwise_distances, nan_policy="omit")],
    })

    return df



def compute_and_store_central_tend_from_dist_matrix(
    *,
    uuid_m_col_nm: str,
    dist_mtx_table_nm: str,
    conn: DuckDBPyConnection,
    axis: Literal["m","n"] = "m",
    out_table_nm: str | None = None
) -> None:
    """
    Compute & store the central tendency tables for a
    distance matrix table.

    This function operates on distance matrix tables produced by
    `intra_compute_and_store_distance_matrix` or
    `inter_compute_and_store_distance_matrix`.

    The expected structure of the distance matrix table is:

        - M rows: one row per UUID from dataset M
        - N + 1 columns:
              • 1 UUID column (``uuid_m_col_nm``) identifying rows
              • N FLOAT columns, one per UUID from dataset N,
                containing pairwise distances

    Two cases are supported:

    1. Intra-dataset distance matrix (M == N):
        - Row UUIDs and column UUIDs are identical and in the same order
        - The distance matrix is square and hollow-symmetric
        - Diagonal entries (self-distances) are automatically excluded
          from all statistics

    2. Inter-dataset distance matrix (M != N):
        - Row UUIDs and column UUIDs differ
        - Statistics may be computed along either axis:
              • axis="m": statistics per row (dataset M)
              • axis="n": statistics per column (dataset N)

    For each UUID along the selected axis, metrics are
    computed across all associated distances. The resulting table 
    is written to DuckDB, with one row per UUID and one column per 
    computed statistic.

    Args:
        uuid_m_col_nm (str): Name of the UUID column identifying rows
            (dataset M) in the distance matrix table.
        dist_mtx_table_nm (str): Name of the DuckDB distance matrix
            table.
        conn (DuckDBPyConnection): Active DuckDB connection.
        axis (Literal["m","n"], optional): Axis along which to compute
            statistics for inter-dataset distance matrices.
            Ignored for intra-dataset matrices. Defaults to "m".
        out_table_nm (str | None, optional): Name of the output table.
            If None, a name is derived automatically from
            ``dist_mtx_table_nm`` and ``axis``.            

    Raises:
        ValueError: If the UUID column does not exist in the distance
            matrix table, or if an intra-dataset matrix does not have
            matching row and column UUID ordering.

    Returns:
        None
            Results are written directly to DuckDB.
    """
    # required cols must exist
    if not ddb_col_exists(
        table_nm=dist_mtx_table_nm, col_nm=uuid_m_col_nm, conn=conn
    ):
        raise ValueError(
            f"""Cannot calculate central tendencies of distance matrix
            table '{dist_mtx_table_nm}' as the uuid column '{uuid_m_col_nm}'
            does not exist in the table."""
        )
    # read table
    df = conn.execute(
        f'SELECT * FROM "{dist_mtx_table_nm}" ').fetchdf()
    # check if inter or intra dataset
    uuids_m = [str(u) for u in df[uuid_m_col_nm].tolist()]
    uuids_n = [str(col) for col in df.drop(
        columns=[uuid_m_col_nm]).columns]
    intra_dataset = False
    if uuids_m == uuids_n:
        intra_dataset = True
    elif set(uuids_m) == set(uuids_n):
        raise ValueError(
                f"""
                Invalid row/column ordering in the intra-distance
                matrix table '{dist_mtx_table_nm}'. Row and column
                UUID order must match so distance matrix
                has hollow-symmetric form.
                """
            )
    # set out_table_nm if undefined
    if out_table_nm is None:
        out_table_nm = f"{dist_mtx_table_nm}_centr_tend_row"
    if not intra_dataset:
        out_table_nm += f"_{axis}"
    # log compute going ahead
    print(
        f"Computing central tendencies table '{out_table_nm}' for\
          the distance matrix table '{dist_mtx_table_nm}'."
    )
    # get distance_mtx as np array
    distance_mtx_np = df.drop(
        uuid_m_col_nm, axis=1).to_numpy(dtype=float)
    # set correct uuid_series & np array, exclude diagonal if intra
    uuid_series = pd.Series([uuid.UUID(x) for x in uuids_m])
    if intra_dataset:
        np.fill_diagonal(distance_mtx_np, np.nan)
    elif axis == "n":
        distance_mtx_np = np.transpose(distance_mtx_np)
        uuid_series = pd.Series([uuid.UUID(x) for x in uuids_n])
    # output
    row_central_tend_df = compute_central_tendencies_row(
        uuid_series = uuid_series,
        distance_mtx_np=distance_mtx_np
    )
    ddb_create_table_from_df(
        table_nm=out_table_nm, df=row_central_tend_df, conn=conn
    )
    print(f"\nRow central tendencies table computed → {out_table_nm}\n")
    # if intra-dataset, calc pairwise (upper traingular) centr tend
    if intra_dataset:
        out_table_nm_pairwise = f"{dist_mtx_table_nm}_centr_tend_pairwise"
        pairwise_central_tend_df = compute_central_tendencies_pairwise(
            distance_mtx_np=distance_mtx_np
            )
        ddb_create_table_from_df(
            table_nm=out_table_nm_pairwise, df=pairwise_central_tend_df, conn=conn
        )
        print(f"\nPairwise central tendencies table computed → {out_table_nm_pairwise}\n")


def add_to_ddb_table_word_count_col(
    *,
    dataset_tb_nm: str,
    conn: DuckDBPyConnection,
    text_col_nm: str = "obs",
    uuid_col_nm: str = "uuid",
    ) -> None:
    """Add 'word_count' col to DuckDB table, if it doesn't already exist."""
    df_dataset = ddb_read_table_as_df(table_nm=dataset_tb_nm, conn=conn)
    if "word_count" not in df_dataset.columns:
        df_dataset["word_count"] = df_dataset["obs"].str.split().str.len()
        ddb_add_and_populate_col_from_df(
            table_nm = dataset_tb_nm,
            new_col_nm = "word_count",
            new_col_type = "INTEGER",
            merge_on_col = "uuid",
            update_df=df_dataset,
            conn = conn
        )


def get_vocab_size(df: DataFrame, col: str) -> int:
    """Get vocabulary size."""
    vect = CountVectorizer(stop_words="english")
    vect.fit(df[col])
    return len(vect.vocabulary_)


def compute_dataset_quality_metrics(
    *,
    dataset_tb_nm: str,
    text_col_nm: str,
    central_tendencies_tb_nm_row: str,
    central_tendencies_tb_nm_pairwise: str,
    conn: DuckDBPyConnection
    ) -> DataFrame:
    """Compute data quality metrics & return as df."""
    # load data
    dataset_df = ddb_read_table_as_df(table_nm=dataset_tb_nm, conn=conn)
    central_tend_row_df = ddb_read_table_as_df(
        table_nm=central_tendencies_tb_nm_row, conn=conn)
    central_tend_pairwise_df = ddb_read_table_as_df(
        table_nm=central_tendencies_tb_nm_pairwise, conn=conn)
    if central_tend_pairwise_df.shape[0] !=1:
        raise ValueError(
            f"Table '{central_tendencies_tb_nm_pairwise}' should have exactly 1 row.")
    # add word col to dataset
    wc = dataset_df["word_count"]
    # get metrics
    metrics_df = pd.DataFrame([{
        "dataset": dataset_tb_nm,
        "chamfer": central_tend_row_df["min"].mean(),
        "remote_clique": central_tend_row_df["mean"].mean(),
        "vocab_count": get_vocab_size(dataset_df, text_col_nm),
        "word_count_min": wc[wc>0].min(),
        "word_count_max": wc.max(),
        "word_count_mean": wc.mean(),
        "word_count_median": wc.median(),
        "word_count_mode": wc.mode().iloc[0] if not wc.mode().empty else np.nan,
        "word_count_std": wc.std(),
        "word_count_iqr": wc.quantile(0.75) - wc.quantile(0.25),
        "word_count_skew": wc.skew(),
        "word_count_kurtosis": wc.kurtosis(),
        }])
    # add pairwise metrics
    metrics_df = pd.concat([metrics_df, central_tend_pairwise_df], axis=1)
    # make all floats 2 decimal places
    float_cols = metrics_df.select_dtypes(include="float").columns
    metrics_df[float_cols] = metrics_df[float_cols].round(2)

    return metrics_df