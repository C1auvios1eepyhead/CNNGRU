"""
Leak-Free Blocked Chronological 5-Fold CV & Sliding-Window Preprocessing Pipeline
for "Lightweight CNN-GRU with SHAP-Based Explainability for Intrusion Detection
in Industrial IoT Networks".

Methodology:
  - Strict removal of non-behavioral identifiers and shortcut attributes
    (IP addresses, MAC addresses, transport-layer port numbers, timestamps,
    device IDs, and zero-variance columns).
  - Semantic domain feature grouping prior to horizontal 1D-CNN encoding.
  - Blocked chronological 5-fold cross-validation over non-overlapping episodes
    or flow blocks (Bergmeir & Benitez, 2012; Roberts et al., 2017; Arp et al., 2022).
  - Sliding windows (W=20 by default; ablation over W in {10, 15, 20}) are
    extracted strictly within individual block boundaries (zero cross-fold overlap).
  - Z-score standardization fitted exclusively on training-fold rows.

Supported Public IIoT Benchmarks:
  1. DataSense (8 classes, 70 features, 227,191 rows, 3,796 60s episodes)
  2. X-IIoTID (9 classes, 57 port-free features, 820,376 rows, 4,102 200-flow blocks)
  3. WUSTL-IIoT-2021 (5 classes, 39 port-free features, 1,194,464 rows, 45 phase blocks)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


# ====================================================================
# Semantic Domain Feature Orders (Port-Free & Identifier-Free)
# ====================================================================

DATASENSE_FEATURE_ORDER: List[str] = [
    # G1 Log statistics
    "log_data-ranges_avg", "log_data-ranges_max",
    "log_data-ranges_min", "log_data-ranges_std_deviation",
    "log_data-types_count", "log_interval-messages", "log_messages_count",
    # G2 Fragmentation
    "network_fragmentation-score", "network_fragmented-packets",
    # G3 Header length
    "network_header-length_avg", "network_header-length_max",
    "network_header-length_min", "network_header-length_std_deviation",
    # G4 Packet interval
    "network_interval-packets",
    # G5 IP flags
    "network_ip-flags_avg", "network_ip-flags_max",
    "network_ip-flags_min", "network_ip-flags_std_deviation",
    # G6 IP length
    "network_ip-length_avg", "network_ip-length_max",
    "network_ip-length_min", "network_ip-length_std_deviation",
    # G7 IP counts
    "network_ips_all_count", "network_ips_dst_count", "network_ips_src_count",
    # G8 MAC counts (duplicate network_macs_src_count excluded)
    "network_macs_all_count", "network_macs_dst_count",
    # G9 MSS
    "network_mss_avg", "network_mss_max",
    "network_mss_min", "network_mss_std_deviation",
    # G10 Packet size
    "network_packet-size_avg", "network_packet-size_max",
    "network_packet-size_min", "network_packet-size_std_deviation",
    # G11 Packet counts
    "network_packets_all_count", "network_packets_dst_count",
    "network_packets_src_count",
    # G12 Payload length
    "network_payload-length_avg", "network_payload-length_max",
    "network_payload-length_min", "network_payload-length_std_deviation",
    # G13 Port counts
    "network_ports_all_count", "network_ports_dst_count",
    "network_ports_src_count",
    # G14 Protocol counts
    "network_protocols_all_count", "network_protocols_dst_count",
    "network_protocols_src_count",
    # G15 TCP flag counts
    "network_tcp-flags-ack_count", "network_tcp-flags-fin_count",
    "network_tcp-flags-psh_count", "network_tcp-flags-rst_count",
    "network_tcp-flags-syn_count", "network_tcp-flags-urg_count",
    # G16 TCP flag statistics
    "network_tcp-flags_avg", "network_tcp-flags_max",
    "network_tcp-flags_min", "network_tcp-flags_std_deviation",
    # G17 Time delta
    "network_time-delta_avg", "network_time-delta_max",
    "network_time-delta_min", "network_time-delta_std_deviation",
    # G18 TTL
    "network_ttl_avg", "network_ttl_max",
    "network_ttl_min", "network_ttl_std_deviation",
    # G19 TCP window size
    "network_window-size_avg", "network_window-size_max",
    "network_window-size_min", "network_window-size_std_deviation",
]

XIIOTID_FEATURE_ORDER: List[str] = [
    # G1 Protocol & Service Context
    "Protocol", "Service", "Conn_state", "anomaly_alert",
    # G2 Flow Duration & Byte Volume
    "Duration", "Scr_bytes", "Des_bytes", "total_bytes",
    "missed_bytes", "Scr_ip_bytes", "Des_ip_bytes",
    # G3 Packet Counts & Traffic Rates
    "Scr_pkts", "Des_pkts", "total_packet", "paket_rate", "byte_rate",
    # G4 Asymmetry Ratios
    "Scr_packts_ratio", "Des_pkts_ratio", "Scr_bytes_ratio", "Des_bytes_ratio",
    # G5 TCP Connection Flags
    "is_syn_only", "Is_SYN_ACK", "is_pure_ack", "is_with_payload", "FIN or RST",
    # G6 Host CPU Telemetry
    "Avg_user_time", "Std_user_time", "Avg_nice_time", "Std_nice_time",
    "Avg_system_time", "Std_system_time", "Avg_iowait_time", "Std_iowait_time",
    "Avg_ideal_time", "Std_ideal_time",
    # G7 Host Disk I/O Telemetry
    "Avg_tps", "Std_tps", "Avg_rtps", "Std_rtps", "Avg_wtps", "Std_wtps",
    # G8 Host Memory & Process Load
    "Avg_ldavg_1", "Std_ldavg_1", "Avg_kbmemused", "Std_kbmemused",
    "Avg_num_Proc/s", "Std_num_proc/s", "Avg_num_cswch/s", "std_num_cswch/s",
    # G9 Host OS & Security Logs
    "OSSEC_alert", "OSSEC_alert_level", "Login_attempt", "Succesful_login",
    "File_activity", "Process_activity", "read_write_physical.process", "is_privileged",
]

WUSTL_FEATURE_ORDER: List[str] = [
    # G1 Protocol & ToS (Sport/Dport strictly excluded)
    "Proto", "sTos", "sDSb",
    # G2 Duration & Timing
    "Dur", "RunTime", "IdleTime", "Mean", "Sum", "Min", "Max",
    # G3 Packet & Byte Counts
    "SrcPkts", "DstPkts", "TotPkts",
    "SrcBytes", "DstBytes", "TotBytes",
    "SAppBytes", "DAppBytes", "TotAppByte",
    # G4 Load & Rate
    "SrcLoad", "DstLoad", "Load",
    "SrcRate", "DstRate", "Rate",
    # G5 Packet Loss
    "SrcLoss", "DstLoss", "Loss", "pLoss",
    # G6 Jitter & Inter-Packet Arrival
    "SrcJitter", "DstJitter", "SrcJitAct", "DstJitAct",
    "SIntPkt", "DIntPkt",
    # G7 TCP RTT & TTL
    "TcpRtt", "SynAck", "sTtl", "dTtl",
]


# ====================================================================
# Core Data Structures
# ====================================================================

@dataclass
class PreparedDataset:
    name: str
    X_raw: np.ndarray            # [N, F] float32 (unscaled, semantic-grouped)
    y_raw: np.ndarray            # [N] int64
    fold_ids: np.ndarray         # [N] int32 in {1..5}
    segment_ids: np.ndarray      # [N] int32 non-overlapping episode/block IDs
    feature_names: List[str]
    class_names: List[str]


class SlidingWindowDataset(Dataset):
    """Memory-efficient on-the-fly sliding-window PyTorch Dataset."""

    def __init__(self, X: np.ndarray, y: np.ndarray, starts: np.ndarray, window_size: int):
        self.X = X
        self.y = y
        self.starts = starts.astype(np.int64)
        self.W = int(window_size)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.starts[idx]
        e = s + self.W
        return torch.from_numpy(self.X[s:e]), torch.tensor(self.y[e - 1], dtype=torch.long)


# ====================================================================
# Dataset Loaders (Blocked Chronological 5-Fold Partitioning)
# ====================================================================

def load_datasense(raw_dir: str = "./data/DataSense", episode_len: int = 60) -> PreparedDataset:
    """
    Load DataSense (benign_samples_1sec.csv & attack_samples_1sec.csv):
      - 70 semantic-grouped behavioral features (G1-G19).
      - Retains all 227,191 chronological rows (no static conflicting-row deletion).
      - Partitions continuous streams into uniform ~60s non-overlapping episodes
        assigned across 5 stratified folds.
    """
    df_b = pd.read_csv(os.path.join(raw_dir, "benign_samples_1sec.csv"), low_memory=False)
    df_a = pd.read_csv(os.path.join(raw_dir, "attack_samples_1sec.csv"), low_memory=False)
    df = pd.concat([df_b, df_a], ignore_index=True)

    df["_ts"] = pd.to_datetime(df["timestamp_start"], errors="coerce")
    df = df.sort_values(["label2", "label3", "device_name", "label_full", "_ts"]).reset_index(drop=True)

    class_names = sorted(df["label2"].unique().tolist())
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    y_raw = df["label2"].map(cls_to_idx).to_numpy(dtype=np.int64)

    feat_names = [c for c in DATASENSE_FEATURE_ORDER if c in df.columns]
    X_raw = np.nan_to_num(df[feat_names].to_numpy(dtype=np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)

    N = len(df)
    fold_ids = np.zeros(N, dtype=np.int32)
    segment_ids = np.zeros(N, dtype=np.int32)

    stream_keys = df["device_name"].astype(str) + "||" + df["label_full"].astype(str)
    starts = np.flatnonzero((stream_keys != stream_keys.shift()).to_numpy())
    ends = np.append(starts[1:], N)

    episodes_by_l3: Dict[str, List[Tuple[int, int, str]]] = {}
    for s, e in zip(starts, ends):
        l3 = str(df["label3"].iloc[s])
        l2 = str(df["label2"].iloc[s])
        n_ep = max(1, int(round((e - s) / float(episode_len))))
        if n_ep == 1:
            episodes_by_l3.setdefault(l3, []).append((int(s), int(e), l2))
        else:
            edges = np.linspace(s, e, n_ep + 1, dtype=int)
            for k in range(n_ep):
                bs, be = int(edges[k]), int(edges[k + 1])
                if be > bs:
                    episodes_by_l3.setdefault(l3, []).append((bs, be, l2))

    seg_counter = 0
    rare_eps: List[Tuple[int, int, str]] = []
    for _, eplist in sorted(episodes_by_l3.items()):
        if len(eplist) >= 5:
            for i, (s, e, _) in enumerate(eplist):
                fold_ids[s:e] = (i % 5) + 1
                segment_ids[s:e] = seg_counter
                seg_counter += 1
        else:
            rare_eps.extend(eplist)

    if rare_eps:
        rare_eps.sort(key=lambda x: (x[2], -(x[1] - x[0])))
        for i, (s, e, _) in enumerate(rare_eps):
            fold_ids[s:e] = (i % 5) + 1
            segment_ids[s:e] = seg_counter
            seg_counter += 1

    assert (fold_ids >= 1).all() and (fold_ids <= 5).all()
    return PreparedDataset("DataSense", X_raw, y_raw, fold_ids, segment_ids, feat_names, class_names)


def load_xiiotid(csv_path: str = "./data/X_IIoTID/X-IIoTID dataset.csv", chunk_len: int = 200) -> PreparedDataset:
    """
    Load X-IIoTID (9 timestamped class2 categories, 820,376 rows, 57 port-free features):
      - Excludes 451 rows with missing Timestamp and 7 remaining crypto-ransomware rows.
      - Drops Date, Timestamp, Scr_IP, Des_IP, Scr_port, Des_port, and constant columns.
      - Partitions chronologically into non-overlapping 200-flow blocks assigned across 5 folds.
    """
    use_cols = list(XIIOTID_FEATURE_ORDER) + ["Timestamp", "class2"]
    df = pd.read_csv(csv_path, usecols=lambda c: c in use_cols, low_memory=False)
    df["_ts"] = pd.to_numeric(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["_ts"]).copy()
    df["class2"] = df["class2"].astype(str).str.strip().replace({"Lateral _movement": "Lateral_movement"})
    df = df[df["class2"] != "crypto-ransomware"].copy()
    df = df.sort_values("_ts", kind="mergesort").reset_index(drop=True)

    class_names = sorted(df["class2"].unique().tolist())
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    y_raw = df["class2"].map(cls_to_idx).to_numpy(dtype=np.int64)

    X_list, final_feats = [], []
    for c in XIIOTID_FEATURE_ORDER:
        if c not in df.columns:
            continue
        col = df[c]
        if c == "anomaly_alert":
            arr = (col.astype(str).str.upper() == "TRUE").to_numpy(dtype=np.float32)
        elif c in ("Protocol", "Service"):
            arr = col.astype(str).astype("category").cat.codes.to_numpy(dtype=np.float32)
        elif pd.api.types.is_bool_dtype(col):
            arr = col.to_numpy(dtype=np.float32)
        elif pd.api.types.is_numeric_dtype(col):
            arr = col.to_numpy(dtype=np.float32, copy=True)
        else:
            arr = pd.to_numeric(col, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if arr.std() > 1e-12:
            X_list.append(arr)
            final_feats.append(c)
    X_raw = np.column_stack(X_list).astype(np.float32)

    N = len(y_raw)
    normal_idx = cls_to_idx["Normal"]
    cls_counts = np.bincount(y_raw, minlength=len(class_names))
    fold_ids = np.zeros(N, dtype=np.int32)
    segment_ids = np.zeros(N, dtype=np.int32)

    chunks_by_key: Dict[int, List[Tuple[int, int]]] = {}
    for s in range(0, N, chunk_len):
        e = min(s + chunk_len, N)
        ys = y_raw[s:e]
        non_norm = ys[ys != normal_idx]
        key = normal_idx if len(non_norm) == 0 else int(np.unique(non_norm)[np.argmin(cls_counts[np.unique(non_norm)])])
        chunks_by_key.setdefault(key, []).append((s, e))

    seg_counter = 0
    for _, clist in sorted(chunks_by_key.items()):
        for i, (s, e) in enumerate(clist):
            fold_ids[s:e] = (i % 5) + 1
            segment_ids[s:e] = seg_counter
            seg_counter += 1

    assert (fold_ids >= 1).all() and (fold_ids <= 5).all()
    return PreparedDataset("X_IIoTID", X_raw, y_raw, fold_ids, segment_ids, final_feats, class_names)


def load_wustl_iiot(csv_path: str = "./data/WUSTL_IIoT_2021/wustl_iiot_2021.csv") -> PreparedDataset:
    """
    Load WUSTL-IIoT-2021 (5 classes, 1,194,464 rows, 39 port-free features):
      - Sorted chronologically by StartTime; official 6 leaky columns + Sport/Dport removed.
      - Each of the 9 chronological traffic phases is split into 5 non-overlapping blocks.
    """
    df = pd.read_csv(csv_path, low_memory=False)
    df["_ts"] = pd.to_datetime(df["StartTime"], errors="coerce")
    df = df.sort_values("_ts", kind="mergesort").reset_index(drop=True)

    class_names = sorted(df["Traffic"].unique().tolist())
    cls_to_idx = {c: i for i, c in enumerate(class_names)}
    y_raw = df["Traffic"].map(cls_to_idx).to_numpy(dtype=np.int64)

    if "Proto" in df.columns and not pd.api.types.is_numeric_dtype(df["Proto"]):
        df["Proto"] = df["Proto"].astype("category").cat.codes.astype(np.float32)

    feat_names = [c for c in WUSTL_FEATURE_ORDER if c in df.columns]
    X_raw = np.nan_to_num(df[feat_names].to_numpy(dtype=np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)

    N = len(df)
    attack_spans = []
    for cls in class_names:
        if cls.lower() == "normal":
            continue
        idx = np.flatnonzero(df["Traffic"].to_numpy() == cls)
        attack_spans.append((int(idx[0]), int(idx[-1]) + 1, cls))
    attack_spans.sort(key=lambda x: x[0])

    phases: List[Tuple[int, int]] = []
    cur = 0
    for s, e, _ in attack_spans:
        if s > cur:
            phases.append((cur, s))
        phases.append((s, e))
        cur = e
    if cur < N:
        phases.append((cur, N))

    fold_ids = np.zeros(N, dtype=np.int32)
    segment_ids = np.zeros(N, dtype=np.int32)
    seg_counter = 0
    for ps, pe in phases:
        edges = np.linspace(ps, pe, 6, dtype=int)
        for k in range(5):
            bs, be = int(edges[k]), int(edges[k + 1])
            if be > bs:
                fold_ids[bs:be] = k + 1
                segment_ids[bs:be] = seg_counter
                seg_counter += 1

    assert (fold_ids >= 1).all() and (fold_ids <= 5).all()
    return PreparedDataset("WUSTL_IIoT_2021", X_raw, y_raw, fold_ids, segment_ids, feat_names, class_names)


# ====================================================================
# Leak-Free Within-Block Fold Splitter & Train-Only Standardization
# ====================================================================

def build_fold_splits(
    ds: PreparedDataset,
    test_fold: int,
    window_size: int = 20,
    train_stride: int = 1,
    eval_stride: int = 1,
    val_ratio: float = 0.10,
    normal_train_stride: Optional[int] = None,
    normal_class_name: Optional[str] = None,
) -> Dict[str, object]:
    """
    Construct leak-free Train / Internal-Val / Held-Out-Test sliding windows for test_fold.
      - Sliding windows NEVER cross episode/block boundaries.
      - StandardScaler is fitted strictly on training-fold rows.
      - Test folds are always evaluated under unmodified original class distributions.
    """
    W = int(window_size)
    seg_ids = ds.segment_ids
    fold_ids = ds.fold_ids
    N = len(ds.y_raw)

    change = np.empty(N, dtype=bool)
    change[0] = True
    change[1:] = seg_ids[1:] != seg_ids[:-1]
    seg_starts = np.flatnonzero(change)
    seg_ends = np.append(seg_starts[1:], N)

    train_row_mask = np.zeros(N, dtype=bool)
    train_starts_list, val_starts_list, test_starts_list = [], [], []
    normal_idx = ds.class_names.index(normal_class_name) if (normal_class_name in ds.class_names) else None
    short_tr_count_by_cls: Dict[int, int] = {}

    for s, e in zip(seg_starts, seg_ends):
        f_id = int(fold_ids[s])
        length = int(e - s)
        if length < W:
            continue

        if f_id == test_fold:
            test_starts_list.append(np.arange(s, e - W + 1, eval_stride, dtype=np.int64))
        else:
            val_len = int(round(length * val_ratio))
            if val_len >= W and (length - val_len) >= W:
                split_pt = e - val_len
                train_row_mask[s:split_pt] = True
                tr_ws = np.arange(s, split_pt - W + 1, train_stride, dtype=np.int64)
                val_starts_list.append(np.arange(split_pt, e - W + 1, eval_stride, dtype=np.int64))
            else:
                cls_id = int(ds.y_raw[s])
                cnt = short_tr_count_by_cls.get(cls_id, 0)
                short_tr_count_by_cls[cls_id] = cnt + 1
                if cnt % 10 == 9:
                    val_starts_list.append(np.arange(s, e - W + 1, eval_stride, dtype=np.int64))
                    continue
                train_row_mask[s:e] = True
                tr_ws = np.arange(s, e - W + 1, train_stride, dtype=np.int64)

            if normal_train_stride is not None and normal_train_stride > train_stride and normal_idx is not None:
                win_labels = ds.y_raw[tr_ws + W - 1]
                is_norm = win_labels == normal_idx
                tr_ws = np.sort(np.concatenate([tr_ws[is_norm][:: (normal_train_stride // train_stride)], tr_ws[~is_norm]]))

            train_starts_list.append(tr_ws)

    scaler = StandardScaler()
    scaler.fit(ds.X_raw[train_row_mask])
    X_scaled = np.nan_to_num(scaler.transform(ds.X_raw).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    train_starts = np.concatenate(train_starts_list)
    val_starts = np.concatenate(val_starts_list)
    test_starts = np.concatenate(test_starts_list)

    return {
        "train_ds": SlidingWindowDataset(X_scaled, ds.y_raw, train_starts, W),
        "val_ds": SlidingWindowDataset(X_scaled, ds.y_raw, val_starts, W),
        "test_ds": SlidingWindowDataset(X_scaled, ds.y_raw, test_starts, W),
        "X_scaled": X_scaled,
        "scaler": scaler,
        "train_starts": train_starts,
        "val_starts": val_starts,
        "test_starts": test_starts,
        "train_labels": ds.y_raw[train_starts + W - 1],
        "val_labels": ds.y_raw[val_starts + W - 1],
        "test_labels": ds.y_raw[test_starts + W - 1],
    }
