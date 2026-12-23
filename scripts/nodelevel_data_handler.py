import csv
import json
import os
import logging
import math
import re
import sqlite3
import statistics
import time
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import db_utils
logger = logging.getLogger("[SLOWNODE ALGO]")
data_file_field_group_name = "group_name"
data_file_field_global_ranks = "global_ranks"

def read_csv_detection_data_all(file_path: str) -> Optional[Dict[str, List[float]]]:
    try:
        with open(file_path, 'r') as f:
            reader = csv.reader(f)
            data = list(reader)
    except Exception as e:
        logger.error(f"读取 CSV 文件失败：{e}")
        return None
    if len(data) <= 1:
        logger.warning(f"[SLOWNODE ALGO] empty {file_path}")
        return None
    valid_header = data[0]
    ret = defaultdict(list)
    flag_tmp = store_valid_data(ret, data[1:], valid_header)
    if not flag_tmp:
        return None
    return dict(ret)

def store_valid_data(container: Dict[str, List[float]], data: List[List[str]], header: List[str]) -> bool:
    if container is None:
        logger.error("invalid container!")
        return False
    for row in data:
        if len(row) != len(header):
            logger.warning("unexpected data array lacked something!")
            continue
        for index, data_val in enumerate(row):
            try:
                num = float(data_val)
            except ValueError as e:
                logger.warning(f"解析数据失败：{e}")
                continue
            if index >= len(header):
                logger.warning("unexpected index out of header range!")
                continue
            if header[index] not in container:
                container[header[index]] = []
            container[header[index]].append(num)
    return True

def get_cur_job_last_step_data(ranks: List[int]) -> Tuple[Dict[str, Dict[int, float]], Dict[str, Any]]:
    """读取各 rank 的 op_metric CSV，返回 (last_step_data, load_status)。

    load_status 用于区分"没有数据"和"没有异常"：
      - ranks_total：参与检测的 rank 数
      - ranks_with_data：成功读到指标的 rank
      - ranks_missing_csv：CSV 文件不存在
      - ranks_empty_csv：CSV 存在但为空 / 无可解析指标
    """
    all_data: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
    status: Dict[str, Any] = {
        "ranks_total": len(ranks),
        "ranks_with_data": [],
        "ranks_missing_csv": [],
        "ranks_empty_csv": [],
    }
    for npu_id in ranks:
        file_path = os.path.join(config.get_output_path(), "op_metric", f"global_rank_{npu_id}.csv")
        if not os.path.exists(file_path):
            status["ranks_missing_csv"].append(npu_id)
            logger.warning(f"[SLOWNODE ALGO] npu{npu_id} 的指标 CSV 不存在：{file_path}")
            continue
        data = read_csv_detection_data_all(file_path)
        if not data:
            status["ranks_empty_csv"].append(npu_id)
            logger.warning(f"[SLOWNODE ALGO] npu{npu_id} 的指标 CSV 为空或无法解析")
            continue
        contributed = False
        for key, val in data.items():
            if key == "StepIndex":
                continue
            if not val:
                continue
            all_data[key][npu_id].extend(val)
            contributed = True
        if contributed:
            status["ranks_with_data"].append(npu_id)
        else:
            status["ranks_empty_csv"].append(npu_id)
    result: Dict[str, Dict[int, float]] = {}
    for metric, rank_map in all_data.items():
        for rank, values in rank_map.items():
            n = len(values)
            if n == 0:
                continue
            if n > 1:
                value = values[n - 2]
            else:
                value = values[0]
            if metric not in result:
                result[metric] = {}
            result[metric][rank] = value
    return result, status

def get_cur_detection_info(job_path: str) -> Tuple[Dict[str, List[List[int]]], List[int]]:
    cur_job_ranks_parallel, valid_ranks = get_cur_job_all_ranks_topo(job_path)
    if not cur_job_ranks_parallel or not valid_ranks:
        return {}, []
    if not cur_job_ranks_parallel:
        return {}, []
    group_names = set()
    for rank_id, rank_groups in cur_job_ranks_parallel.items():
        if not isinstance(rank_groups, dict):
            continue
        for group_val in rank_groups.values():
            if not isinstance(group_val, dict):
                continue
            name = group_val.get("group_name")
            if name is not None:
                group_names.add(name)
    parallels: Dict[str, List[List[int]]] = {}
    for group_name in group_names:
        if not group_name:
            continue
        parallel_info = get_detection_job_parallel_info(cur_job_ranks_parallel, group_name)
        if parallel_info and len(parallel_info) > 0 and len(parallel_info[0]) > 1:
            parallels[group_name] = parallel_info
    config.set_has_named_domain(any(name for name in parallels))
    if not config.get_has_named_domain():
        if valid_ranks and config.get_host_rank_map():
            logger.info(
                f"[SLOWNODE ALGO] 无命名通信域，回退按物理节点分组检测: "
                f"valid_ranks={valid_ranks}"
            )
            node_groups = _build_node_fallback_groups(valid_ranks)
            if node_groups:
                parallels[""] = node_groups
            else:
                return {}, []
        else:
            return {}, []
    valid_ranks.sort()
    determine_cluster_data(job_path, valid_ranks)
    return parallels, valid_ranks

def determine_cluster_data(job_path: str, valid_ranks: List[int]):
    op_metric_dir = os.path.join(config.get_output_path(), "op_metric")
    group_files = []
    csv_files = []
    if os.path.exists(op_metric_dir):
        for fn in os.listdir(op_metric_dir):
            if fn.startswith("group_info_") and fn.endswith(".json"):
                group_files.append(fn)
            elif fn.startswith("global_rank_") and fn.endswith(".csv"):
                csv_files.append(fn)
    if not group_files:
        config.set_is_cluster_data(False)
        logger.info(f"[SLOWNODE ALGO] {job_path} 无 group_info 文件，判定为非集群数据")
        return
    if len(group_files) != len(csv_files):
        config.set_is_cluster_data(False)
        logger.info(
            f"[SLOWNODE ALGO] {job_path} group_info({len(group_files)}) != global_rank csv({len(csv_files)})，"
            f"判定为非集群数据"
        )
        return
    domain_ranks = set()
    for fn in group_files:
        try:
            with open(os.path.join(op_metric_dir, fn), 'r') as f:
                topo = json.load(f)
            for key, parallel in topo.items():
                if not isinstance(parallel, dict):
                    continue
                gr = parallel.get("global_ranks")
                if isinstance(gr, list):
                    for r in gr:
                        try:
                            r = int(r)
                        except (TypeError, ValueError):
                            continue
                        if r >= 0:
                            domain_ranks.add(r)
        except Exception as e:
            logger.warning(f"[SLOWNODE ALGO] 读取 {fn} 失败：{e}")
            continue
    if len(domain_ranks) != len(group_files):
        config.set_is_cluster_data(False)
        logger.info(
            f"[SLOWNODE ALGO] {job_path} 通信域拼出卡数({len(domain_ranks)}) != group_info 个数({len(group_files)})，"
            f"判定为非集群数据"
        )
        return
    config.set_is_cluster_data(True)
    logger.info(
        f"[SLOWNODE ALGO] {job_path} 判定为集群数据：group_info={len(group_files)}, csv={len(csv_files)}, "
        f"通信域卡数={len(domain_ranks)}"
    )

def _build_node_fallback_groups(valid_ranks: List[int]) -> List[List[int]]:
    node_map = config.get_host_rank_map()
    if not node_map:
        return []
    host_to_ranks: Dict[str, List[int]] = defaultdict(list)
    for rank in valid_ranks:
        host = node_map.get(str(rank), str(rank))
        host_to_ranks[host].append(int(rank))
    raw_groups = [sorted(ranks) for ranks in host_to_ranks.values()]
    groups = [g for g in raw_groups if len(g) >= 2]
    if not groups:
        return []
    logger.info(f"[SLOWNODE ALGO] 节点回退分组: {groups}")
    return groups

def get_cur_job_all_ranks_topo(job_path: str) -> Tuple[Dict[int, Any], List[int]]:
    cur_job_ranks_topo = {}
    valid_ranks = []
    op_metric_dir = os.path.join(config.get_output_path(), "op_metric")
    if not os.path.exists(op_metric_dir):
        logger.error(f"目录不存在：{op_metric_dir}")
        return {}, []
    for file_name in os.listdir(op_metric_dir):
        if not file_name.startswith("group_info_") or not file_name.endswith(".json"):
            continue
        try:
            rank_id = int(file_name[len("group_info_"):-len(".json")])
        except ValueError:
            continue
        valid_ranks.append(rank_id)
        file_path = os.path.join(op_metric_dir, file_name)
        try:
            with open(file_path, 'r') as f:
                cur_rank_topo = json.load(f)
            cur_job_ranks_topo[rank_id] = cur_rank_topo
        except Exception as e:
            logger.error(f"读取文件 {file_path} 失败：{e}")
            continue
    if not valid_ranks:
        logger.warning(f"[SLOWNODE ALGO] {job_path} no valid rank!")
        return {}, []
    return cur_job_ranks_topo, valid_ranks

def get_target_parallel_group_info(
    rank_id: int,
    rank_info: Dict[str, Any],
    groups: List[List[int]],
    parallel_info: Dict[int, Dict[int, bool]],
    target: str,
    all_names: Optional[Dict[str, bool]] = None
) -> bool:
    for key, parallel in rank_info.items():
        if not isinstance(parallel, dict):
            logger.warning(f"[SLOWNODE ALGO] Invalid rank {rank_id} parallel domain info!")
            return False
        group_name = parallel.get(data_file_field_group_name)
        if group_name is None:
            logger.warning(f"[SLOWNODE ALGO] Rank {rank_id} parallel domain without goup_name!")
            return False
        name = group_name if isinstance(group_name, str) else str(group_name)
        if target == "" and all_names is not None:
            all_names[name] = True
            continue
        if not isinstance(group_name, str) or name != target:
            continue
        parallel_npus = parallel.get(data_file_field_global_ranks)
        if not parallel_npus:
            logger.warning(f"[SLOWNODE ALGO] Rank {rank_id} parallel domain without global_ranks!")
            return False
        if not isinstance(parallel_npus, list):
            logger.warning(f"[SLOWNODE ALGO] Invalid rank {rank_id} parallel domain global_ranks: {parallel_npus}")
            return False
        add_domain_to_array(parallel_npus, groups, rank_id, parallel_info)
    return True

def add_domain_to_array(
    npu_group: List[Any],
    groups: List[List[int]],
    rank_id: int,
    parallel_info: Dict[int, Dict[int, bool]]
):
    npu_parallel = transfer_float_array_to_int(npu_group)
    if npu_parallel is None:
        return
    if not check_rank_parallel_exist(parallel_info, rank_id, npu_parallel):
        groups.append(npu_parallel)

def transfer_float_array_to_int(npu_group: List[Any]) -> Optional[List[int]]:
    if not npu_group:
        return None
    npus = []
    for num in npu_group:
        if isinstance(num, (int, float)):
            npus.append(int(num))
        else:
            logger.warning("[SLOWNODE ALGO] Transfer npu id failed!")
            return None
    return npus

def check_rank_parallel_exist(
    parallel_info: Dict[int, Dict[int, bool]],
    rank_id: int,
    npu_group: List[int]
) -> bool:
    for parallel_domain_groups in parallel_info.values():
        if rank_id in parallel_domain_groups:
            return True
    if rank_id not in parallel_info:
        parallel_info[rank_id] = {}
    for npu in npu_group:
        parallel_info[rank_id][npu] = True
    return False

def get_detection_job_parallel_info(
    cur_job_ranks_topo: Dict[int, Any],
    target: str
) -> List[List[int]]:
    if not cur_job_ranks_topo:
        logger.warning("[SLOWNODE ALGO] Invalid job rank info!")
        return []
    parallel_info: Dict[int, Dict[int, bool]] = {}
    groups = []
    for rank_id, topo_info in cur_job_ranks_topo.items():
        if not isinstance(topo_info, dict):
            logger.warning(f"[SLOWNODE ALGO] Invalid rank {rank_id} info!")
            return []
        if not get_target_parallel_group_info(
            rank_id, topo_info, groups, parallel_info, target, None
        ):
            continue
    logger.info(f"[SLOWNODE ALGO] {target} parallel info: {groups}")
    return groups
_BAND_TYPE = "HCCS"
_BAND_PRIORITY = ("HCCS", "SIO", "SDMA", "RDMA", "PCIE")
_AGG_OP_NAME = "Total Op Info"

def _cursor_has_table(cur, table: str) -> bool:
    try:
        return cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (table,),
        ).fetchone() is not None
    except Exception:
        return False

def _count_from_size_distribution(raw: str) -> int:
    """新版 cluster 的 communication_bandwidth_info 没有 count 列，
    count 在 size_distribution JSON 里，形如 {"0.002304":[5,0.09482]}，
    每个 value 的第一个元素是该消息大小的出现次数，求和即 count。"""
    try:
        data = json.loads(raw or "{}")
    except Exception:
        return 0
    total = 0
    for value in data.values():
        if isinstance(value, (list, tuple)) and value:
            try:
                total += int(value[0])
            except (TypeError, ValueError):
                pass
    return total

def _primary_band_type(con, table: str, column: str) -> str:
    """同一份数据只取一种主通道：HCCS > SIO > SDMA。

    同一个算子会同时出现在多个 band_type 下（大小/耗时相同），
    混用会重复计数；按优先级选一个主通道即可。
    """
    try:
        present = {str(r[0]) for r in con.execute(
            f"SELECT DISTINCT {column} FROM {table}") if r[0]}
    except Exception:
        return _BAND_TYPE
    for band in _BAND_PRIORITY:
        if band in present:
            return band
    return _BAND_TYPE

def detect_profiling_level(input_path: str) -> str:
    if os.path.isfile(input_path):
        return "cluster" if is_cluster_db(input_path) else "levelnone"
    profiler_dbs = []
    for root, _dirs, files in os.walk(input_path):
        for fn in files:
            if fn.startswith("ascend_pytorch_profiler_") and fn.endswith(".db"):
                profiler_dbs.append(os.path.join(root, fn))
    if not profiler_dbs:
        return "levelnone"
    for db in profiler_dbs:
        if _analysis_db_has_bandwidth(os.path.join(os.path.dirname(db), "analysis.db")):
            logger.info(f"[SLOWNODE ALGO] 检测到 level1 数据（{os.path.dirname(db)}/analysis.db 有带宽数据）")
            return "level1"
    if _db_has_kernel_tasks(profiler_dbs[0]):
        return "level0"
    return "levelnone"

def _db_has_kernel_tasks(db_path: str) -> bool:
    if not os.path.isfile(db_path):
        return False
    try:
        con = db_utils.open_readonly_db(db_path)
        cur = con.cursor()
        row = cur.execute(
            "SELECT 1 FROM TASK t JOIN STRING_IDS s ON t.taskType = s.id "
            "WHERE s.value IN ('KERNEL_AICORE','KERNEL_AIVEC','MEMCPY_ASYNC') LIMIT 1"
        ).fetchone()
        con.close()
        return row is not None
    except Exception as e:
        logger.warning(f"[SLOWNODE ALGO] 读取 {db_path} 的 TASK 失败：{e}")
        return False

def _sqlite_has_tables(db_path: str, tables: Tuple[str, ...]) -> bool:
    if not os.path.isfile(db_path):
        return False
    try:
        con = db_utils.open_readonly_db(db_path)
        cur = con.cursor()
        for t in tables:
            row = cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (t,)
            ).fetchone()
            if not row or not cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]:
                con.close()
                return False
        con.close()
        return True
    except Exception as e:
        logger.warning(f"[SLOWNODE ALGO] 读取 {db_path} 失败：{e}")
        return False

def is_cluster_db(db_path: str) -> bool:
    return (
        _sqlite_has_tables(db_path, ("CommunicationGroupMapping", "ClusterCommunicationBandwidth"))
        or _sqlite_has_tables(db_path, ("communication_bandwidth_info",))
    )

def _analysis_db_has_bandwidth(analysis_db: str) -> bool:
    if not os.path.exists(analysis_db):
        return False
    try:
        con = db_utils.open_readonly_db(analysis_db)
        cur = con.cursor()
        row = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='CommAnalyzerBandwidth'"
        ).fetchone()
        if not row:
            con.close()
            return False
        n = cur.execute("SELECT COUNT(*) FROM CommAnalyzerBandwidth").fetchone()[0]
        con.close()
        return n and n > 0
    except Exception as e:
        logger.warning(f"[SLOWNODE ALGO] 读取 {analysis_db} 失败：{e}")
        return False

def _op_type(hccl_op_name: str) -> str:
    s = (hccl_op_name or "").strip()
    if "_" in s:
        return s.split("_")[1].lower()
    return ""

def _rank_from_profiler_filename(db_file: str) -> Optional[int]:
    base = os.path.basename(db_file)
    prefix = "ascend_pytorch_profiler_"
    if not (base.startswith(prefix) and base.endswith(".db")):
        return None
    try:
        return int(base[len(prefix):-len(".db")])
    except ValueError:
        return None

def _read_bandwidth_rows(analysis_db: str):
    start = time.monotonic()
    out = []
    con = db_utils.open_readonly_db(analysis_db)
    cur = con.cursor()
    band = _primary_band_type(con, "CommAnalyzerBandwidth", "transport_type")
    row = cur.execute("SELECT MAX(step) FROM CommAnalyzerBandwidth").fetchone()
    step = row[0] if row else None
    q = (
        "SELECT hccl_op_name, count, transit_size, transit_time "
        "FROM CommAnalyzerBandwidth WHERE transport_type=? AND hccl_op_name<>? "
        "AND step=?"
    )
    for op, cnt, size, trans_time in cur.execute(q, (band, _AGG_OP_NAME, step)):
        s = float(size or 0.0)
        t = float(trans_time or 0.0)
        if s > 0 and t > 0:
            out.append((op, int(cnt or 0), s, t))
    con.close()
    logger.info(f"[SLOWNODE ALGO] level1 单 rank 带宽读取耗时 {time.monotonic() - start:.3f}s，"
                f"{len(out)} 条")
    return out

def _load_level1_comm_rows(input_path: str, parallels: Dict[str, List[List[int]]]) -> List[Tuple[str, str, int, int, float, float]]:
    rank_domains: Dict[int, set] = {}
    for domain, groups in (parallels or {}).items():
        for g in groups:
            for r in g:
                rank_domains.setdefault(int(r), set()).add(domain)
    comm: List[Tuple[str, str, int, int, float, float]] = []
    for root, _dirs, files in os.walk(input_path):
        for fn in files:
            if not (fn.startswith("ascend_pytorch_profiler_") and fn.endswith(".db")):
                continue
            rank = _rank_from_profiler_filename(os.path.join(root, fn))
            if rank is None:
                continue
            analysis_db = os.path.join(root, "analysis.db")
            if not os.path.exists(analysis_db):
                continue
            domains = rank_domains.get(rank) or {"default_group"}
            for op_name, count, size, trans_time in _read_bandwidth_rows(analysis_db):
                for domain in domains:
                    comm.append((domain, op_name, count, rank, size / trans_time, trans_time))
    logger.info(f"[SLOWNODE ALGO] level1 带宽数据：{len(comm)} 条 per-op 记录")
    return comm


_COMM_ALGO = "link_v5_level1_strict_map"


def _comm_metric_fingerprint(files, rank_set, parallels, z_scale=None) -> Dict[str, Any]:
    entries = []
    for path in sorted(set(files)):
        try:
            st = os.stat(path)
        except OSError:
            continue
        entries.append({
            "path": os.path.abspath(path),
            "mtime_ns": st.st_mtime_ns,
            "size": st.st_size,
        })
    fp = {
        "algo": _COMM_ALGO,
        "files": entries,
        "rank_set": sorted(int(r) for r in (rank_set or [])),
        "parallels": parallels or {},
    }
    if z_scale is not None:
        fp["z_scale"] = round(float(z_scale), 6)
    return fp


def load_level1_comm_metric(input_path: str,
                            parallels: Dict[str, List[List[int]]]) -> Dict[str, Any]:
    """读取或计算 level1 的通信指标（组内逐卡 + 组间逐组），并按源 analysis.db 缓存。"""
    cache_path = ""
    if config.get_output_path():
        cache_path = os.path.join(config.get_output_path(), "op_metric", "comm_metric.json")
    analysis_dbs = []
    for root, _dirs, files in os.walk(input_path):
        if any(fn.startswith("ascend_pytorch_profiler_") and fn.endswith(".db") for fn in files):
            analysis_db = os.path.join(root, "analysis.db")
            if os.path.exists(analysis_db):
                analysis_dbs.append(analysis_db)
    rank_set = sorted({int(r) for gs in (parallels or {}).values() for g in gs for r in g})
    z_scale = config.get_comm_threshold()
    fingerprint = _comm_metric_fingerprint(analysis_dbs, rank_set, parallels, z_scale)
    cached = db_utils.load_cache(cache_path, fingerprint, kind="comm_metric")
    if cached is not None:
        logger.info("[SLOWNODE ALGO] 通信指标缓存命中（level1）")
        return cached.get("metric") or {"card": {}, "group": {}, "singleton": []}
    start = time.monotonic()
    link_rows = _load_level1_link_rows(input_path, parallels)
    if link_rows is not None:
        metric = build_link_comm_metric(link_rows, parallels, z_scale)
    else:
        rows = _load_level1_comm_rows(input_path, parallels)
        metric = build_comm_metric(parallels, rows)
    logger.info(f"[SLOWNODE ALGO] level1 通信指标计算耗时 {time.monotonic() - start:.3f}s")
    db_utils.save_cache(cache_path, fingerprint, "comm_metric", _COMM_ALGO, {"metric": metric})
    return metric


def build_comm_metric(
    parallels: Dict[str, List[List[int]]],
    comm: List[Tuple[str, str, int, int, float, float]],
) -> Dict[str, Any]:
    """把 per-op 通信数据聚合成阈值无关的指标。

    返回 {"card": {domain: {rank: metric}}, "group": {domain: {group_key: metric}},
          "singleton": [...]}：
      card  —— 组内逐卡（Level-1），metric = Σ期望耗时 / Σ实际耗时；
      group —— 组间逐组（Level-2），用跨组可比 key 的组内聚合再算同样比值。
    """
    card: Dict[str, Dict[str, float]] = {}
    group: Dict[str, Dict[str, float]] = {}
    singleton: List[Dict[str, Any]] = []
    if not comm:
        return {"card": card, "group": group, "singleton": singleton}

    base_vals: Dict[Any, List[float]] = {}
    base_time_vals: Dict[Any, List[float]] = {}
    key_ranks: Dict[Any, set] = {}
    for domain, op_name, count, rank, bw, item_time in comm:
        key = (domain, op_name, count)
        base_vals.setdefault(key, []).append(bw)
        base_time_vals.setdefault(key, []).append(item_time)
        key_ranks.setdefault(key, set()).add(rank)
    base = {k: statistics.median(v) for k, v in base_vals.items() if v}
    base_time = {k: statistics.median(v) for k, v in base_time_vals.items() if v}
    singleton = [
        {"domain": k[0], "op_name": k[1], "count": k[2],
         "rank": sorted(key_ranks[k])[0]}
        for k in base_vals if len(base_vals[k]) == 1
    ]
    if singleton:
        logger.info(
            f"[SLOWNODE ALGO] 单样本算子 key：{len(singleton)} 个"
            f"（中位数=自身，比值=1，不参与异常判定）")
    acc: Dict[Any, List[float]] = {}
    for domain, op_name, count, rank, bw, item_time in comm:
        key = (domain, op_name, count)
        b = base.get(key)
        w = base_time.get(key, 0.0)
        if not b or b <= 0 or w <= 0:
            continue
        wr, wsum = acc.get((domain, rank), [0.0, 0.0])
        acc[(domain, rank)] = [wr + w / (bw / b), wsum + w]
    metric = {k: wsum / wr for k, (wr, wsum) in acc.items() if wr > 0}
    for (domain, rank), value in metric.items():
        card.setdefault(domain, {})[str(int(rank))] = value
    if not metric:
        return {"card": card, "group": group, "singleton": singleton}

    # Level-2：跨组可比 key（算子类型、包大小、count）+ 域内全体 rank 中位数
    l2_by_rank: Dict[Any, Dict[Any, List[float]]] = {}
    for domain, op_name, count, rank, bw, item_time in comm:
        if item_time <= 0 or count <= 0:
            continue
        op_type = _comm_op_type_name(op_name)
        package_size = round(bw * item_time / count, 6)
        key = (op_type, package_size, int(count))
        x = l2_by_rank.setdefault((domain, int(rank)), {}).setdefault(key, [0.0, 0.0])
        x[0] += bw * item_time
        x[1] += item_time
    l2_key_vals: Dict[Any, List[Tuple[float, float]]] = {}
    for (domain, _rank), keys in l2_by_rank.items():
        for key, (size, item_time) in keys.items():
            if item_time > 0:
                l2_key_vals.setdefault((domain,) + key, []).append((size / item_time, item_time))
    l2_base = {k: statistics.median([bw for bw, _t in v])
               for k, v in l2_key_vals.items() if v}
    l2_weight = {k: statistics.median([t for _bw, t in v])
                 for k, v in l2_key_vals.items() if v}
    for domain, groups in (parallels or {}).items():
        if domain in ("pp", "embd"):
            continue
        if len(groups) < 2:
            continue
        for gp in groups:
            ranks = [int(r) for r in gp if (domain, int(r)) in metric]
            if not ranks:
                continue
            g_agg: Dict[Any, List[float]] = {}
            for r in ranks:
                for key, (size, item_time) in l2_by_rank.get((domain, r), {}).items():
                    x = g_agg.setdefault(key, [0.0, 0.0])
                    x[0] += size
                    x[1] += item_time
            g_wr = 0.0
            g_wsum = 0.0
            for key, (size, item_time) in g_agg.items():
                b = l2_base.get((domain,) + key)
                w = l2_weight.get((domain,) + key, 0.0)
                if not b or b <= 0 or item_time <= 0 or w <= 0:
                    continue
                ratio = (size / item_time) / b
                g_wr += w / ratio
                g_wsum += w
            if g_wr <= 0 or g_wsum <= 0:
                continue
            group.setdefault(domain, {})[_comm_group_key(gp)] = g_wsum / g_wr
    return {"card": card, "group": group, "singleton": singleton}


def _comm_group_key(group) -> str:
    return ",".join(str(int(r)) for r in sorted(group))


def _comm_op_type_name(op_name: str) -> str:
    """与 nodelevel._op_type_name 保持一致：取 hccl_op_name 的第二段并小写。"""
    s = (op_name or "").strip()
    return s.split("_")[1].lower() if "_" in s else ""

def cluster_group_map(cur, db_path: Optional[str] = None):
    """CommunicationGroupMapping -> (group_name->pg_name, pg_name->[ranks])。

    兼容两种 cluster 格式：
    - 旧版：CommunicationGroupMapping + ClusterCommunicationBandwidth；
    - 新版：communication_group.json + communication_bandwidth_info。
      新版没有命名并行域（pg_name），统一映射到 default_group，只做 Level-1。

    检测层与结论层共用这一份实现，保证域名（pg_name）、过滤规则、rank 解析一致。
    `default_group` 是兜底组：有命名域时忽略（避免与命名域重叠重复计数）；
    完全没有命名域时退化为唯一检测组，只做 Level-1 组内逐卡，Level-2 因组数不足自动跳过。
    """
    g2pg = {}
    parallels = {}

    if _cursor_has_table(cur, "CommunicationGroupMapping"):
        fallback_g2pg = {}
        fallback_parallels = {}
        cur.execute(
            "SELECT group_name, pg_name, rank_set FROM CommunicationGroupMapping "
            "WHERE type='collective' AND pg_name IS NOT NULL AND pg_name != ''"
        )
        for gname, pg, rank_set in cur.fetchall():
            ranks = sorted(int(x) for x in re.findall(r"\d+", rank_set or ""))
            if pg == "default_group":
                fallback_g2pg[gname] = pg
                if len(ranks) >= 2:
                    fallback_parallels.setdefault(pg, []).append(ranks)
                continue
            if pg in ("pp", "embd", "intra_dist_opt_instance"):
                continue
            g2pg[gname] = pg
            if len(ranks) >= 2:
                parallels.setdefault(pg, []).append(ranks)
        if not parallels and fallback_parallels:
            g2pg.update(fallback_g2pg)
            parallels.update(fallback_parallels)
        return g2pg, parallels

    # 新版 cluster 格式：communication_group.json 优先，缺失时回退 group_id / communication_matrix
    json_path = ""
    if db_path:
        json_path = os.path.join(
            os.path.dirname(os.path.abspath(db_path)), "communication_group.json")
    if json_path and os.path.exists(json_path):
        try:
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
            for item in data.get("comm_group_parallel_info") or []:
                if item.get("type") != "collective":
                    continue
                gname = str(item.get("group_name") or "")
                ranks = sorted(int(r) for r in item.get("rank_set") or [])
                if not gname or len(ranks) < 2:
                    continue
                g2pg[gname] = "default_group"
                parallels.setdefault("default_group", []).append(ranks)
        except Exception as e:
            logger.warning(f"[SLOWNODE ALGO] 读取 {json_path} 失败：{e}")

    if not parallels:
        try:
            for gid, rank_set in cur.execute("SELECT id, group_id FROM group_id"):
                ranks = sorted(int(x) for x in re.findall(r"\d+", rank_set or ""))
                if len(ranks) < 2:
                    continue
                g2pg[str(gid)] = "default_group"
                parallels.setdefault("default_group", []).append(ranks)
        except Exception:
            pass
        try:
            for gid, gname in cur.execute(
                "SELECT DISTINCT group_id, group_name FROM communication_matrix "
                "WHERE group_name IS NOT NULL AND group_name != ''"
            ):
                g2pg[str(gname)] = "default_group"
        except Exception:
            pass

    if parallels:
        logger.info(
            "[SLOWNODE ALGO] 检测到新版 cluster 格式（communication_bandwidth_info），"
            "无命名并行域，使用 default_group 做组内逐卡检测")
    return g2pg, parallels

def load_cluster_parallels(db_path: str):
    """只读 CommunicationGroupMapping，返回 {并行域: [组 rank 列表]}。"""
    con = db_utils.open_readonly_db(db_path)
    try:
        _g2pg, parallels = cluster_group_map(con.cursor(), db_path)
        return parallels
    finally:
        con.close()

_CLUSTER_STEP_METRICS = ("computing", "communication", "free", "stage", "preparing")

def _parse_step_value(raw) -> Optional[int]:
    if raw is None:
        return None
    nums = re.findall(r"\d+", str(raw))
    if not nums:
        return None
    try:
        return int(nums[-1])
    except ValueError:
        return None

def load_cluster_step_data(db_path: str) -> Dict[str, Any]:
    """读取 cluster_analysis.db 的 ClusterStepTraceTime（type='rank'）。

    cluster 单文件没有 level0/level1 的逐算子明细，但 step trace 里保留了
    每个 rank 每个 step 的 computing / communication / free / stage / preparing。
    这里把逐 step 明细原样带出，供检测层做：
    - 计算异常：同组内 rank 的 computing 相对中位数；
    - Host（CPU）异常：按物理节点汇总 free（NPU 空闲等待）时间。
    """
    out: Dict[str, Any] = {
        "rows": [], "rank_host": {}, "host_ranks": {}, "steps": [],
    }
    if not os.path.isfile(db_path):
        return out
    con = db_utils.open_readonly_db(db_path)
    try:
        cur = con.cursor()
        if not _cursor_has_table(cur, "ClusterStepTraceTime"):
            return out
        cols = [r[1] for r in cur.execute("PRAGMA table_info(ClusterStepTraceTime)")]
        rank_col = "index" if "index" in cols else ("rank_id" if "rank_id" in cols else None)
        if rank_col is None:
            return out
        metric_cols = [m for m in _CLUSTER_STEP_METRICS if m in cols]
        if not metric_cols:
            return out
        select = ", ".join(
            ["step", '"%s"' % rank_col] + ['"%s"' % m for m in metric_cols])
        q = f"SELECT {select} FROM ClusterStepTraceTime WHERE type='rank'"
        steps = set()
        for row in cur.execute(q):
            step = _parse_step_value(row[0])
            if step is None:
                continue
            try:
                rank = int(row[1])
            except (TypeError, ValueError):
                continue
            metrics: Dict[str, float] = {}
            for name, raw in zip(metric_cols, row[2:]):
                try:
                    val = float(raw)
                except (TypeError, ValueError):
                    continue
                if val == -99999:
                    continue
                metrics[name] = val
            if not metrics:
                continue
            out["rows"].append((step, rank, metrics))
            steps.add(step)
        out["steps"] = sorted(steps)

        config.reset_host_rank_map()
        config.reset_rank_device_map()
        host_name: Dict[str, str] = {}
        try:
            for uid, name in cur.execute("SELECT hostUid, hostName FROM HostInfo"):
                if uid is None:
                    continue
                host_name[str(uid)] = str(name) if name else str(uid)
        except Exception:
            pass
        try:
            for rank, dev, uid in cur.execute(
                    "SELECT rankId, deviceId, hostUid FROM RankDeviceMap"):
                try:
                    rank = int(rank)
                except (TypeError, ValueError):
                    continue
                uid = str(uid)
                label = host_name.get(uid, uid)
                out["rank_host"][rank] = label
                out["host_ranks"].setdefault(label, []).append(rank)
                config.set_rank_device_map(rank, label, dev)
                config.set_host_rank_map(rank, label)
        except Exception as e:
            logger.warning(f"[SLOWNODE ALGO] 读取 cluster RankDeviceMap 失败：{e}")
        for label in list(out["host_ranks"]):
            out["host_ranks"][label] = sorted(out["host_ranks"][label])
    except Exception as e:
        logger.warning(f"[SLOWNODE ALGO] 读取 cluster step trace 失败：{e}")
    finally:
        con.close()
    logger.info(
        f"[SLOWNODE ALGO] cluster step trace 数据：{len(out['rows'])} 条，"
        f"{len(out['steps'])} 个 step，{len(out['host_ranks'])} 个 host")
    return out

def _load_cluster_comm_rows(db_path: str,
                            parallels: Dict[str, List[List[int]]]):
    """读取 cluster db 的 per-op 通信记录（不做聚合，供 metric 计算/兼容旧调用）。"""
    start = time.monotonic()
    con = db_utils.open_readonly_db(db_path)
    cur = con.cursor()
    g2pg, _parallels = cluster_group_map(cur, db_path)
    comm: List[Tuple[str, str, int, int, float, float]] = []

    if _cursor_has_table(cur, "ClusterCommunicationBandwidth"):
        band = _primary_band_type(con, "ClusterCommunicationBandwidth", "band_type")
        q = (
            "SELECT group_name, rank_id, hccl_op_name, count, transit_size, transit_time "
            "FROM ClusterCommunicationBandwidth WHERE band_type=? AND hccl_op_name<>?"
        )
        for gname, rank, op, cnt, size, trans_time in cur.execute(q, (band, _AGG_OP_NAME)):
            pg = g2pg.get(gname)
            if not pg:
                continue
            s = float(size or 0.0)
            t = float(trans_time or 0.0)
            if s <= 0 or t <= 0:
                continue
            comm.append((pg, op, int(cnt or 0), int(rank), s / t, t))
    elif _cursor_has_table(cur, "communication_bandwidth_info"):
        band = _primary_band_type(con, "communication_bandwidth_info", "transport_type")
        q = (
            "SELECT iteration_id, rank_id, op_name, op_suffix, transport_type, "
            "transit_size, transit_time, size_distribution "
            "FROM communication_bandwidth_info WHERE transport_type=? AND op_name<>?"
        )
        for _it, rank, op, suffix, _typ, size, trans_time, dist in cur.execute(
                q, (band, _AGG_OP_NAME)):
            pg = g2pg.get(suffix)
            if not pg:
                continue
            s = float(size or 0.0)
            t = float(trans_time or 0.0)
            if s <= 0 or t <= 0:
                continue
            count = _count_from_size_distribution(dist)
            comm.append((pg, op, int(count), int(rank), s / t, t))
    else:
        logger.warning("[SLOWNODE ALGO] 未找到 cluster 带宽表")

    con.close()
    logger.info(f"[SLOWNODE ALGO] cluster 带宽读取耗时 {time.monotonic() - start:.3f}s，"
                f"{len(comm)} 条")
    return comm


def load_cluster_comm_metric(db_path: str,
                             parallels: Dict[str, List[List[int]]]) -> Dict[str, Any]:
    """读取或计算 cluster 的通信指标（组内逐卡 + 组间逐组），并按 cluster db 缓存。"""
    cache_path = ""
    if config.get_output_path():
        cache_path = os.path.join(config.get_output_path(), "comm_metric.json")
    rank_set = sorted({int(r) for gs in (parallels or {}).values() for g in gs for r in g})
    z_scale = config.get_comm_threshold()
    fingerprint = _comm_metric_fingerprint([db_path], rank_set, parallels, z_scale)
    cached = db_utils.load_cache(cache_path, fingerprint, kind="comm_metric")
    if cached is not None:
        logger.info("[SLOWNODE ALGO] 通信指标缓存命中（cluster）")
        return cached.get("metric") or {"card": {}, "group": {}, "singleton": []}
    start = time.monotonic()
    link_rows = _load_cluster_link_rows(db_path, parallels)
    if link_rows is not None:
        metric = build_link_comm_metric(link_rows, parallels, z_scale)
    else:
        rows = _load_cluster_comm_rows(db_path, parallels)
        metric = build_comm_metric(parallels, rows)
    logger.info(f"[SLOWNODE ALGO] cluster 通信指标计算耗时 {time.monotonic() - start:.3f}s")
    if metric.get("card"):
        # 没有任何通信数据时不落缓存，避免上层判定"无法检测"时创建空的 detection_output/
        db_utils.save_cache(cache_path, fingerprint, "comm_metric", _COMM_ALGO,
                            {"metric": metric})
    return metric


def load_cluster_comm(db_path: str):
    """兼容旧调用：返回 (parallels, per-op rows)。"""
    parallels = load_cluster_parallels(db_path)
    return parallels, _load_cluster_comm_rows(db_path, parallels)


# ---------------- 链路级检测（level1 / cluster 的 Matrix 表） ----------------

def _link_is_intra(src: int, dst: int) -> bool:
    rm = config.get_rank_device_map() or {}
    hs = (rm.get(str(src)) or {}).get("host_name")
    hd = (rm.get(str(dst)) or {}).get("host_name")
    if hs and hd:
        return hs == hd
    return (int(src) // 16) == (int(dst) // 16)


def _link_fine_key(r: Dict[str, Any]):
    """细桶：(op_type, transport, log2(size), src, dst, src-dst)，不分 domain。"""
    try:
        lg = int(round(math.log2(max(float(r.get("size") or 0.0), 1e-9) * 1024 * 1024)))
    except (TypeError, ValueError):
        lg = 0
    src = int(r.get("src") or 0)
    dst = int(r.get("dst") or 0)
    return (str(r.get("op") or ""), str(r.get("transport") or ""), lg,
            src, dst, src - dst)


def _link_coarse_key(r: Dict[str, Any]):
    """粗桶（细桶样本太少时退化）：(op_type, transport, log2(size), is_intra)，不分 domain。"""
    try:
        lg = int(round(math.log2(max(float(r.get("size") or 0.0), 1e-9) * 1024 * 1024)))
    except (TypeError, ValueError):
        lg = 0
    return (str(r.get("op") or ""), str(r.get("transport") or ""), lg,
            bool(_link_is_intra(int(r.get("src") or 0), int(r.get("dst") or 0))))


def _analysis_db_has_matrix(analysis_db: str) -> bool:
    if not os.path.exists(analysis_db):
        return False
    try:
        con = db_utils.open_readonly_db(analysis_db)
        cur = con.cursor()
        row = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='CommAnalyzerMatrix'"
        ).fetchone()
        if not row:
            con.close()
            return False
        n = cur.execute("SELECT COUNT(*) FROM CommAnalyzerMatrix").fetchone()[0]
        con.close()
        return n and n > 0
    except Exception as e:
        logger.warning(f"[SLOWNODE ALGO] 读取 {analysis_db} 失败：{e}")
        return False


def has_cluster_link_matrix(db_path: str) -> bool:
    return _sqlite_has_tables(db_path, ("ClusterCommunicationMatrix",))


def has_level1_link_matrix(input_path: str, db_files: Optional[List[str]] = None) -> bool:
    if db_files:
        for db in db_files:
            analysis_db = os.path.join(os.path.dirname(os.path.abspath(db)), "analysis.db")
            if _analysis_db_has_matrix(analysis_db):
                return True
        return False
    for root, _dirs, files in os.walk(input_path):
        if any(fn.startswith("ascend_pytorch_profiler_") and fn.endswith(".db") for fn in files):
            analysis_db = os.path.join(root, "analysis.db")
            if _analysis_db_has_matrix(analysis_db):
                return True
    return False


def _load_cluster_link_rows(db_path: str,
                            parallels: Dict[str, List[List[int]]]) -> Optional[List[Dict[str, Any]]]:
    """读 cluster db 的 ClusterCommunicationMatrix -> 链路级记录（无表返回 None 走旧口径回退）。"""
    start = time.monotonic()
    con = db_utils.open_readonly_db(db_path)
    cur = con.cursor()
    if not _cursor_has_table(cur, "ClusterCommunicationMatrix"):
        con.close()
        return None
    g2pg, _parallels = cluster_group_map(cur, db_path)
    rows: List[Dict[str, Any]] = []
    try:
        q = (
            "SELECT step, hccl_op_name, group_name, src_rank, dst_rank, transport_type, "
            "transit_size, bandwidth FROM ClusterCommunicationMatrix "
            "WHERE hccl_op_name LIKE '%-total' AND transport_type <> 'LOCAL'"
        )
        for step, op, gname, src, dst, tt, sz, bw in cur.execute(q):
            try:
                src_i, dst_i = int(float(src)), int(float(dst))
            except (TypeError, ValueError):
                continue
            sz_f = float(sz or 0.0)
            bw_f = float(bw or 0.0)
            if sz_f < config.LINK_MIN_SIZE_MB or bw_f <= 0:
                continue
            op_type = str(op or "").split("-total")[0].strip().lower()
            if not op_type:
                continue
            domain = g2pg.get(gname) or "default_group"
            rows.append({
                "domain": domain, "op": op_type, "transport": str(tt or ""),
                "step": str(step or ""), "src": src_i, "dst": dst_i,
                "size": sz_f, "bw": bw_f,
            })
    except Exception as e:
        logger.warning(f"[SLOWNODE ALGO] 读取 ClusterCommunicationMatrix 失败：{e}")
        rows = []
    con.close()
    logger.info(f"[SLOWNODE ALGO] cluster 链路级记录：{len(rows)} 条，"
                f"耗时 {time.monotonic() - start:.3f}s")
    return rows


def _double_hash(data: str) -> int:
    """与 msprof-analyze double_hash 一致：group_name -> analysis.db 的 group_name hash。"""
    uint32_max = 0xFFFFFFFF
    h0, h1 = 0, 0
    for ch in str(data or ""):
        h0 = (h0 * 29 + ord(ch)) & uint32_max
        h1 = (h1 * 131 + ord(ch)) & uint32_max
    return (h0 << 32) | h1


def _read_level1_group_meta_from_group_info(input_path: str) -> Dict[str, Any]:
    """没有 profiler_metadata.json 时，用 op_metric/group_info_*.json 兜底：
    它同样有 group_name_* -> {group_name, global_ranks}，与 analysis.db 的
    group_name（double_hash(group_name_*)）对应。"""
    for d in (os.path.join(input_path, "op_metric"), input_path):
        if not os.path.isdir(d):
            continue
        try:
            names = [fn for fn in os.listdir(d)
                     if fn.startswith("group_info_") and fn.endswith(".json")]
        except OSError:
            continue
        out: Dict[str, Any] = {}
        for fn in sorted(names):
            try:
                with open(os.path.join(d, fn), encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, ValueError):
                continue
            for gkey, gi in (data or {}).items():
                if not isinstance(gi, dict):
                    continue
                gr = gi.get("global_ranks")
                if not isinstance(gr, list) or not gr:
                    continue
                try:
                    grs = sorted(int(x) for x in gr)
                except (TypeError, ValueError):
                    continue
                out[str(_double_hash(gkey))] = (str(gi.get("group_name") or ""), grs)
        if out:
            return out
    return {}


def _read_level1_group_meta(root: str) -> Dict[str, Any]:
    """读 master 的 profiler_metadata.json -> {group_hash: (domain, sorted global_ranks)}。

    profiler_metadata.json 的 parallel_group_info 里每个 group_name_* 带 global_ranks，
    与 analysis.db 的 group_name（double_hash(group_name)）一一对应，多节点也适用。
    """
    path = os.path.join(root, "profiler_metadata.json")
    if not os.path.exists(path):
        path = os.path.join(os.path.dirname(os.path.abspath(root)), "profiler_metadata.json")
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    out: Dict[str, Any] = {}
    for gkey, gi in (data.get("parallel_group_info") or {}).items():
        if not isinstance(gi, dict):
            continue
        gr = gi.get("global_ranks")
        if not isinstance(gr, list) or not gr:
            continue
        try:
            grs = sorted(int(x) for x in gr)
        except (TypeError, ValueError):
            continue
        out[str(_double_hash(gkey))] = (str(gi.get("group_name") or ""), grs)
    return out


def _load_level1_link_rows(input_path: str,
                           parallels: Dict[str, List[List[int]]]) -> Optional[List[Dict[str, Any]]]:
    """读每个 master 的 analysis.db 的 CommAnalyzerMatrix -> 链路级记录（无表返回 None 走旧口径回退）。"""
    start = time.monotonic()
    rows: List[Dict[str, Any]] = []
    seen = set()
    found_matrix = False
    for root, _dirs, files in os.walk(input_path):
        prof_dbs = [fn for fn in files
                    if fn.startswith("ascend_pytorch_profiler_") and fn.endswith(".db")]
        if not prof_dbs:
            continue
        analysis_db = os.path.join(root, "analysis.db")
        if not os.path.exists(analysis_db):
            continue
        try:
            con = db_utils.open_readonly_db(analysis_db)
            cur = con.cursor()
            if not _cursor_has_table(cur, "CommAnalyzerMatrix"):
                con.close()
                continue
            found_matrix = True
            meta = _read_level1_group_meta(root)
            if not meta:
                meta = _read_level1_group_meta_from_group_info(input_path)
            if not meta:
                logger.warning(
                    "[SLOWNODE ALGO] level1 链路级：无并行组元数据"
                    "（profiler_metadata.json / group_info_*.json 均缺失），回退两级带宽检测")
                con.close()
                return None
            q = (
                "SELECT step, hccl_op_name, src_rank, dst_rank, transport_type, "
                "transit_size, bandwidth, group_name FROM CommAnalyzerMatrix "
                "WHERE hccl_op_name LIKE '%-total' AND transport_type <> 'LOCAL'"
            )
            raw = cur.execute(q).fetchall()
            by_group: Dict[Any, List[Any]] = defaultdict(list)
            for r in raw:
                by_group[r[7]].append(r)
            for _gname, rs in by_group.items():
                # level1 CommAnalyzerMatrix 的 src/dst 是组内局部 rank（0..k-1），
                # 需映射回全局 rank：优先用本 master 的 profiler_metadata.json
                # （parallel_group_info 的 global_ranks，与 group_name 的 double_hash 对应，多节点同样适用）
                try:
                    k = max(max(int(float(x[2])), int(float(x[3]))) for x in rs) + 1
                except (TypeError, ValueError):
                    continue
                # level1 CommAnalyzerMatrix 的 src/dst 是组内局部 rank（0..k-1），必须映射回全局 rank：
                # ① master 的 profiler_metadata.json（parallel_group_info.global_ranks）
                # ② op_metric/group_info_*.json（同样有 group_name_* -> global_ranks）
                # 都拿不到 / 与 group hash 对不上 / 大小对不上 → 返回 None，回退两级带宽检测（rank + 组级别）
                info = meta.get(str(_gname))
                if not info or len(info[1]) != k:
                    logger.warning(
                        f"[SLOWNODE ALGO] level1 链路级：group {_gname}（局部 rank 数 {k}）"
                        f"无法映射到全局 rank，回退两级带宽检测")
                    con.close()
                    return None
                domain, gl = info
                l2g = {i: gl[i] for i in range(k)}
                for step, op, src, dst, tt, sz, bw, _g in rs:
                    try:
                        src_i, dst_i = int(float(src)), int(float(dst))
                    except (TypeError, ValueError):
                        continue
                    sz_f = float(sz or 0.0)
                    bw_f = float(bw or 0.0)
                    if sz_f < config.LINK_MIN_SIZE_MB or bw_f <= 0:
                        continue
                    op_type = str(op or "").split("-total")[0].strip().lower()
                    if not op_type:
                        continue
                    a = l2g.get(src_i, src_i)
                    b = l2g.get(dst_i, dst_i)
                    key = (op_type, str(tt or ""), str(step or ""), a, b,
                           round(sz_f, 6), round(bw_f, 4))
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append({
                        "domain": domain, "op": op_type, "transport": str(tt or ""),
                        "step": str(step or ""), "src": a, "dst": b,
                        "size": sz_f, "bw": bw_f,
                    })
            con.close()
        except Exception as e:
            logger.warning(f"[SLOWNODE ALGO] 读取 {analysis_db} 的 CommAnalyzerMatrix 失败：{e}")
            continue
    if not found_matrix:
        return None
    logger.info(f"[SLOWNODE ALGO] level1 链路级记录：{len(rows)} 条，"
                f"耗时 {time.monotonic() - start:.3f}s")
    return rows


def build_link_comm_metric(rows: Optional[List[Dict[str, Any]]],
                           parallels: Optional[Dict[str, List[List[int]]]] = None,
                           z_scale: Optional[float] = None) -> Dict[str, Any]:
    """链路级检测：按桶 (domain, op_type, transport, log2(size), is_intra) 算 median/MAD，
    每条记录 z = 0.6745*(bw-median)/MAD，z < -thr(n) 判异常（thr 按 n 查表）。

    返回 {"mode": "link", "has_data": bool, "links": [...], "card": {...}, "group": {...},
          "singleton": [], "record_count": int, "bucket_count": int}
      links —— 异常链路（按最差 z 升序），degradation = 桶中位 / 最差带宽 = 1/(1+偏离)
      card  —— 异常链路 src rank 的劣化指数（慢通信卡）
      group —— 异常链路所在并行组的最大劣化指数（慢通信域）
    """
    scale = float(z_scale) if z_scale and float(z_scale) > 0 else 1.0
    metric: Dict[str, Any] = {
        "mode": "link", "has_data": bool(rows), "links": [],
        "card": {}, "group": {}, "singleton": [],
        "record_count": len(rows or []), "bucket_count": 0,
        "z_scale": scale,
    }
    if not rows:
        return metric
    # 先按细桶 (op_type, transport, log2(size), src, dst, src-dst) 分；
    # 桶内样本不足 LINK_FINE_MIN_N 时退化到粗桶 (op_type, transport, log2(size), is_intra)
    fine: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        fine[_link_fine_key(r)].append(r)
    buckets: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for fk, v in fine.items():
        if len(v) >= config.LINK_FINE_MIN_N:
            buckets[fk].extend(v)
        else:
            for r in v:
                buckets[_link_coarse_key(r)].append(r)
    metric["bucket_count"] = len(buckets)
    abnormal = []
    for key, v in buckets.items():
        n = len(v)
        bws = [float(x.get("bw") or 0.0) for x in v]
        med = statistics.median(bws)
        if med <= 0:
            continue
        mad = statistics.median([abs(x - med) for x in bws])
        mad_eff = max(mad, config.LINK_MAD_FLOOR_RATIO * med)
        thr = config.link_z_threshold(n) * scale
        for x in v:
            z = 0.6745 * (float(x.get("bw") or 0.0) - med) / mad_eff
            if z < -thr:
                abnormal.append((z, x, med, mad_eff, n, thr))
    if not abnormal:
        return metric
    key_steps = defaultdict(set)
    for r in rows:
        key_steps[(r.get("domain"), r.get("src"), r.get("dst"),
                   r.get("transport"), r.get("op"))].add(r.get("step"))
    lk = defaultdict(list)
    for z, x, med, mad_eff, n, thr in abnormal:
        lk_key = (x.get("domain"), x.get("src"), x.get("dst"),
                  x.get("transport"), x.get("op"))
        lk[lk_key].append((z, x, med, mad_eff, n, thr))
    links = []
    for lk_key, v in lk.items():
        z, x, med, mad_eff, n, thr = min(v, key=lambda t: t[0])
        steps = sorted({t[1].get("step") for t in v})
        total = len(key_steps.get(lk_key) or ())
        bw = float(x.get("bw") or 0.0)
        links.append({
            "domain": x.get("domain"), "src": int(x.get("src")),
            "dst": int(x.get("dst")), "transport": x.get("transport"),
            "op": x.get("op"),
            "steps": len(steps), "total_steps": total,
            "worst_bw": round(bw, 4),
            "worst_z": round(z, 2),
            "deviation": round((bw - med) / med, 4) if med > 0 else 0.0,
            "bucket_median": round(med, 4),
            "mad_pct": round(mad_eff / med * 100, 2) if med > 0 else 0.0,
            "n": n, "z_threshold": thr,
            "degradation": round(med / bw, 3) if bw > 0 else 0.0,
        })
    links.sort(key=lambda d: d["worst_z"])
    metric["links"] = links
    card = {}
    for lk_item in links:
        dom = lk_item["domain"]
        src = str(lk_item["src"])
        deg = lk_item["degradation"]
        cur = card.setdefault(dom, {})
        if src not in cur or deg > cur[src]:
            cur[src] = deg
    metric["card"] = card
    group = {}
    for lk_item in links:
        dom = lk_item["domain"]
        for g in (parallels or {}).get(dom) or []:
            gl = [int(x) for x in g]
            if lk_item["src"] in gl:
                gkey = _comm_group_key(gl)
                cur = group.setdefault(dom, {})
                if gkey not in cur or lk_item["degradation"] > cur[gkey]:
                    cur[gkey] = lk_item["degradation"]
    metric["group"] = group
    return metric
