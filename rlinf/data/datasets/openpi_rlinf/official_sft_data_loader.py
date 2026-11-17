# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Adapters for the official OpenPI PyTorch SFT data loader."""

from __future__ import annotations

import dataclasses
from typing import Any

from omegaconf import OmegaConf

from rlinf.config import SupportedModel
from rlinf.data.storage.lerobot import resolve_lerobot_repo_id


def _align_mask(mask: Any, n: int) -> Any:
    """把 parquet 行序掩码对齐到本 loader 的帧数 `n`。

    升采样掩码与帧权是两次独立 glob：若生成端正在 `--append` 新 episode，
    两次扫描之间行数会变多（实测 fast24 开训时 3,881,130 vs 3,880,666）。
    新 episode 一律追加在尾部且 `sorted(glob)` 序稳定 ⇒ 尾部截断/补 False
    即与帧权索引精确对齐（原先直接跳过会静默丢掉整臂的升采样变量）。
    """
    import numpy as np

    if len(mask) == n:
        return mask
    if len(mask) > n:
        return mask[:n]
    out = np.zeros(n, dtype=bool)
    out[: len(mask)] = mask
    return out


def _build_action_frame_weights(
    dataset_root: str, horizon: int, big_thresh: float = 0.5
) -> Any:
    """读全量 parquet actions → 每帧是否「大动作相关」（chunk 窗口对齐）。

    帧 t 的监督目标是 action chunk [t, t+horizon)（episode 内截断），
    窗口内任一帧 |a_x|/|a_y|/|a_z|/|a_yaw| > big_thresh → True。
    返回 numpy bool 数组（帧序 = parquet 行序 = LeRobot 全局帧索引）。
    """
    import glob
    import json

    import numpy as np
    import pyarrow.parquet as pq

    eplist = [json.loads(l) for l in open(f"{dataset_root}/meta/episodes.jsonl")]
    lens = [e["length"] for e in eplist]
    files = sorted(glob.glob(f"{dataset_root}/data/**/*.parquet", recursive=True))
    acts = []
    for f in files:
        acts.extend(pq.read_table(f, columns=["actions"]).column("actions").to_pylist())
    A = np.asarray(acts, dtype=np.float64)  # (N, 7)
    del acts
    big = (
        (np.abs(A[:, 0]) > big_thresh)
        | (np.abs(A[:, 1]) > big_thresh)
        | (np.abs(A[:, 2]) > big_thresh)
        | (np.abs(A[:, 5]) > big_thresh)
    )
    # chunk 窗口 any（episode 边界内）：滑动窗最大值，逐 episode 处理
    win = np.zeros(len(A), dtype=bool)
    start = 0
    for ln in lens:
        e = start + ln
        # 窗口 [t, t+h) 内 any big → 等价于对 big 做 h 长度滑动 or
        c = np.concatenate([[0], np.cumsum(big[start:e])])
        k = min(horizon, ln)
        # c[t+k]-c[t] > 0 ⇔ 窗口内有 big（窗口右端不越过 episode 末尾）
        win[start : e - k + 1] = (c[k:] - c[:-k]) > 0
        if k < ln:
            # 末尾不足 h 的帧：窗口到 episode 末尾（t = ln-k+1 .. ln-1）
            win[e - k + 1 : e] = (c[ln] - c[ln - k + 1 : ln]) > 0
        start = e
    return win


def _build_carry_low_mask(
    dataset_root: str,
    z_lo: float,
    z_hi: float,
    axy_min: float,
    az_min: float,
    az_abs_max: float = 0.0,
) -> Any:
    """持子低位远场帧掩码（carry-lowfar 剂量控制，见实施文档 P0.40）。

    签名（全部可从 parquet 读，无需重新采样）：持子（`actions[:,6] > 0`）+
    eef 高度在 [z_lo, z_hi) + 水平位移 > axy_min + 竖向 > az_min。

    为什么需要：carry-lowfar 注入帧只占全集 0.1%~0.2%，而同一 z 带里还有十几万
    「持子 + 小动作」帧（盒口对位下降、放置末段）竞争，不升采样则新模态被压过。
    该掩码对**全数据集**同签名帧统一加权（注入帧 + 原库零星同态帧），不触碰其它帧。
    """
    import glob

    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    files = sorted(glob.glob(f"{dataset_root}/data/**/*.parquet", recursive=True))
    zs, hs, xs, zz = [], [], [], []
    for f in files:
        t = pq.read_table(f, columns=["state", "actions"])
        ac = t.column("actions").combine_chunks()
        st = t.column("state").combine_chunks()
        a = np.asarray(ac.to_pylist(), dtype=np.float64)
        try:
            z = pc.list_element(st, 2).to_numpy(zero_copy_only=False)
            z = np.asarray(z, dtype=np.float64)
        except Exception:  # FixedSizeList / 旧 pyarrow 回退
            fl = np.asarray(
                st.flatten().to_numpy(zero_copy_only=False), dtype=np.float64
            )
            z = fl[2 :: max(len(fl) // max(len(a), 1), 1)]
        zs.append(z)
        hs.append(a[:, 6] > 0)
        xs.append(np.hypot(a[:, 0], a[:, 1]))
        zz.append(a[:, 2])
    z = np.concatenate(zs) if zs else np.zeros(0)
    hold = np.concatenate(hs) if hs else np.zeros(0, dtype=bool)
    axy = np.concatenate(xs) if xs else np.zeros(0)
    az = np.concatenate(zz) if zz else np.zeros(0)
    base = hold & (z >= z_lo) & (z < z_hi) & (axy > axy_min)
    if az_abs_max > 0:
        # v2（carry_lowfar carry 模式）：低空**真实横移**，竖向近零（|a_z| 小）；
        # 与 v1 的「爬升+横移」取并集，两代注入帧都升采样
        return base & ((az > az_min) | (np.abs(az) <= az_abs_max))
    return base & (az > az_min)


def _build_grasp_probe_mask(
    dataset_root: str, z_lo: float, z_hi: float, rise_az: float = 0.5, from_hit: int = 1
) -> Any:
    """抓取探针**整局**掩码（episode-level 剂量控制，P0.52 定稿口径）。

    判据（每局一次判定）：存在相邻两帧满足
        a_z[i] < 0 且 a_z[i+1] > rise_az 且 z[i] ∈ [z_lo, z_hi) 且 a[i+1,6] > 0
    即「下沉在探针高度中止、下一帧转为快速上升」；命中则该局**全部帧**置 True。

    为什么不用帧级口径（2026-10-31 实测推翻）：
      1) 探针的逃逸上升只有 1~2 帧，且该段 actions[:,6] 为 +1（close 后抬起），
         任何「空手 + 向上」帧掩码都选不到它（探针冒烟 11 局实测 gated=0 帧）；
      2) 旧帧级口径（空手 & z∈[0.815,0.880) & a_z>0.1）在全库 2,749,394 帧命中
         58,810 帧（2.14%）、覆盖 98% 的集，但 99.6% 是每局收尾「抬离棋盘」的
         终末上升帧（命中位置 p50=0.93、其后 90 帧内不再下降、升到 0.938 即结束）
         ⇒ 帧级加权只会给终末动作加权；
      3) 整局口径选择性实测：探针冒烟 11 局 1.55 周期/局（空集 0/11，
         abort_z p50=0.871≈PROBE_Z），基线 300 局 0/300 命中 ⇒ 近乎零误判。
    剂量：探针 600 局 × ~425 帧 ≈ 25 万帧 ≈ 全库 7.8%，boost 2 提到 ~15%。
    """
    import glob

    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    files = sorted(glob.glob(f"{dataset_root}/data/**/*.parquet", recursive=True))
    out = []
    for f in files:
        t = pq.read_table(f, columns=["state", "actions"])
        a = np.asarray(
            t.column("actions").combine_chunks().to_pylist(), dtype=np.float64
        )
        st = t.column("state").combine_chunks()
        try:
            z = np.asarray(
                pc.list_element(st, 2).to_numpy(zero_copy_only=False), dtype=np.float64
            )
        except Exception:  # FixedSizeList / 旧 pyarrow 回退
            fl = np.asarray(
                st.flatten().to_numpy(zero_copy_only=False), dtype=np.float64
            )
            z = fl[2 :: max(len(fl) // max(len(a), 1), 1)]
        n = len(a)
        if n > 1:
            # 回升帧还须「关爪」（a[1:,6] > 0）：探针逃逸 = close 后抬起；
            # 据 release 后抬起（g=-1）实测会多选 3.7%→3.0% 的低位放置局
            ab = (
                (a[:-1, 2] < 0.0)
                & (a[1:, 2] > abs(rise_az))
                & (z[:-1] >= z_lo)
                & (z[:-1] < z_hi)
                & (a[1:, 6] > 0)
            )
            if from_hit > 1:
                # 段条件化探针（P0.5x）：只把**第 from_hit 次探针命中及其后**的帧
                # 计入重复。fast24 实证（整局 boost=2，net -4）：探针把「下沉中止→
                # 回升→关爪」的先验灌到首抓相位，pick=0 失败 17→31；但第二段抓取
                # （attacker_far）13→3。吃子局每次 descend 插一次探针，命中序 1=首抓、
                # 2=第二段 ⇒ from_hit=2 只打第二段，首抓帧零污染。
                hits = np.flatnonzero(ab)
                m = np.zeros(n, dtype=bool)
                if hits.size >= from_hit:
                    m[int(hits[from_hit - 1]) :] = True
                out.append(m)
                continue
            is_probe_ep = bool(ab.any())
        else:
            is_probe_ep = False
        out.append(np.full(n, is_probe_ep, dtype=bool))
    return np.concatenate(out) if out else np.zeros(0, dtype=bool)


def _build_empty_low_mask(
    dataset_root: str, z_lo: float, z_hi: float, axy_min: float, az_desc: float = 0.15
) -> Any:
    """空手低空精调帧掩码（empty-low 剂量控制，见实施文档 P0.51）。

    签名（全部从 parquet 读）：空手（`actions[:,6] <= 0`）+ eef 高度在
    [z_lo, z_hi) + （水平位移 > axy_min **或** 下降动作 < -az_desc）。

    为什么需要：fast15 n=80 台账按物理阶段重分桶后，**49% 的失败发生在空手
    抓取**（棋子从未被抓起的物理事实），而非持子搬运；帧级实测显示空手对位帧
    里 34.8% 首步方向反向（每次重规划 1/3 概率倒着走）。「低位横移纠偏」与
    「低位下沉」正是该桶缺的行为先验，而该 z 带同签名帧仅占全集 8.3%
    （空手占全集 49%，绝大多数在 hover 带），不显式升采样会被稀释。
    """
    import glob

    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    files = sorted(glob.glob(f"{dataset_root}/data/**/*.parquet", recursive=True))
    zs, es, xs, zz = [], [], [], []
    for f in files:
        t = pq.read_table(f, columns=["state", "actions"])
        ac = t.column("actions").combine_chunks()
        st = t.column("state").combine_chunks()
        a = np.asarray(ac.to_pylist(), dtype=np.float64)
        try:
            z = pc.list_element(st, 2).to_numpy(zero_copy_only=False)
            z = np.asarray(z, dtype=np.float64)
        except Exception:  # FixedSizeList / 旧 pyarrow 回退
            fl = np.asarray(
                st.flatten().to_numpy(zero_copy_only=False), dtype=np.float64
            )
            z = fl[2 :: max(len(fl) // max(len(a), 1), 1)]
        zs.append(z)
        es.append(~(a[:, 6] > 0))  # 空手
        xs.append(np.hypot(a[:, 0], a[:, 1]))
        zz.append(a[:, 2])
    z = np.concatenate(zs) if zs else np.zeros(0)
    empty = np.concatenate(es) if es else np.zeros(0, dtype=bool)
    axy = np.concatenate(xs) if xs else np.zeros(0)
    az = np.concatenate(zz) if zz else np.zeros(0)
    inband = empty & (z >= z_lo) & (z < z_hi)
    return inband & ((axy > axy_min) | (az < -abs(az_desc)))


def _build_task_contains_mask(
    dataset_root: str, contains: str, min_index: int = 0
) -> Any:
    """按「任务文本包含子串 + task_index 下限」构建整局帧掩码。

    用途（2026-10-31 新增）：宽口径自然吃子数据臂的剂量控制。fast16 的
    meta/tasks.jsonl 有 4212 行（info.total_tasks=4211，新增任务从 4211 起
    编 index，见 lerobot add_task）；merge 追加的新任务 index 全部 >= 4211，
    因此 min_index 可精确圈出「本次新增的数据」，不影响老任务的权重。

    与 _build_task_exact_mask 同口径：帧序 = sorted(glob) 行序 = 全局帧索引。
    """
    import glob
    import json

    import numpy as np
    import pyarrow.parquet as pq

    keys = []
    for line in open(f"{dataset_root}/meta/tasks.jsonl"):
        o = json.loads(line)
        if int(o["task_index"]) >= min_index and contains in o["task"]:
            keys.append(int(o["task_index"]))
    keys = np.asarray(sorted(set(keys)), dtype=np.int64)
    files = sorted(glob.glob(f"{dataset_root}/data/**/*.parquet", recursive=True))
    parts = []
    for f in files:
        ti = (
            pq.read_table(f, columns=["task_index"])
            .column("task_index")
            .to_numpy(zero_copy_only=False)
        )
        if keys.size:
            parts.append(np.isin(ti.astype(np.int64), keys))
        else:
            parts.append(np.zeros(len(ti), dtype=bool))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=bool)


def _build_task_exact_mask(dataset_root: str, task_texts) -> Any:
    """按**任务文本精确匹配**的整局帧掩码（新数据臂剂量控制）。

    动机（2026-10-31 实测）：fast16 的 8891 集里，「开局炮吃炮」4 个任务
    （b3<->b8 / h3<->h8 的 cannon 两向，共 8 条两段式模板串）**0 集 0 帧**，
    而 eval 的 capture move 里 33/51=65% 属于这些任务。新增 200 局后也只占
    全库约 3.5% 帧，24000 步（约 1.5M 帧样本）只等于 0.4 epoch ⇒ 学不到。
    本掩码按 task_index 精确命中整局升采样，把剂量拉到~13%（对标 probe 口径）。

    帧序 = sorted(glob) 行序 = LeRobot 全局帧索引，与 _build_action_frame_weights
    完全一致；缺失/对齐差异由 _align_mask 处理。
    """
    import glob
    import json

    import numpy as np
    import pyarrow.parquet as pq

    want = set(task_texts)
    hit = []
    for line in open(f"{dataset_root}/meta/tasks.jsonl"):
        o = json.loads(line)
        if o["task"] in want:
            hit.append(int(o["task_index"]))
    keys = np.asarray(sorted(set(hit)), dtype=np.int64)
    files = sorted(glob.glob(f"{dataset_root}/data/**/*.parquet", recursive=True))
    parts = []
    for f in files:
        ti = (
            pq.read_table(f, columns=["task_index"])
            .column("task_index")
            .to_numpy(zero_copy_only=False)
        )
        if keys.size:
            parts.append(np.isin(ti.astype(np.int64), keys))
        else:
            parts.append(np.zeros(len(ti), dtype=bool))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=bool)


def _apply_action_frame_oversampling(
    cfg: Any, data_loader: Any, data_paths: Any, horizon: int
) -> Any:
    """小动作帧降采样 + 大动作帧可选升采样（chess P0.6 众数坍缩修复）。

    背景（诊断链全记录见实施文档第 5 步）：chess 数据 descend+place+hold
    占 ~80% 帧全为小动作，持子帧中 transit 仅 5.9%。SFT 后 flow matching
    双模态采样：transit obs（持子悬停，与 place_hold 视觉相似）有 40-50%
    概率掉进停滞模态（速度场单步拟合好但停滞吸引域大）。

    两个模式（可组合）：
      data.action_drop_small: 0.5   → 小动作帧随机丢弃 50%（对症：压停滞
                                      模态概率质量；保留帧多样性，无重复
                                      帧过拟合风险——优于升采样重复帧）
      data.action_boost_target: 0.3 → 大动作帧索引重复 W 次（已证 W=3
                                      单独使用无效，2000 步 gate transit
                                      0.254→0.279；留作组合选项）

    实现 = Subset(dataset, kept_indices) + 重建 torch DataLoader
    （DistributedSampler 照常切分）。缺省关闭零行为变化。
    """
    drop_small = float(OmegaConf.select(cfg, "data.action_drop_small", default=0) or 0)
    target = float(OmegaConf.select(cfg, "data.action_boost_target", default=0) or 0)
    # carry_low_boost：持子低位远场帧的重复倍数（1=不升采样；见 P0.40）
    boost = float(OmegaConf.select(cfg, "data.carry_low_boost", default=0) or 0)
    # empty_low_boost：空手低空精调帧的重复倍数（1=不升采样；见 P0.51）
    boost_e = float(OmegaConf.select(cfg, "data.empty_low_boost", default=0) or 0)
    # grasp_probe_boost：抓取探针**局**的整局重复倍数（P0.52，整局口径）
    boost_p = float(OmegaConf.select(cfg, "data.grasp_probe_boost", default=0) or 0)
    # opening_cap_boost：精确任务文本（开局炮吃炮）整局重复倍数（1=关闭）
    boost_o = float(OmegaConf.select(cfg, "data.opening_cap_boost", default=0) or 0)
    # natural_cap_boost：**新增自然吃子任务**（task_index>=min_index 且文本
    # 含 contains）的整局重复倍数（1=关闭）。宽口径数据臂剂量控制。
    boost_n = float(OmegaConf.select(cfg, "data.natural_cap_boost", default=0) or 0)
    nat_contains = str(
        OmegaConf.select(cfg, "data.natural_cap_contains", default="to the tray, then")
    )
    nat_min = int(
        OmegaConf.select(cfg, "data.natural_cap_min_task_index", default=0) or 0
    )
    if (
        not (0 < drop_small < 1)
        and not (0 < target < 1)
        and not (boost > 1)
        and not (boost_e > 1)
        and not (boost_p > 1)
        and not (boost_o > 1)
        and not (boost_n > 1)
    ):
        return data_loader
    import logging
    import os

    import numpy as np
    import torch

    dataset_root = str(data_paths)
    if not os.path.isfile(os.path.join(dataset_root, "meta", "episodes.jsonl")):
        # 只对已验证的数据集布局启用（meta/episodes.jsonl + parquet actions
        # 列）。原先按目录名 endswith("chess_sft_p0") 白名单，VCAP 加速版
        # 数据集 chess_sft_fast 会被静默跳过（drop 配置看似生效实则不生效）
        return data_loader

    big_th = float(OmegaConf.select(cfg, "data.action_big_thresh", default=0.5) or 0.5)
    win = _build_action_frame_weights(dataset_root, horizon, big_thresh=big_th)
    q = float(win.mean())
    rng = np.random.default_rng(0)
    idx = np.arange(len(win))
    parts = []
    if 0 < drop_small < 1:
        # 小动作帧随机丢弃 drop_small 比例（确定性 seed，各 rank 一致）
        keep_small = rng.random(len(win)) >= drop_small
        parts.append(idx[~win & keep_small])
        logging.info(
            "[action_boost] 小动作帧降采样 drop=%.0f%% (big_thresh=%.2f)：大动作"
            "窗口占比 q=%.1f%% → %.1f%%",
            100 * drop_small,
            big_th,
            100 * q,
            100 * q / (q + (1 - q) * (1 - drop_small)),
        )
    else:
        parts.append(idx[~win])
    if 0 < target < 1 and 0 < q < target:
        W = max(2, int(round(target * (1 - q) / (q * (1 - target)))))
        parts.append(idx[win].repeat(W))
        logging.info("[action_boost] 大动作帧升采样 W=%d", W)
    else:
        parts.append(idx[win])
    if boost > 1:
        z_lo = float(OmegaConf.select(cfg, "data.carry_low_z_lo", default=0.865))
        z_hi = float(OmegaConf.select(cfg, "data.carry_low_z_hi", default=0.905))
        axy_m = float(OmegaConf.select(cfg, "data.carry_low_axy", default=0.4))
        az_m = float(OmegaConf.select(cfg, "data.carry_low_az", default=0.15))
        az_abs = float(
            OmegaConf.select(cfg, "data.carry_low_az_abs", default=0.0) or 0.0
        )
        cl = _build_carry_low_mask(dataset_root, z_lo, z_hi, axy_m, az_m, az_abs)
        if len(cl) != len(win):
            logging.info(
                "[carry_low] 掩码对齐 %d → %d（生成端可能仍在追加）", len(cl), len(win)
            )
        cl = _align_mask(cl, len(win))
        rep = int(round(boost)) - 1
        parts.append(idx[cl].repeat(rep))
        logging.info(
            "[carry_low] 掩码 n=%d (%.3f%%) → 额外重复 %d 次 (+%d 帧)",
            int(cl.sum()),
            100.0 * cl.mean(),
            rep,
            int(cl.sum()) * rep,
        )
    if boost_e > 1:
        e_lo = float(OmegaConf.select(cfg, "data.empty_low_z_lo", default=0.850))
        e_hi = float(OmegaConf.select(cfg, "data.empty_low_z_hi", default=0.910))
        e_axy = float(OmegaConf.select(cfg, "data.empty_low_axy", default=0.05))
        e_azd = float(
            OmegaConf.select(cfg, "data.empty_low_az_desc", default=0.15) or 0.15
        )
        em = _build_empty_low_mask(dataset_root, e_lo, e_hi, e_axy, e_azd)
        if len(em) != len(win):
            logging.info(
                "[empty_low] 掩码对齐 %d → %d（生成端可能仍在追加）", len(em), len(win)
            )
        em = _align_mask(em, len(win))
        rep = int(round(boost_e)) - 1
        parts.append(idx[em].repeat(rep))
        logging.info(
            "[empty_low] 掩码 n=%d (%.3f%%) → 额外重复 %d 次 (+%d 帧)",
            int(em.sum()),
            100.0 * em.mean(),
            rep,
            int(em.sum()) * rep,
        )
    if boost_p > 1:
        p_lo = float(OmegaConf.select(cfg, "data.grasp_probe_z_lo", default=0.855))
        p_hi = float(OmegaConf.select(cfg, "data.grasp_probe_z_hi", default=0.885))
        p_az = float(OmegaConf.select(cfg, "data.grasp_probe_rise_az", default=0.5))
        p_from = int(OmegaConf.select(cfg, "data.grasp_probe_from_hit", default=1) or 1)
        pm = _build_grasp_probe_mask(dataset_root, p_lo, p_hi, p_az, p_from)
        if len(pm) != len(win):
            logging.info(
                "[grasp_probe] 掩码对齐 %d → %d（生成端可能仍在追加）",
                len(pm),
                len(win),
            )
        pm = _align_mask(pm, len(win))
        rep = int(round(boost_p)) - 1
        parts.append(idx[pm].repeat(rep))
        logging.info(
            "[grasp_probe] 掩码(from_hit=%d) n=%d 帧 (%.3f%%) → 额外重复 %d 次 (+%d 帧)",
            p_from,
            int(pm.sum()),
            100.0 * pm.mean(),
            rep,
            int(pm.sum()) * rep,
        )
    if boost_o > 1:
        texts = []
        for _a, _b in (("b3", "b8"), ("b8", "b3"), ("h3", "h8"), ("h8", "h3")):
            texts.append(
                f"move the black cannon from {_b} to the tray, then "
                f"move the red cannon from {_a} to {_b}"
            )
            texts.append(
                f"move the red cannon from {_b} to the tray, then "
                f"move the black cannon from {_a} to {_b}"
            )
        om = _build_task_exact_mask(dataset_root, texts)
        if len(om) != len(win):
            logging.info(
                "[opening_cap] 掩码对齐 %d → %d（生成端可能仍在追加）",
                len(om),
                len(win),
            )
        om = _align_mask(om, len(win))
        rep = int(round(boost_o)) - 1
        parts.append(idx[om].repeat(rep))
        logging.info(
            "[opening_cap] 整局掩码 n=%d 帧 (%.3f%%) → 额外重复 %d 次 (+%d 帧)",
            int(om.sum()),
            100.0 * om.mean(),
            rep,
            int(om.sum()) * rep,
        )
    if boost_n > 1:
        nm = _build_task_contains_mask(dataset_root, nat_contains, nat_min)
        if len(nm) != len(win):
            logging.info(
                "[natural_cap] 掩码对齐 %d → %d（生成端可能仍在追加）",
                len(nm),
                len(win),
            )
        nm = _align_mask(nm, len(win))
        rep = int(round(boost_n)) - 1
        parts.append(idx[nm].repeat(rep))
        logging.info(
            "[natural_cap] 整局掩码 n=%d 帧 (%.3f%%) min_idx=%d contains=%r"
            " → 额外重复 %d 次 (+%d 帧)",
            int(nm.sum()),
            100.0 * nm.mean(),
            nat_min,
            nat_contains,
            rep,
            int(nm.sum()) * rep,
        )
    expanded = np.concatenate(parts)
    rng.shuffle(expanded)
    logging.info("[action_boost] frames=%d → subset len=%d", len(win), len(expanded))

    # ---- 替换内层 torch DataLoader：Subset dataset + 同参重建 ----
    outer = getattr(data_loader, "_data_loader", None)  # TorchDataLoader
    inner = getattr(outer, "_data_loader", None)  # torch DataLoader
    if outer is None or inner is None:
        logging.warning("[action_boost] loader 结构不符，跳过")
        return data_loader
    subset = torch.utils.data.Subset(inner.dataset, expanded.tolist())
    sampler = inner.sampler
    if isinstance(sampler, torch.utils.data.distributed.DistributedSampler):
        sampler = torch.utils.data.distributed.DistributedSampler(
            subset,
            num_replicas=sampler.num_replicas,
            rank=sampler.rank,
            shuffle=True,
            drop_last=True,
        )
    new_inner = torch.utils.data.DataLoader(
        subset,
        batch_size=inner.batch_size,
        shuffle=False,  # sampler 存在时 shuffle 必须为 False
        sampler=sampler,
        num_workers=inner.num_workers,
        multiprocessing_context=inner.multiprocessing_context,
        persistent_workers=inner.num_workers > 0,
        collate_fn=inner.collate_fn,
        worker_init_fn=inner.worker_init_fn,
        drop_last=True,
        generator=inner.generator,
    )
    outer._data_loader = new_inner
    return data_loader


def build_official_openpi_sft_dataloader(
    cfg: Any,
    world_size: int,
    rank: int,
    data_paths: Any,
    eval_dataset: bool = False,
) -> tuple[Any, Any]:
    """Build the SFT loader provided by OpenPI for a LeRobot dataset."""
    repo_id = resolve_lerobot_repo_id(data_paths)
    if repo_id is None:
        raise ValueError(
            "OpenPI SFT requires data.train_data_paths to be set to a local "
            "dataset path or LeRobot repo id."
        )

    import openpi.training.data_loader as openpi_data_loader

    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    model_cfg = cfg.actor.model
    model_type = SupportedModel(model_cfg.model_type)
    batch_size = cfg.actor.micro_batch_size
    is_genki = model_cfg.openpi.config_name == "pi05_genkiarm_joint"
    if eval_dataset:
        batch_size = 1 if is_genki else cfg.actor.get("eval_batch_size", batch_size)

    config = get_openpi_config(
        model_cfg.openpi.config_name,
        model_path=model_cfg.model_path,
        batch_size=batch_size * world_size,
        repo_id=repo_id,
        data_kwargs=getattr(model_cfg, "openpi_data", None),
    )
    if model_type == SupportedModel.OPENPI_RLINF:
        config = dataclasses.replace(
            config,
            num_workers=int(
                OmegaConf.select(
                    cfg,
                    "data.num_workers",
                    default=0 if is_genki else config.num_workers,
                )
            ),
            seed=int(OmegaConf.select(cfg, "actor.seed", default=config.seed)),
        )
        _validate_openpi_rlinf_model_shape(model_cfg, config)
    elif is_genki:
        config = dataclasses.replace(
            config,
            num_workers=int(
                OmegaConf.select(cfg, "data.num_workers", default=config.num_workers)
            ),
        )

    if is_genki:
        return _build_genkiarm_split_loader(
            cfg,
            config,
            openpi_data_loader,
            world_size,
            rank,
            str(repo_id),
            eval_dataset,
        )

    data_loader = openpi_data_loader.create_data_loader(
        config, framework="pytorch", shuffle=not eval_dataset
    )
    if not eval_dataset:
        data_loader = _apply_action_frame_oversampling(
            cfg, data_loader, data_paths, horizon=int(config.model.action_horizon)
        )
    return data_loader, data_loader.data_config()


def get_official_openpi_sft_num_batches(data_loader: Any) -> int:
    """Return the inner PyTorch ``DataLoader`` length used by OpenPI."""
    openpi_loader = getattr(data_loader, "_data_loader", None)
    torch_loader = getattr(openpi_loader, "_data_loader", None) or getattr(
        openpi_loader, "torch_loader", None
    )
    if torch_loader is None:
        raise TypeError(
            "OpenPI dataloader does not expose an inner torch DataLoader; "
            "cannot infer steps per epoch from len()."
        )
    return len(torch_loader)


def is_official_openpi_sft_dataloader(data_loader: Any) -> bool:
    """Return whether ``data_loader`` has OpenPI's loader wrapper layout."""
    return getattr(data_loader, "_data_loader", None) is not None


def _validate_openpi_rlinf_model_shape(model_cfg: Any, openpi_config: Any) -> None:
    """Keep the local Pi0 architecture consistent with the OpenPI config."""
    local_horizon = int(model_cfg.num_action_chunks)
    official_horizon = int(openpi_config.model.action_horizon)
    if local_horizon != official_horizon:
        raise ValueError(
            "openpi_rlinf SFT action horizon must match the official OpenPI "
            f"config: actor.model.num_action_chunks={local_horizon}, "
            f"{model_cfg.openpi.config_name}.model.action_horizon="
            f"{official_horizon}."
        )

    local_action_dim = int(model_cfg.openpi.model_action_dim)
    official_action_dim = int(openpi_config.model.action_dim)
    if local_action_dim != official_action_dim:
        raise ValueError(
            "openpi_rlinf SFT model action dim must match the official OpenPI "
            f"config: actor.model.openpi.model_action_dim={local_action_dim}, "
            f"{model_cfg.openpi.config_name}.model.action_dim="
            f"{official_action_dim}."
        )


def _build_genkiarm_split_loader(
    cfg: Any,
    config: Any,
    official: Any,
    world_size: int,
    rank: int,
    dataset_root: str,
    eval_dataset: bool,
) -> tuple[Any, Any]:
    """Build a finite GenkiArm epoch for native v3 or legacy v2.1 data."""
    from rlinf.data.datasets.openpi_rlinf.genkiarm_split import select_genkiarm_rows

    manifest = OmegaConf.select(cfg, "data.split_manifest", default=None)
    if not manifest:
        raise ValueError("Genki requires data.split_manifest")
    dataset_format = str(
        OmegaConf.select(cfg, "data.dataset_format", default="v3")
    ).lower()
    if dataset_format not in ("v2.1", "v3"):
        raise ValueError("Genki data.dataset_format must be v2.1 or v3")
    if int(cfg.actor.model.action_dim) != 6:
        raise ValueError("Genki requires six native robot action dimensions")
    if int(config.model.action_horizon) != 10 or int(config.model.action_dim) != 32:
        raise ValueError("Genki requires horizon 10 and internal action width 32")
    if world_size < 1 or rank < 0 or rank >= world_size:
        raise ValueError("Genki distributed rank/world_size is invalid")

    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.norm_stats is None:
        raise ValueError(
            "Genki requires explicit training-only normalization statistics"
        )
    if tuple(getattr(data_config, "action_sequence_keys", ("actions",))) != (
        "actions",
    ):
        raise ValueError("Genki action_sequence_keys must be ('actions',)")

    absolute_selected: tuple[int, ...] | None = None
    source_episode_ids: tuple[int, ...] | None = None
    usable_lengths: tuple[int, ...] | None = None
    if dataset_format == "v3":
        dataset, selection, selected = _create_genkiarm_v3_dataset(
            dataset_root,
            str(manifest),
            eval_dataset=eval_dataset,
        )
        absolute_selected = selection.absolute_start_indices
        source_episode_ids = selection.episode_ids
        usable_lengths = selection.usable_lengths
    else:
        selected = select_genkiarm_rows(
            dataset_root, str(manifest), "val" if eval_dataset else "train", 10
        )
        if not selected:
            raise ValueError("Genki split has no complete ten-step action chunks")
        dataset = official.create_torch_dataset(data_config, 10, config.model)
        dataset = official.transform_dataset(dataset, data_config)

    return _finish_genkiarm_loader(
        cfg=cfg,
        config=config,
        official=official,
        world_size=world_size,
        rank=rank,
        dataset_root=dataset_root,
        manifest=manifest,
        dataset=dataset,
        selected=selected,
        data_config=data_config,
        eval_dataset=eval_dataset,
        dataset_format=dataset_format,
        absolute_selected=absolute_selected,
        source_episode_ids=source_episode_ids,
        usable_lengths=usable_lengths,
    )


def _create_genkiarm_v3_dataset(
    dataset_root: str,
    manifest_path: str,
    *,
    eval_dataset: bool,
) -> tuple[Any, Any, list[int]]:
    """Create a v3 dataset filtered to one split and H10-safe start rows."""
    import json
    from pathlib import Path

    from lerobot.datasets.lerobot_dataset import (
        CODEBASE_VERSION,
        LeRobotDataset,
        LeRobotDatasetMetadata,
    )

    from rlinf.data.datasets.openpi_rlinf.genkiarm_split import (
        absolute_to_relative_indices,
        select_genkiarm_v3_rows,
    )

    if CODEBASE_VERSION != "v3.0":
        raise RuntimeError(
            "Genki direct v3 loading requires a LeRobot build with codebase v3.0"
        )
    root = Path(dataset_root).resolve()
    if not (root / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"Missing LeRobot v3 metadata: {root}")
    manifest = json.loads(Path(manifest_path).read_text())
    repo_id = manifest["repo_id"]
    metadata = LeRobotDatasetMetadata(repo_id, root=root, revision="v3.0")
    selection = select_genkiarm_v3_rows(
        metadata, manifest_path, "val" if eval_dataset else "train", 10
    )
    if not selection.absolute_start_indices:
        raise ValueError("Genki split has no complete ten-step action chunks")
    expected_features = {"action", "observation.state"}
    expected_features.update({"observation.images.global", "observation.images.wrist"})
    missing_features = expected_features - set(metadata.features)
    if missing_features:
        raise ValueError(
            f"Genki v3 dataset is missing features {sorted(missing_features)}"
        )
    dataset = LeRobotDataset(
        repo_id,
        root=root,
        episodes=list(selection.episode_ids),
        revision="v3.0",
        delta_timestamps={"action": [index / metadata.fps for index in range(10)]},
        video_backend="pyav",
    )
    selected = absolute_to_relative_indices(dataset, selection.absolute_start_indices)
    return dataset, selection, selected


def _finish_genkiarm_loader(
    *,
    cfg: Any,
    config: Any,
    official: Any,
    world_size: int,
    rank: int,
    dataset_root: str,
    manifest: str,
    dataset: Any,
    selected: list[int] | tuple[int, ...],
    data_config: Any,
    eval_dataset: bool,
    dataset_format: str,
    absolute_selected: tuple[int, ...] | None,
    source_episode_ids: tuple[int, ...] | None,
    usable_lengths: tuple[int, ...] | None,
) -> tuple[Any, Any]:
    """Wrap a split dataset in deterministic epoch and sharding controls."""
    import hashlib
    import json
    from pathlib import Path

    import torch

    if not selected:
        raise ValueError("Genki split has no complete ten-step action chunks")
    if dataset_format == "v3":
        dataset = official.transform_dataset(dataset, data_config)
    subset = torch.utils.data.Subset(dataset, list(selected))
    sampler = None
    if not eval_dataset:
        sampler = torch.utils.data.distributed.DistributedSampler(
            subset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(config.seed),
            drop_last=True,
        )
    local_batch_size = 1 if eval_dataset else int(cfg.actor.micro_batch_size)
    if local_batch_size < 1:
        raise ValueError("Genki local batch size must be positive")
    # OpenPI's PyTorch loader calls jax.process_count() unconditionally. This
    # loader only uses PyTorch and must not initialize JAX on all eight MUSA ranks.
    jax_process_count = official.jax.process_count
    official.jax.process_count = lambda: 1
    try:
        epoch_loader = official.TorchDataLoader(
            subset,
            local_batch_size=local_batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=int(config.num_workers),
            seed=int(config.seed),
            framework="pytorch",
        )
    finally:
        official.jax.process_count = jax_process_count
    epoch_batches = len(epoch_loader.torch_loader)
    if epoch_batches == 0:
        raise ValueError("Genki split cannot form one complete local training batch")
    epoch_loader._num_batches = epoch_batches

    result = official.DataLoaderImpl(data_config, epoch_loader)
    result.sampler = epoch_loader.torch_loader.sampler
    result.dataset = subset
    result.genkiarm_row_indices = tuple(selected)
    result.genkiarm_row_order_sha256 = hashlib.sha256(
        json.dumps(list(selected), separators=(",", ":")).encode()
    ).hexdigest()
    result.genkiarm_dataset_root = str(Path(dataset_root).resolve())
    result.genkiarm_split_manifest = str(Path(manifest).resolve())
    result.genkiarm_dataset_format = dataset_format
    result.genkiarm_absolute_row_indices = absolute_selected
    result.genkiarm_source_episode_ids = source_episode_ids
    result.genkiarm_usable_lengths = usable_lengths
    if eval_dataset:
        if dataset_format == "v3":
            if absolute_selected is None:
                raise ValueError("Validated v3 loader is missing absolute row indices")
            result.genkiarm_validation_metadata = _genkiarm_v3_validation_metadata(
                dataset_root, absolute_selected
            )
        else:
            result.genkiarm_validation_metadata = _genkiarm_validation_metadata(
                dataset_root, list(selected)
            )
    return result, data_config


def _genkiarm_v3_validation_metadata(
    dataset_root: str, selected: tuple[int, ...]
) -> list[dict]:
    """Return source identities for v3 validation rows selected by global index."""
    from pathlib import Path

    import pyarrow.parquet as pq

    root = Path(dataset_root)
    wanted = set(selected)
    if len(wanted) != len(selected):
        raise ValueError("Validation row selection contains duplicates")
    rows: dict[int, dict] = {}
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(
            path,
            columns=["index", "episode_index", "frame_index", "task_index"],
        )
        for row in table.to_pylist():
            row_index = int(row["index"])
            if row_index in rows:
                raise ValueError("Duplicate LeRobot v3 global row index")
            if row_index in wanted:
                rows[row_index] = row
    if set(rows) != wanted:
        missing = sorted(wanted - set(rows))
        raise ValueError(f"Validation rows are absent from v3 data: {missing[:5]}")
    tasks = {
        int(row["task_index"]): str(row["task"])
        for row in pq.read_table(root / "meta/tasks.parquet").to_pylist()
    }
    metadata = []
    for row_index in selected:
        row = rows[row_index]
        task_index = int(row["task_index"])
        metadata.append(
            {
                "row_index": row_index,
                "source_episode_index": int(row["episode_index"]),
                "source_frame_index": int(row["frame_index"]),
                "task_index": task_index,
                "prompt": tasks[task_index],
            }
        )
    identities = {
        (item["source_episode_index"], item["source_frame_index"]) for item in metadata
    }
    if len(identities) != len(metadata):
        raise ValueError("Validation metadata does not uniquely identify rows")
    return metadata


def _genkiarm_validation_metadata(dataset_root: str, selected: list[int]) -> list[dict]:
    """Return immutable source/task identities aligned with finite validation rows."""
    import json
    from pathlib import Path

    import pyarrow.parquet as pq

    root = Path(dataset_root)
    episodes = {
        int(e["episode_index"]): e
        for line in (root / "meta/episodes.jsonl").read_text().splitlines()
        if line.strip()
        for e in [json.loads(line)]
    }
    tasks = {
        int(t["task_index"]): t["task"]
        for line in (root / "meta/tasks.jsonl").read_text().splitlines()
        if line.strip()
        for t in [json.loads(line)]
    }
    wanted = set(selected)
    metadata = []
    position = 0
    for path in sorted((root / "data").rglob("*.parquet")):
        available = pq.read_schema(path).names
        keys = [
            key
            for key in (
                "episode_index",
                "frame_index",
                "task_index",
                "source_episode_index",
                "source_frame_index",
            )
            if key in available
        ]
        for row in pq.read_table(path, columns=keys).to_pylist():
            if position in wanted:
                target = int(row["episode_index"])
                source_episode = int(
                    row.get(
                        "source_episode_index",
                        episodes[target].get("source_episode_index", target),
                    )
                )
                source_frame = int(row.get("source_frame_index", row["frame_index"]))
                task = int(row["task_index"])
                metadata.append(
                    {
                        "row_index": position,
                        "source_episode_index": source_episode,
                        "source_frame_index": source_frame,
                        "task_index": task,
                        "prompt": tasks[task],
                    }
                )
            position += 1
    identities = {
        (m["source_episode_index"], m["source_frame_index"]) for m in metadata
    }
    if len(metadata) != len(selected) or len(identities) != len(metadata):
        raise ValueError(
            "Validation metadata must uniquely identify every selected start"
        )
    if [m["row_index"] for m in metadata] != selected:
        raise ValueError("Validation metadata order disagrees with selected row order")
    return metadata
