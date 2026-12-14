"""Source-demonstration-balanced sampling for retained robot action windows."""

from collections import defaultdict
from copy import copy

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def demonstration_weights(starts, ends, lineage, expected_demos, expected_cells):
    """Assign equal probability to each cell, then each original demo, then its starts."""
    groups, cells = defaultdict(list), defaultdict(set)
    for start, end, source in zip(starts, ends, lineage, strict=True):
        demo = (source["source_session"], source["source_episode"])
        cell = (source["task"], source["layout"])
        groups[demo].extend(range(start, end))
        cells[cell].add(demo)
    require(
        len(groups) == expected_demos and len(cells) == expected_cells,
        f"window demo/cell coverage differs: {len(groups)}/{len(cells)}",
    )
    weights = torch.zeros(ends[-1], dtype=torch.float64)
    for demos in cells.values():
        for demo in demos:
            weights[groups[demo]] = 1.0 / (len(cells) * len(demos) * len(groups[demo]))
    require(
        bool((weights > 0).all()) and abs(float(weights.sum()) - 1) < 1e-10,
        "sampling mass does not sum to one",
    )
    cells_summary = [
        dict(task=task, layout=layout, demos=len(demos), probability=1 / len(cells))
        for (task, layout), demos in sorted(cells.items())
    ]
    return weights, cells_summary


def pusht_clean_tail_weights(
    raw,
    expected_demos,
    expected_cells,
    *,
    middle_tail_frames=49,
    middle_tail_min_motion_deg=0.5,
    motion_horizon=10,
    final_withdrawal_boost=2.5,
    final_tail_min_motion_deg=0.2,
    final_still_weight=0.25,
    boost_sessions=None,
    boost_cell_fraction=None,
    session_group_fractions=None,
    frame_multipliers=None,
):
    """Balance cells/demos while removing slow middle-pause tails and boosting final withdrawal."""
    demo_segments = defaultdict(list)
    cells = defaultdict(set)
    for seg_idx, (start, end, source) in enumerate(
        zip(raw.starts, raw.ends, raw.lineage, strict=True)
    ):
        demo = (source["source_session"], source["source_episode"])
        cell = (source["task"], source["layout"])
        demo_segments[demo].append((seg_idx, start, end))
        cells[cell].add(demo)
    require(
        len(demo_segments) == expected_demos and len(cells) == expected_cells,
        f"window demo/cell coverage differs: {len(demo_segments)}/{len(cells)}",
    )
    boost_set = set(boost_sessions) if boost_sessions else None
    if session_group_fractions is not None:
        require(
            boost_set is None and boost_cell_fraction is None,
            "session_group_fractions cannot be combined with boost_sessions/boost_cell_fraction",
        )
        parsed_groups = []
        seen_sessions = set()
        total_group_frac = 0.0
        for g in session_group_fractions:
            g_name = str(g["name"])
            g_sess = set(g["sessions"])
            g_frac = float(g["fraction"])
            require(bool(g_sess) and 0.0 < g_frac < 1.0, f"invalid session group: {g}")
            require(not (seen_sessions & g_sess), f"overlapping sessions across groups: {g_name}")
            seen_sessions.update(g_sess)
            total_group_frac += g_frac
            parsed_groups.append((g_name, g_sess, g_frac))
        require(
            0.0 < total_group_frac < 1.0,
            f"sum of group fractions must be in (0, 1): {total_group_frac}",
        )
    else:
        parsed_groups = None
        if boost_set is not None or boost_cell_fraction is not None:
            require(
                boost_set is not None
                and boost_cell_fraction is not None
                and 0.0 < float(boost_cell_fraction) < 1.0,
                "boost_sessions requires boost_cell_fraction strictly in (0, 1)",
            )
    active_axes = min(3, raw.actions.shape[1])
    states_deg = np.degrees(raw.states[:, :active_axes].astype(np.float64))
    actions_deg = np.degrees(raw.actions[:, :active_axes].astype(np.float64))
    multipliers = np.ones(len(raw), dtype=np.float64)
    if frame_multipliers is not None:
        ext = np.asarray(frame_multipliers, dtype=np.float64)
        require(
            ext.shape == (len(raw),) and bool(np.isfinite(ext).all()) and bool((ext >= 0.0).all()),
            "frame_multipliers must be a finite nonnegative 1D array matching len(raw)",
        )
    else:
        ext = None
    stats = {
        "middle_segments": 0,
        "final_segments": 0,
        "dropped_middle_pause_tail_frames": 0,
        "boosted_final_active_frames": 0,
        "downweighted_final_still_tail_frames": 0,
        "fallback_demos": 0,
    }
    for demo, segs in demo_segments.items():
        last_pos = len(segs) - 1
        for pos, (_, start, end) in enumerate(segs):
            is_final = pos == last_pos
            if is_final:
                stats["final_segments"] += 1
            else:
                stats["middle_segments"] += 1
            for i in range(start, end):
                rem = end - i
                hi = min(end, i + motion_horizon)
                disp = float(np.abs(actions_deg[i:hi] - states_deg[i : i + 1]).max())
                if not is_final:
                    if rem <= middle_tail_frames and disp < middle_tail_min_motion_deg:
                        multipliers[i] = 0.0
                        stats["dropped_middle_pause_tail_frames"] += 1
                else:
                    if rem <= middle_tail_frames and disp < final_tail_min_motion_deg:
                        multipliers[i] = float(final_still_weight)
                        stats["downweighted_final_still_tail_frames"] += 1
                    elif disp >= final_tail_min_motion_deg:
                        multipliers[i] = float(final_withdrawal_boost)
                        stats["boosted_final_active_frames"] += 1
    if ext is not None:
        multipliers *= ext
    weights = torch.zeros(len(raw), dtype=torch.float64)
    cells_summary = []
    for (task, layout), demos in sorted(cells.items()):
        cell_mass = 1.0 / len(cells)
        if parsed_groups is not None:
            demo_masses = {}
            assigned = set()
            group_info = {}
            used_frac = 0.0
            for g_name, g_sess, g_frac in parsed_groups:
                g_demos = [demo for demo in demos if demo[0] in g_sess]
                require(bool(g_demos), f"cell {(task, layout)} has no demos in group {g_name}")
                for demo in g_demos:
                    demo_masses[demo] = cell_mass * g_frac / len(g_demos)
                    assigned.add(demo)
                used_frac += g_frac
                group_info[g_name] = dict(demos=len(g_demos), probability=cell_mass * g_frac)
            base = [demo for demo in demos if demo not in assigned]
            require(bool(base), f"cell {(task, layout)} has no base demos outside session groups")
            base_frac = 1.0 - used_frac
            for demo in base:
                demo_masses[demo] = cell_mass * base_frac / len(base)
            cell_extra = dict(
                groups=group_info,
                base_demos=len(base),
                base_probability=cell_mass * base_frac,
            )
        elif boost_set is None:
            demo_masses = {demo: cell_mass / len(demos) for demo in demos}
            cell_extra = {}
        else:
            boosted = [demo for demo in demos if demo[0] in boost_set]
            base = [demo for demo in demos if demo[0] not in boost_set]
            require(
                bool(boosted) and bool(base),
                f"cell {(task, layout)} requires both boosted and base demos",
            )
            frac = float(boost_cell_fraction)
            demo_masses = {demo: cell_mass * frac / len(boosted) for demo in boosted}
            demo_masses.update({demo: cell_mass * (1.0 - frac) / len(base) for demo in base})
            cell_extra = dict(
                boost_demos=len(boosted),
                base_demos=len(base),
                boost_probability=cell_mass * frac,
                base_probability=cell_mass * (1.0 - frac),
            )
        for demo in demos:
            indices = [i for _, start, end in demo_segments[demo] for i in range(start, end)]
            local = multipliers[indices]
            total = float(local.sum())
            if total <= 0:
                local = np.ones(len(indices), dtype=np.float64)
                total = float(len(indices))
                stats["fallback_demos"] += 1
            weights[indices] = torch.from_numpy((local / total) * demo_masses[demo])
        cells_summary.append(
            dict(task=task, layout=layout, demos=len(demos), probability=cell_mass, **cell_extra)
        )
    require(
        bool((weights >= 0).all())
        and int((weights > 0).sum()) > 0
        and abs(float(weights.sum()) - 1.0) < 1e-10,
        "clean-tail sampling mass does not sum to one",
    )
    return weights, dict(
        cells=cells_summary,
        nonzero_anchors=int((weights > 0).sum()),
        total_anchors=len(raw),
        parameters=dict(
            middle_tail_frames=middle_tail_frames,
            middle_tail_min_motion_deg=middle_tail_min_motion_deg,
            motion_horizon=motion_horizon,
            final_withdrawal_boost=final_withdrawal_boost,
            final_tail_min_motion_deg=final_tail_min_motion_deg,
            final_still_weight=final_still_weight,
            boost_sessions=sorted(boost_set) if boost_set is not None else None,
            boost_cell_fraction=float(boost_cell_fraction)
            if boost_cell_fraction is not None
            else None,
            session_group_fractions=session_group_fractions,
        ),
        **stats,
    )


class CompleteWindows(Dataset):
    def __init__(self, base, expected_demos, expected_cells=8):
        self.base = base
        self.indices, starts, ends, self.lineage = [], [], [], []
        for start, end, source in zip(base.starts, base.ends, base.lineage, strict=True):
            if end - start < 50:
                continue
            begin = len(self.indices)
            self.indices.extend(range(start, end - 49))
            starts.append(begin)
            ends.append(len(self.indices))
            self.lineage.append(source)
        self.weights, cells_summary = demonstration_weights(
            starts, ends, self.lineage, expected_demos, expected_cells
        )
        self.indices = np.asarray(self.indices, dtype=np.int64)
        self.num_frames, self.num_episodes = len(self.indices), len(starts)
        self.repo_id, self.fps = base.repo_id, base.fps
        self.episodes, self.absolute_to_relative_idx = list(range(len(starts))), None
        self.meta = copy(base.meta)
        self.meta.info = copy(base.meta.info)
        self.meta.info.total_frames = len(self)
        self.meta.info.total_episodes = self.num_episodes
        self.meta.episodes = dict(
            dataset_from_index=starts,
            dataset_to_index=ends,
            episode_index=self.episodes,
            length=[b - a for a, b in zip(starts, ends)],
        )
        self.summary = dict(
            original_demos=expected_demos,
            complete_window_starts=len(self),
            retained_segments=base.num_episodes,
            eligible_segments=self.num_episodes,
            cells=cells_summary,
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        item = self.base[int(self.indices[index])]
        require(not bool(item["action_is_pad"].any()), "window crossed a retained segment boundary")
        return item


def sampler_class(training, *, weights=None):
    sampling_weights = training.weights if weights is None else weights

    class BalancedSampler(Sampler):
        def __init__(
            self,
            starts,
            ends,
            *,
            episode_indices_to_use,
            drop_n_last_frames,
            shuffle,
            seed,
            absolute_to_relative_idx,
        ):
            require(
                starts == training.meta.episodes["dataset_from_index"]
                and ends == training.meta.episodes["dataset_to_index"]
                and drop_n_last_frames == 0
                and shuffle
                and absolute_to_relative_idx is None,
                "upstream sampler invocation differs from the retained-window contract",
            )
            require(
                episode_indices_to_use == training.episodes, "sampler episode selection differs"
            )
            self.seed, self.epoch, self._start_index = seed, 0, 0

        def state_dict(self):
            return {"epoch": self.epoch, "start_index": self._start_index}

        def load_state_dict(self, state):
            self.epoch = int(state["epoch"])
            self._start_index = int(state["start_index"])

        def __len__(self):
            return len(training)

        def __iter__(self):
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            indices = torch.multinomial(
                sampling_weights, len(self), replacement=True, generator=generator
            ).tolist()
            start = self._start_index
            self._start_index = 0
            self.epoch += 1
            return iter(indices[start:])

    return BalancedSampler
